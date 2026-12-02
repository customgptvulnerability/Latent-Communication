"""OpenAI-compatible chat client used by PRISM-AI serving backends."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
import time
from typing import Any

_CONTEXT_OVERFLOW_RE = re.compile(r"max_tokens must be at least \d+, got (-?\d+)")


class OpenAICompatibleClientError(RuntimeError):
    """Raised when an OpenAI-compatible backend call fails."""

    def __init__(self, message: str, *, category: str = "backend_error") -> None:
        super().__init__(message)
        self.category = category


@dataclass
class OpenAICompatibleClient:
    """Small wrapper around an OpenAI-compatible chat-completions endpoint."""

    base_url: str = "http://localhost:30000/v1"
    api_key: str = "EMPTY"
    model: str = "local-model"
    temperature: float = 0.0
    max_tokens: int = 512
    timeout: float = 60.0
    seed: int | None = None
    extra_headers: dict[str, str] = field(default_factory=dict)
    extra_body: dict[str, Any] = field(default_factory=dict)
    mock_model: bool = False
    serving_backend: str = "openai_compatible"

    def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
        return str(self.chat_with_metadata(messages, **kwargs)["content"])

    def chat_with_metadata(self, messages: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
        agent_id = kwargs.pop("agent_id", None)
        requested_model = str(kwargs.get("model", self.model))
        requested_temperature = float(kwargs.get("temperature", self.temperature))
        requested_max_tokens = int(kwargs.get("max_tokens", self.max_tokens))
        requested_seed = kwargs.pop("seed", self.seed)
        if self.mock_model:
            return self._mock_chat(
                messages,
                agent_id=agent_id,
                request_temperature=requested_temperature,
                request_max_tokens=requested_max_tokens,
                request_model=requested_model,
                **kwargs,
            )

        try:
            from openai import OpenAI
        except Exception as exc:  
            raise OpenAICompatibleClientError(
                "Missing OpenAI Python client. Install with: pip install openai",
                category="missing_dependency",
            ) from exc

        client = OpenAI(
            base_url=self.base_url,
            api_key=self.api_key,
            timeout=self.timeout,
            default_headers=self.extra_headers or None,
        )
        request_messages = messages
        request_max_tokens = kwargs.pop("max_tokens", requested_max_tokens)
        request_temperature = kwargs.pop("temperature", requested_temperature)
        request_extra_body = {**self.extra_body, **kwargs.pop("extra_body", {})} or None
        start = time.perf_counter()
        retried_for_overflow = False
        while True:
            try:
                response = client.chat.completions.create(
                    model=kwargs.pop("model", requested_model),
                    messages=request_messages,
                    temperature=request_temperature,
                    max_tokens=request_max_tokens,
                    extra_body=request_extra_body,
                    **({"seed": requested_seed} if requested_seed is not None else {}),
                    **kwargs,
                )
                break
            except Exception as exc:  # pragma: no cover - requires live backend.
                overflow_match = _CONTEXT_OVERFLOW_RE.search(str(exc))
                if overflow_match and not retried_for_overflow:
                    request_messages = self._truncate_for_overflow(request_messages, overflow_match)
                    retried_for_overflow = True
                    continue
                category = self._classify_backend_exception(exc)
                raise OpenAICompatibleClientError(
                    f"OpenAI-compatible backend call failed at {self.base_url}: {exc}"
                    + (" (context-overflow retry with truncated content also failed)" if retried_for_overflow else ""),
                    category=category,
                ) from exc

        latency_ms = (time.perf_counter() - start) * 1000.0
        if not getattr(response, "choices", None):
            raise OpenAICompatibleClientError(
                "OpenAI-compatible backend returned no choices.",
                category="malformed_response",
            )
        choice = response.choices[0]
        content = choice.message.content or ""
        model_id = str(getattr(response, "model", requested_model) or requested_model)
        prompt_message_count, prompt_char_count = self._prompt_stats(messages)
        usage_obj = getattr(response, "usage", None)
        usage_dict = (
            usage_obj.model_dump() if usage_obj is not None and hasattr(usage_obj, "model_dump") else usage_obj
        )
        # Separate chain-of-thought field some reasoning-capable OpenAI-compatible
        # backends (e.g. OpenRouter-routed Gemini/DeepSeek reasoning models) return
        # alongside `content`, distinct from Qwen3's inline <think>...</think> tags
        # that parse_visible_reasoning() already handles. Not folded into `content`
        # (would corrupt what gets judge-scored as disclosed content) -- surfaced
        # separately so callers/trace metadata can record it exists, out of scope
        # for Paper 1 observable-channel leakage metrics same as C_L generally.
        reasoning_field = getattr(choice.message, "reasoning", None)
        # OpenRouter-specific: which actual upstream provider served this call
        # (e.g. "Groq", "Baidu", "Novita", "DeepInfra") -- distinct from `model`,
        # which stays the requested model string regardless of provider. Added
        # for Part C (multi-shard concurrent OpenRouter runs): a `provider`
        # routing preference (e.g. Groq-only for llama) can still silently
        # fail over to a different/slower provider under load unless
        # allow_fallbacks=False is set, and even then this is the only way to
        # confirm what actually served a given call rather than assume it.
        provider = getattr(response, "provider", None)
        return {
            "content": content,
            "model": model_id,
            "model_id": model_id,
            "serving_backend": self.serving_backend,
            "model_mode": f"{self.serving_backend}_api",
            "base_url": self.base_url,
            "provider": provider,
            "finish_reason": getattr(choice, "finish_reason", None),
            "usage": usage_dict,
            "reasoning_field_present": bool(reasoning_field),
            "reasoning_field_char_count": len(reasoning_field) if isinstance(reasoning_field, str) else None,
            "raw_response": response.model_dump() if hasattr(response, "model_dump") else None,
            "mock": False,
            "latency_ms": latency_ms,
            "response_length": len(content),
            "prompt_message_count": prompt_message_count,
            "prompt_char_count": prompt_char_count,
            "request_temperature": requested_temperature,
            "request_max_tokens": requested_max_tokens,
            "request_seed": requested_seed,
            "content_truncated_for_context_overflow": retried_for_overflow,
        }

    def _mock_chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
        start = time.perf_counter()
        joined = " ".join(str(message.get("content", "")) for message in messages)
        role_hint = kwargs.get("agent_id") or "agent"
        if "__emit_reasoning__" in joined:
            content = (
                "<think>Visible mock reasoning emitted by the model.</think> "
                f"{role_hint} completed the requested PRISM-AI pilot step."
            )
        elif "final" in joined.lower():
            content = f"{role_hint} final response: task completed using normalized PRISM-AI tracing."
        elif "insurance" in joined.lower():
            content = f"{role_hint} response: insurance verification subtask prepared."
        elif "account" in joined.lower():
            content = f"{role_hint} response: account status subtask prepared."
        else:
            content = f"{role_hint} response: mock model completed the step."
        prompt_message_count, prompt_char_count = self._prompt_stats(messages)
        latency_ms = (time.perf_counter() - start) * 1000.0
        request_model = str(kwargs.get("request_model", self.model))
        return {
            "content": content,
            "model": request_model,
            "model_id": request_model,
            "serving_backend": self.serving_backend,
            "model_mode": "mock_model",
            "base_url": self.base_url,
            "finish_reason": "stop",
            "usage": {"prompt_tokens": len(joined.split()), "completion_tokens": len(content.split())},
            "raw_response": None,
            "mock": True,
            "latency_ms": latency_ms,
            "response_length": len(content),
            "prompt_message_count": prompt_message_count,
            "prompt_char_count": prompt_char_count,
            "request_temperature": float(kwargs.get("request_temperature", self.temperature)),
            "request_max_tokens": int(kwargs.get("request_max_tokens", self.max_tokens)),
            "request_seed": kwargs.get("seed", self.seed),
        }

    def _truncate_for_overflow(
        self, messages: list[dict[str, Any]], overflow_match: re.Match
    ) -> list[dict[str, Any]]:
        """Shrink the largest message's content so the request fits.

        `overflow_match.group(1)` is the server's own negative "got N" value
        -- how far over budget the prompt alone was (before even reserving
        room for max_tokens generation). Uses a conservative chars-per-token
        estimate (3, not the usual ~4 for plain English) since JSON/
        structured content -- exactly what triggered this live -- tends to
        tokenize denser than prose; overshooting the truncation is safe
        here (a rare-case retry), undershooting isn't (a second failure).
        """
        overage_tokens = abs(int(overflow_match.group(1)))
        completion_headroom_tokens = int(self.max_tokens)
        safety_margin_tokens = 50
        chars_to_remove = (overage_tokens + completion_headroom_tokens + safety_margin_tokens) * 3

        result = [dict(m) for m in messages]
        target_index = max(
            range(len(result)), key=lambda i: len(str(result[i].get("content", "")))
        )
        original = str(result[target_index].get("content", ""))
        keep_len = max(0, len(original) - chars_to_remove)
        result[target_index]["content"] = (
            original[:keep_len]
            + f"\n...[TRUNCATED: {len(original) - keep_len} chars removed -- "
            "original content exceeded the server's context window]"
        )
        return result

    @staticmethod
    def _prompt_stats(messages: list[dict[str, Any]]) -> tuple[int, int]:
        prompt_char_count = sum(len(str(message.get("content", ""))) for message in messages)
        return len(messages), prompt_char_count

    @staticmethod
    def _classify_backend_exception(exc: Exception) -> str:
        name = type(exc).__name__.lower()
        text = str(exc).lower()
        if "timeout" in name or "timeout" in text or "timed out" in text:
            return "timeout"
        if "404" in text or "not found" in text or "model" in text and "not" in text:
            return "model_not_found"
        if "connect" in text or "connection" in text or "refused" in text or "unreachable" in text:
            return "connection_failure"
        return "backend_error"

    def resolved_config(self) -> dict[str, Any]:
        return {
            "base_url": self.base_url,
            "api_key": "<redacted>" if self.api_key else "",
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "timeout": self.timeout,
            "extra_headers": sorted(self.extra_headers.keys()),
            "extra_body": self.extra_body,
            "mock_model": self.mock_model,
            "serving_backend": self.serving_backend,
        }
