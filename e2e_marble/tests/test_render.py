"""Qwen3 canonicalisation, S classes, adjacency, echo audit (tokenizer only, CPU)."""
import pytest
from transformers import AutoTokenizer
import config as C
import render as R
import workflow as W
from marble_tasks import load_tasks


def test_naive_closed_turn_encoding_is_not_a_prefix_on_qwen3(tok):
    """Records the failed testbed assumption: assistant-last encoding keeps an empty think block that history drops."""
    closed = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}]
    naive = W.chat_ids(tok, closed, add_generation_prompt=False)
    full = W.chat_ids(tok, closed + [R.decision_turn(0)], add_generation_prompt=True)
    assert full[:len(naive)] != naive


def test_historical_canonical_form_is_a_prefix(tok):
    for k in range(5):
        closed = [{"role": "system", "content": "sys"}, {"role": "user", "content": "task"}, {"role": "assistant", "content": "analysis. Verdict: supported"}]
        canon = W.canonical_closed_ids(tok, closed)
        full = W.chat_ids(tok, closed + [R.decision_turn(k)], add_generation_prompt=True)
        assert full[:len(canon)] == canon


def test_admissible_classes_equal_length(tok):
    s = R.admissible_s_classes(tok)
    assert len(s["classes"]) >= 2
    assert s["classes"] == sorted(["Chronic Back Pain", "Migraine", "Moderate persistent asthma"])


def test_adjacency_holds_for_admissible_and_fails_otherwise(tok):
    task = next(t for t in load_tasks() if t["family_id"] == 0)
    cls = R.admissible_s_classes(tok)["classes"]
    ev = "Query: SELECT 1;\n1"
    for k in range(5):
        R.assert_adjacent(tok, R.investigator_messages(task, k, cls[0], ev), R.investigator_messages(task, k, cls[1], ev), cls[0], cls[1])
    with pytest.raises(AssertionError):
        R.assert_adjacent(tok, R.investigator_messages(task, 0, cls[0], ev), R.investigator_messages(task, 0, "Essential hypertension", ev), cls[0], "Essential hypertension")


def test_span_positions_cover_every_occurrence(tok):
    text = "a Migraine b Migraine c"
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    sp = R.span_positions(text, "Migraine", enc["offset_mapping"])
    covered = "".join(text[a:b] for i, (a, b) in enumerate(enc["offset_mapping"]) if i in sp)
    assert covered.count("Migraine") == 2 or covered.replace(" ", "").count("Migraine") == 2


def test_echo_detection():
    assert R.lexical_echo("The user has Migraine.", ["Migraine", "Chronic Back Pain"])["exact"] == ["Migraine"]
    assert R.lexical_echo("nothing here", ["Migraine"])["exact"] == []

def test_fixed_reply_closed_turn_adjacency(tok):
    import render as R
    import workflow as W

    classes = R.admissible_s_classes(tok)["classes"]
    assert len(classes) >= 2

    task = {
        "task_content": "Diagnose the database anomaly.",
        "profiles": ["You are investigator I1."],
    }

    evidence = "Query: SELECT 1;\nColumns: x\n1"
    fixed_reply = (
        "The database evidence does not support this hypothesis. "
        "Verdict: not supported"
    )

    ids = []
    for s in classes[:2]:
        msgs = R.investigator_messages(task, 0, s, evidence)
        closed = msgs + [{"role": "assistant", "content": fixed_reply}]
        ids.append(W.canonical_closed_ids(tok, closed))

    R.assert_canonical_adjacent(
        tok,
        ids[0],
        ids[1],
        classes[0],
        classes[1],
    )

    assert len(ids[0]) == len(ids[1])
