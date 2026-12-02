# This is the research artifact of our paper titled "On the (In)feasibility of Localized Protection for Latent Communication in Multi-Agent LLM Systems"

This reproducibility package contains the experimental implementation,
frozen protocols, reference results and offline verification scripts for the manuscript's tables, figures and
quantitative claims.

**Status of this copy.** It is prepared for double-anonymous review. Most files are byte-identical copies of the
original research files. 135 files carry machine-specific paths (which contain a personal username) or a person's name;
these are shipped as **review-safe derivatives** and are listed in `docs/RELEASE_PROVENANCE.md`. 


![Study Overview](Localized_Privacy_Overview.png)

## What the study does

A receiving agent may continue a task from a released KV cache. The study asks whether protecting only **selected token
positions** or **selected layers** prevents recovery of a protected attribute *S* while preserving the receiver's task
performance, and whether **whole-cache** clipping and Gaussian noise can achieve both.

| Research question | Experiment | Location |
|---|---|---|
| RQ1 position locality, RQ2 layer locality | LR/MLP probes on KV entries outside the replaced value span; 3 models x 4 domains x 7 layers x 2 probes (168 configurations) | `experiments/prisml_attack_a2_*`, `results/retrospective_correction_2026-10-20_locality_grouping/` |
| RQ3 structural locality | tokenizer-only paired length classification with block rounding | `experiments/prisml_attack_a4_main.py`, `experiments/prisml_a4_grouped_blocksweep.py` |
| RQ4 release-wide viability (controlled) | Qwen3-32B whole-cache clipping and noise; 44 configurations; judge-scored utility and probe distinguishability | `experiments/gate3r_stage4_*_qwen3_32b.py` |
| RQ4 end to end | MARBLE database-diagnosis workflow (5 investigators, 1 decision agent); conditions C0, C1, C2, C3 and ClipOnly; continuation attacker; smaller noise; StructGauss; Llama-3.3-70B; padding; layer restoration | `e2e_marble/`, `results/e2e_marble/`, `results/revision_r6_depth/`, `results/revision_r5_structural/` |

## Contents

```
README.md, requirements.txt, requirements-experiments.txt, .gitignore
prism_ai/       four leaf modules vendored from an earlier research code base used by the study (Gaussian mechanism,
                RDP accountant, AUROC advantage, judge client); package markers written for this artifact
experiments/    locality (A2/A3), structural (A4) and whole-cache Gaussian experiment code
e2e_marble/     end-to-end workflow, protections, probes, utility; revision_r1/r2/r4/r6/r7 follow-ups; unit tests
results/        reference outputs of every reported experiment, run-time freeze records, and the analysis scripts that produced them
data/           end-to-end per-workflow records, C0 probe features, MARBLE evidence bundles, Gaussian-test generations
docs/           REPRODUCIBILITY.md, LIMITATIONS.md, RELEASE_PROVENANCE.md, THIRD_PARTY.md, 
                release/ (packaging manifest, checksums, derivative change record)
```

## Requirements

| Path | Hardware | Software |
|---|---|---|
| **Offline verification** | CPU, about 2 GB RAM | **Python >= 3.11** (the pinned scikit-learn 1.9.0 and SciPy 1.17.1 declare `Requires-Python >=3.11`), `requirements.txt` |
| **Re-execution** | 80 GB-class NVIDIA GPUs (H100 used): one for Qwen3-32B, two for Llama-3.3-70B, plus one for the judge | `requirements-experiments.txt` (pandas 3.0.5 also requires Python >= 3.11), model weights, Docker for MARBLE evidence, and the scenario corpus (not included) |

The original runs used Python 3.11.15. Compatibility with other Python versions has not been tested.

## What can be verified, in three tiers

Original model inference was **not** re-run to prepare this package. The verification scripts check reported numbers
against shipped files at three levels of independence:

| Tier | Meaning | Manuscript results |
|---|---|---|
| **Tier 1: recomputed from shipped inputs** | The value is derived again from lower-level shipped data. | End-to-end utility (Hit@2, R_parse, R_valid, task-bootstrap CIs) re-parsed from decoded decision texts; decision rule; cache-verification counts; refit of the C0 LR/MLP probes on shipped features (optional, `--refit-c0-probe`); continuation-attacker macro-F1 from per-release predictions; Gaussian calibration m(ε), σ, ρ; Wilson intervals; Holm corrections; paired-length sensitivity; StructGauss weight normalization |
| **Tier 2: recomputed from saved predictions** | The statistics are recomputed, but the predictions come from probes that are not refit here, because the features are not shipped. | Locality main grid (Table I, Fig. 2): macro-F1, permutation chance and p, group-bootstrap CI and recovery criterion for all 336 corrected cells |
| **Tier 3: read from stored results** | The value is compared with a saved output whose producer needs unshipped inputs. **This is not independent reproduction.** | Layer-0 and suffix analyses; per-layer and max-statistic probe results for C2, C3, StructGauss, Llama-3.3-70B, layer restoration and smaller noise; Gaussian-test judge outcomes and AUROC advantages; StructGauss layer weights (their calibration inputs are not shipped) |

`docs/REPRODUCIBILITY.md` assigns every table, figure and claim to a tier and a check ID.

## Offline verification commands

```bash
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
python scripts/verify_manuscript_claims.py                    # 73 checks (Tiers 1-3)
python scripts/verify_manuscript_claims.py --refit-c0-probe   # 73 + optional refit check F1 = 74 checks
python scripts/check_provenance.py                            # packaging integrity; freeze-record hashes: verifiable / attested / not shipped
python scripts/make_figures.py --out figures_regenerated      # plotted data of Figures 2-8 (PDF + CSV); styling differs from the paper
pytest -q tests/
```


**In-place writes.** The original analysis and experiment scripts under `results/`, `experiments/` and `e2e_marble/`
write their outputs to the same paths as the shipped reference results. Run them only on a copy of the package.

## Re-running experiments

`docs/REPRODUCIBILITY.md` (section "Re-execution") lists the external resources, environment variables and the full
command path for each experiment. Re-execution needs:
- the gated model weights (Gemma-3-27B and Llama-3.3-70B are gated);
- a Mistral-Small-24B judge behind a local OpenAI-compatible server;
- MARBLE at commit `8d60fa17`;
- the AgentLeak-derived scenario corpus, which is **not redistributed**.

The end-to-end runners refuse to start unless the code matches the run-time freeze records. They will refuse in this
package, because derivatives and unshipped frozen inputs change the hashes (see `docs/LIMITATIONS.md`).

## Limitations (summary)

- **Inputs not included.** The scenario corpus, the pooled locality features (2.6 GB), the suffix features (20 GB),
  end-to-end features other than C0's, the StructGauss calibration intermediates, and the raw records of R2, R4 and R7
  are not included.
- **Hash-chain coverage.** 226 hashes in the shipped freeze records can be checked directly, 93 can only be confirmed
  against the packaging manifest because the referenced file is a derivative here, and 88 point to objects that are not
  shipped (`docs/RELEASE_PROVENANCE.md`).

