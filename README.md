# Probing LLMs for Factual Errors: The Roles of Training Labels, Dataset Diversity, and Token Position

Natalie McKenzie, Jenny Xie, Seongjun Park · Columbia COMS 4705 (Fall 2026) final project

We train linear probes on Mistral-7B-Instruct-v0.2 hidden states to flag wrong answers, and test three choices in a
2 × 2 × 2 design: the training label (correctness or semantic entropy), the training data (one dataset or a mix of
three) and the token read (final token or last exact-answer token). Probes are trained on TriviaQA, NQ-open and
WebQuestions, and tested on held-out questions from those datasets, PopQA and GSM8K. They are compared with
log-probability and semantic entropy baselines.

Results: [results/RESULTS_SUMMARY.md](results/RESULTS_SUMMARY.md) and [results/BOOTSTRAP.md](results/BOOTSTRAP.md).

## Pipeline

| Stage | What it does | Command | Hardware |
|---|---|---|---|
| 1. Generate | 1 greedy answer + 10 samples per question | `python scripts/generate.py --dataset all --split all` | GPU, ≈ 8 h on 2× T4 |
| 2. Label | correctness (LLM judge), answer span, semantic entropy | `bash stage2/kaggle_stage2.sh` and `bash stage2/kaggle_stage2_indomain.sh` | GPU, ≈ 2.3 h |
| 3. Extract | hidden states, 17 layers × 3 positions | `python scripts/extract.py --dataset all --split all --device auto` | GPU |
| 4. Probes | train grid (layer and C chosen on val), freeze, score tests once | `python scripts/train_probes.py`, then `--freeze`, then `--score` | CPU |
| 5. Evaluate | test AUROC table, bootstrap CIs and paired tests | `python scripts/summarize_test_scores.py` and `python scripts/bootstrap_ci.py` | CPU |

Stages 3–4 together took ≈ 1.6 h on Kaggle (2× T4). The exact scripts we ran are `scripts/kaggle_full_run.sh`,
`stage2/kaggle_stage2*.sh`, `scripts/kaggle_extract_probes.sh`, `scripts/kaggle_freeze_score.sh` and
`scripts/kaggle_bootstrap.sh`.

Generations, labels, frozen probes and per-question test scores are committed under `outputs/`, so stage 5 runs on
a laptop. The hidden states (2.5 GB) are not committed; re-create them with stage 3. Analysis and figure scripts
for the report are on the `team/analysis-report` branch.

## Setup

```bash
pip install -r requirements.txt
pip install vllm            # optional, GPU only: faster sampling and judging
python -m pytest -q         # GPU tests skip without CUDA
```

## Layout

```
config.yaml       all settings: seed, pinned model/dataset revisions, split sizes, decoding, paths
prompts.py        prompt templates and few-shot examples
halugen/          library code: data and splits, generation, extraction, probes, diagnostics
stage2/           labeling scripts
scripts/          command-line entry points
data/splits/      fixed, deduplicated splits (do not regenerate)
outputs/          generations, labels, probes, diagnostics, test scores
results/          summaries and bootstrap results
SCHEMA.md         generation file format; STAGE3_4.md: hidden-state and probe formats
```

## Notes

- The model runs in float16 throughout (the T4 has no bfloat16).
- Probes are frozen by SHA-256 hash before any test set is scored; `--score` refuses to run otherwise.
- Generation is resumable: re-run the same command after a disconnect.

## Acknowledgements

We thank our TA mentor, Rohun Agrawal. The exact-answer positions and prompt format adapt ideas from
[Orgad et al.'s released code](https://github.com/technion-cs-nlp/LLMsKnow). We use Hugging Face `transformers`,
vLLM, scikit-learn and the DeBERTa-large-MNLI checkpoint as released.
AI Usage: We used Claude (Anthropic) and ChatGPT (OpenAI) to assist with code generation.
