# Probing LLMs for Factual Errors: The Roles of Training Labels, Dataset Diversity, and Token Position

Natalie McKenzie, Jenny Xie, Seongjun Park · Columbia COMS 4705 (Fall 2026) final project · TA mentor: Rohun Agrawal

**TL;DR.** A linear probe on a language model's hidden states can flag a wrong answer from a single forward pass.
We test three published ideas for making such probes generalize (semantic-entropy labels, mixed training data,
reading the exact-answer token) in one controlled 2 × 2 × 2 design on Mistral-7B-Instruct-v0.2.
Correctness probes beat the free log-probability baseline on familiar questions, tie it on a similar factual
dataset (PopQA) and lose to it on math (GSM8K). None of the three ideas helped reliably. Where probes add value
is on errors the model repeats consistently, which sampling-based semantic entropy cannot see.

[Overview](#overview) · [Results](#results) · [Repository structure](#repository-structure) ·
[Requirements](#requirements) · [Reproducing the experiments](#reproducing-the-experiments) ·
[Working from the released outputs](#working-from-the-released-outputs-cpu-only) · [Tests](#tests) ·
[Notes](#notes) · [Citation](#citation)

---

## Overview

**Question.** For each factual question, the model gives one greedy answer. A probe reads one hidden state of that
answer and predicts whether it is wrong. We ask which design choices make the probe work on questions unlike its
training data.

**The 2 × 2 × 2 design.** Three factors with two levels each. The model, the classifier (L2-regularized
logistic regression) and the training budget (1,200 questions) stay fixed.

| Factor | Level A | Level B | Hypothesis tested |
|---|---|---|---|
| Training label | Correctness: is the answer wrong? | Semantic entropy (SE): are 10 samples in disagreement? ([Kossen et al.](https://arxiv.org/abs/2406.15927)) | H1: SE labels transfer better |
| Training data | One dataset | Mixed: 400 questions from each of three datasets | H2: mixed training is better on PopQA |
| Token position | Final generated token | Last token of the exact answer span ([Orgad et al.](https://arxiv.org/abs/2410.02707)) | H3: the answer token is better in-domain |

A fourth hypothesis, H4, predicts that no probe beats log-probability on GSM8K by more than 0.05.

**Data.** Questions are normalized and deduplicated within and across datasets before splitting (seed 42).
No question appears in more than one split.

| Dataset | Train | Val | Test | Role of the test set |
|---|---|---|---|---|
| TriviaQA | 1,200 | 300 | 300 | in-domain |
| NQ-open | 1,200 | 300 | 300 | in-domain |
| WebQuestions | 1,200 | 300 | 300 | in-domain |
| PopQA | – | – | 500 | near transfer (long-tail facts) |
| GSM8K | – | – | 500 | far transfer (math) |

**Baselines.** Both use no hidden states and are scored on exactly the same answers as the probes.

- **Log-probability** (`-lp_mean`): minus the mean token log-probability of the greedy answer. It comes free with generation.
- **Semantic entropy**: entropy over meaning clusters of 10 sampled answers. It costs 11× the generation of a probe.

**Protocol.** Layer (0, 2, …, 32) and regularization strength C (10⁻⁴ to 10²) are chosen on val only. All 72 probes
are then frozen by SHA-256 hash before any test answer is scored, and test sets are scored exactly once.
Error detection is reported as AUROC (0.5 = chance, 1 = perfect ranking), with 95% percentile-bootstrap CIs
and paired tests (2,000 resamples).

## Results

Test AUROC for correctness probes at the final token. Bold = significantly different from `-lp_mean`
(paired bootstrap, p < 0.05).

| Test set | n (errors) | Probe, same dataset | Probe, mixed | `-lp_mean` | Semantic entropy |
|---|---|---|---|---|---|
| TriviaQA | 286 (100) | 0.819 | 0.831 | 0.797 | 0.791 |
| NQ-open | 270 (148) | **0.785** | 0.740 | 0.698 | 0.765 |
| WebQuestions | 271 (102) | 0.700 | 0.685 | 0.633 | 0.630 |
| PopQA | 431 (320) | – | 0.801 | 0.810 | 0.812 |
| GSM8K | 464 (218) | – | **0.599** | 0.690 | 0.795 |

Semantic entropy is scored on the answers that have it (215–464 per test set).

| Hypothesis | Outcome |
|---|---|
| H1: SE labels transfer better | Not supported. Correctness probes beat SE probes on every factual test set (+0.05 to +0.09, all CIs above 0); tied on GSM8K. |
| H2: mixed training helps on PopQA | Partly supported. +0.029 on PopQA [+0.009, +0.050]; never better than the same-dataset probe in-domain, and worse on NQ-open (−0.044). |
| H3: answer token helps in-domain | Not supported. Within 0.02 of the final token in-domain; +0.035 on PopQA. |
| H4: no gain over log-prob on GSM8K | Supported. All eight correctness probes score below `-lp_mean` on GSM8K. |

**Which errors each method catches.** On errors the model repeats across all its samples (low SE), the mixed probe
flags 33–72% at a fixed flagging rate on the four factual test sets, against 22–54% for log-probability and 0–52%
for semantic entropy. On errors where samples disagree, semantic entropy catches the most (84–100%).

Full write-ups: [results/RESULTS_SUMMARY.md](results/RESULTS_SUMMARY.md) (every stage, with training checks) and
[results/BOOTSTRAP.md](results/BOOTSTRAP.md) (CIs and paired tests). All 160 probe × test-set rows are in
[outputs/probe_test_auroc.csv](outputs/probe_test_auroc.csv) and [results/bootstrap_ci.csv](results/bootstrap_ci.csv).

## Repository structure

```
config.yaml              every setting: seed, pinned model/dataset revisions, split sizes, decoding, paths
prompts.py               prompt templates and the 3 few-shot examples
halugen/                 library code
  data.py, splits.py       dataset loading, normalization, dedup, fixed splits
  pipeline.py, *_backend.py  greedy + sampled generation (HF transformers, vLLM)
  extract.py               stage 3: hidden states at 3 positions x 17 layers
  probes.py                stage 4: probe grid, selection, freeze, test scoring
  diagnostics.py           C sweeps, layer sweeps, learning curves, shuffled-label control
stage2/                  labeling: LLM judge, answer spans, semantic entropy (see stage2/FULL_DATASET_READINESS_README.md)
scripts/                 command-line entry points for every stage (below)
data/splits/             fixed splits, few-shot examples, dedup log (committed; do not regenerate)
outputs/
  generations/           stage 1: greedy answer, token ids, log-probs, 10 samples per question
  labels/                stage 2: correctness, answer span, semantic entropy
  hidden_states_reports/ stage 3 gate-check reports (the 2.5 GB hidden states themselves are not in the repo)
  probes/                stage 4: 72 frozen probes, selection_log.csv, FROZEN.json (hashes)
  diagnostics/           training checks and figures per dataset and position
  probe_scores.jsonl     per-question test scores for every probe
results/                 summaries, bootstrap CIs, LaTeX tables
logs/                    logs of the runs that produced the committed outputs
tests/                   pytest; GPU tests skip without CUDA
SCHEMA.md, STAGE3_4.md   file formats for stages 1 and 3–4
```

## Requirements

| Stage | Hardware we used | Wall time |
|---|---|---|
| 1. Generation (5,500 + 900 questions, 1 greedy + 10 samples each) | Kaggle, 2× T4 | ≈ 8 h |
| 2. Labeling (judge, spans, semantic entropy) | Kaggle, 2× T4 | ≈ 2.3 h |
| 3–4. Hidden states, probe grid, diagnostics | Kaggle, 2× T4 | ≈ 1.6 h |
| 4. Freeze and score | CPU | minutes |
| 5. Bootstrap | CPU | ≈ 10 min |

Stages 1–3 need a GPU that holds the 7B model in float16 (about 15 GB of weights). We used float16 throughout
because the T4 has no bfloat16. Stages 4–5 and the tests run on a laptop CPU.

```bash
pip install -r requirements.txt
pip install vllm            # optional, GPU only: faster sampling and judging
```

The model is not gated. A Hugging Face read token (`huggingface-cli login`) only makes the download less likely
to be rate-limited.

## Reproducing the experiments

Each stage reads the previous stage's files under `outputs/`, so the stages run in order. The committed outputs
let you start from any stage. Each `scripts/kaggle_*.sh` file is the exact script we ran on Kaggle for that stage.

**1. Generate answers** (GPU; resumable: re-run the same command after a disconnect)

```bash
python scripts/generate.py --dataset all --split all            # greedy -> sample -> merge
# what we ran on 2x T4: bash scripts/kaggle_full_run.sh
```

Flags: `--phase greedy|sample|merge|all`, `--dataset <name>|all`, `--split train|val|test|all`, `--limit N`.
`data/splits/` is already built; `scripts/make_splits.py` documents how.

**2. Label answers** (GPU): Mistral judges correctness and extracts the answer span; DeBERTa-large-MNLI clusters
the 10 samples for semantic entropy; GSM8K is graded by its final number.

```bash
bash stage2/kaggle_stage2.sh            # train, val, PopQA, GSM8K
bash stage2/kaggle_stage2_indomain.sh   # the 900 in-domain test questions
```

**3. Extract hidden states** (GPU): re-runs the model on the saved token ids and stores 17 layers at the end of
the question, the final token and the last answer token. Gate checks confirm the positions and log-probabilities match generation.

```bash
python scripts/extract.py --dataset all --split all --device auto
```

**4. Train, freeze and score probes** (CPU)

```bash
python scripts/train_probes.py --parity    # our L-BFGS trainer vs. scikit-learn
python scripts/train_probes.py             # full grid; layer and C chosen on val only
python scripts/probe_diagnostics.py --dataset triviaqa --position final_token   # training checks, per dataset/position
python scripts/train_probes.py --freeze    # hash every probe
python scripts/train_probes.py --score     # score the test sets once (refused before --freeze)
python scripts/summarize_test_scores.py    # test AUROC table with log-prob baselines
# what we ran: bash scripts/kaggle_extract_probes.sh (stages 3-4), then bash scripts/kaggle_freeze_score.sh
```

**5. Bootstrap CIs and paired tests** (CPU)

```bash
python scripts/bootstrap_ci.py --n-boot 2000 --seed 0    # writes results/BOOTSTRAP.md and results/bootstrap_ci.csv
```

| Stage | Kaggle script | Kaggle notebook (version) |
|---|---|---|
| Generation | `scripts/kaggle_full_run.sh` | `notebookc5574483c1` |
| Labeling | `stage2/kaggle_stage2.sh`, `stage2/kaggle_stage2_indomain.sh` | `notebookb1d5465eff` (v1–v2) |
| Extraction, probes, diagnostics | `scripts/kaggle_extract_probes.sh` | `notebookb1d5465eff` (v3) |
| Freeze and score | `scripts/kaggle_freeze_score.sh` | `notebook7c9f2f43a4` (v1) |
| Bootstrap | `scripts/kaggle_bootstrap.sh` | `notebook7c9f2f43a4` (v2) |

## Working from the released outputs (CPU only)

Generations, labels, frozen probes and per-question test scores are committed, so the evaluation can be redone
without a GPU:

```bash
python scripts/summarize_test_scores.py      # test AUROC table (outputs/probe_test_auroc.csv)
python scripts/bootstrap_ci.py               # CIs and paired tests; our run reproduced byte-identically on a laptop
python scripts/token_position_check.py       # post-hoc check on the answer-token vs. final-token comparison
python scripts/plot_validation.py val.pdf    # validation AUROC figure (needs matplotlib)
```

Retraining the probes needs the hidden states, which are too large for the repo (2.5 GB). Re-create them with
stage 3. The factor-effect, transfer and error-type analyses (the design-choice and error-type figures in the
report) are in `scripts/analysis_extra.py` and `scripts/make_figures.py` on the `team/analysis-report` branch.

## Tests

```bash
python -m pytest -q
```

CPU tests use a tiny random Mistral and synthetic features with a planted signal. They cover padding, token
offsets, end-of-sequence handling, resumption, probe selection, freezing and tamper detection. GPU tests skip
without CUDA.

## Notes

- **Same-model judge.** Mistral-7B-Instruct grades its own answers. On a 50-question pilot it agreed with manual
  review on 48 of 48 answers (κ = 1.0); manual review was used only to measure agreement, never to change a label.
- **Clustering model.** Semantic entropy uses `microsoft/deberta-large-mnli`. The milestone report named `deberta-v2-xlarge-mnli` by mistake.
- **Trailing `</s>`.** Generation files keep the end-of-sequence token; stages 2–4 drop it when reading, so no saved position lands on it.
- **Token caps.** 256 new tokens for factual questions and 1,024 for GSM8K; they cut off 0.1% and 0.6% of answers.
- **Dropped records.** Answers with no extracted answer span or a missing label are not scored, leaving 270–286 of
  300 per in-domain test set, 431 of 500 for PopQA and 464 of 500 for GSM8K.
- **Multiple comparisons.** p-values are not corrected, so read a single p ≈ 0.03 with care.
- **Sampling backends.** Samples generated with vLLM start with a space; the in-domain test samples (Hugging Face) do not. Clustering strips spaces before comparing.
- **Resumability.** Generation appends one fsynced line per question, and each question's sampling seed comes from
  (seed, id), so a resumed run matches an uninterrupted one. Resuming with changed settings is refused.
- **Colab.** Older Colab drivers (`colab_run.ipynb`, `colab_indomain_test.ipynb`, `colab_extract_probe.ipynb`) are kept for reference; the final runs used the Kaggle scripts above.

## Citation

```bibtex
@misc{mckenzie2026probing,
  title  = {Probing {LLMs} for Factual Errors: The Roles of Training Labels, Dataset Diversity, and Token Position},
  author = {McKenzie, Natalie and Xie, Jenny and Park, Seongjun},
  year   = {2026},
  note   = {Columbia University COMS 4705 final project},
  howpublished = {\url{https://github.com/nataliecclaire/NLP_final_project}}
}
```

## Acknowledgements

We thank our TA mentor, Rohun Agrawal. The exact-answer positions and prompt format adapt ideas from
[Orgad et al.'s released code](https://github.com/technion-cs-nlp/LLMsKnow). We use Hugging Face `transformers`,
vLLM, scikit-learn and the DeBERTa-large-MNLI checkpoint as released.
