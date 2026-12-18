# Stage 2: pilot validation

These analysis scripts reconstruct the reported metrics from existing pilot
artifacts. They do not rerun Mistral/DeBERTa, generate labels, edit the automatic
outputs, or require a GPU. They are separate from the final-dataset pipeline.
Python 3.10+ and scikit-learn are required (install the project's requirements,
or `pip install scikit-learn`).

## Inputs

Supply the existing pilot artifacts in the following layout, or override each
input using the path flags documented by `--help`. The archive contains code
only: the data and annotations are not bundled. Use the original 50-question
pilot, not the refreshed full-dataset outputs.

```text
NLP_Project/
  pilot50/
    triviaqa_train_pilot50_v2.jsonl
    human_judge_validation_pilot50.csv
  automatic_audit/
    semantic_entropy_auto.jsonl
    human_cluster_audit_working.csv
    cluster_audit_key.csv
    cluster_audit_annotated.csv  # optional cross-check
```

The saved labels use `id`, `correct`, `cluster_ids`, and `semantic_entropy`.
Human correctness annotations use `id`, `human_correct`, `extraction_ok`.
The automatic entropy file uses `id`, `cluster_ids`, `semantic_entropy`.
Human pair annotations use `pair_id`, `human_same`; the automatic key uses
`pair_id`, `auto_same`. The optional combined CSV also contains
`ai_assisted`. Unknown labels are excluded; they are not counted as incorrect.
Duplicate IDs and mismatched ID sets raise an error rather than silently dropping
records.

## Run

From the root of the repository, after placing this directory at
`stage2/validation/`:

```bash
python stage2/validation/validate_correctness.py --root /path/to/NLP_Project
python stage2/validation/audit_semantic_entropy.py --root /path/to/NLP_Project
python stage2/validation/validate_semantic_pairs.py --root /path/to/NLP_Project
```

In Colab, mount Google Drive first, set the working directory to the repository
root, and run the same commands with
`--root /content/drive/MyDrive/NLP_Project` (prefix shell commands with `!`
when running them in a Python notebook cell).

For additional integrity checks, provide the original generation file to the
entropy audit using `--generation /content/drive/MyDrive/triviaqa_train.jsonl`
(50 matching question IDs and ten samples per question), and provide
`--annotated /content/drive/MyDrive/NLP_Project/automatic_audit/cluster_audit_annotated.csv`
to the pair audit to compare the combined file against the blind annotations
and automatic key. Use `--help` for all flags. Results are printed as JSON;
redirect stdout to save them separately if desired.

## Previously reported pilot results (reference, not hard-coded output)

| Validation | Metric |
|---|---|
| Greedy correctness | 48 comparable of 50; agreement 1.0000; kappa 1.0000 |
| Greedy extraction | 49/50 acceptable |
| Saved vs automatic SE | 45/50 vs 42/50 valid; 42 common valid |
| Cluster partition and entropy | 42/42 matches; zero changes on common subset |
| SE AUROC / AUPRC | 0.910557 / 0.833153 for both on the same 42 records |
| All annotated pairs | 149 comparable of 150; agreement 0.825503; kappa 0.643344 |
| Independent pair subset | 142 comparable; agreement 0.830986; kappa 0.655410 |
| Independent confusion matrix | [[73, 2], [22, 45]] |

Entropy uses empirical cluster frequencies and natural logarithms. Cluster
partitions are compared invariantly to numerical cluster-ID permutations,
assuming the same sample order. AUROC and average precision use incorrect
answers as the positive class and the same questions in both runs. Coverage
must be reported separately; matching valid records does not establish
reproducibility on excluded records.

The pair audit evaluates the *final cluster decision*, not direct NLI
classification. It reads the already-selected pairs and the original automatic
key; it does not reconstruct the random pair selection, perform new annotation,
or recompute the automatic key. The seven recorded AI-assisted pair IDs
(1, 2, 5, 16, 21, 24, 25) are excluded from the primary independent analysis
along with any uncertain annotations. Override these IDs only with the
documented assistance exclusions for a different audit. The confusion matrix
uses human labels for rows and automatic labels for columns, in order
different (0), same (1). False splits are human-same/auto-different; false
merges are human-different/auto-same.

## Limitations and provenance

This is a retrospective pilot analysis, not a full-dataset validation. The
analysis code was consolidated after the original notebook experiments using
the previously reported filenames, schemas and metrics. It checks actual
input values at runtime; real pilot inputs must be provided to verify the
reported figures. The original manual labels and automatic key should remain
unchanged. The human audit represents one reviewer, and the pairs are not
independent observations across questions.
