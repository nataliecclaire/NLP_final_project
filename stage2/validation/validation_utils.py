"""Shared, read-only input and metric helpers for the pilot validation scripts."""
import csv
import json
from pathlib import Path

from sklearn.metrics import cohen_kappa_score, confusion_matrix


def read_index(path, key="id"):
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        if path.suffix.lower() == ".csv":
            reader = csv.DictReader(handle)
            if key not in (reader.fieldnames or []):
                raise ValueError(f"{path}: missing column {key}")
            rows = list(reader)
        else:
            rows = [json.loads(line) for line in handle if line.strip()]
    indexed = {}
    for row in rows:
        value = row[key]
        if value is None or not str(value).strip():
            raise ValueError(f"{path}: empty {key}")
        rid = str(value).strip()
        if rid in indexed:
            raise ValueError(f"{path}: duplicate {key}: {rid}")
        indexed[rid] = row
    if not indexed:
        raise ValueError(f"{path}: no records")
    return indexed


def same_ids(left, right, description):
    if set(left) != set(right):
        raise ValueError(
            f"{description}: ID sets differ; "
            f"left-only={sorted(set(left) - set(right))}, "
            f"right-only={sorted(set(right) - set(left))}"
        )


def binary(value):
    """Convert known binary labels, preserving unknowns rather than coercing to 0."""
    if value is None:
        return None
    value = str(value).strip().lower()
    if value in {"", "u", "unknown", "unsure", "nan", "none", "null", "na", "n/a"}:
        return None
    if value in {"1", "1.0", "true"}:
        return 1
    if value in {"0", "0.0", "false"}:
        return 0
    raise ValueError(f"Unexpected binary label {value!r}")


def ratio(num, den):
    return num / den if den else None


def agreement_metrics(human, auto):
    if len(human) != len(auto):
        raise ValueError("Label lists have different lengths")
    n = len(human)
    matrix = confusion_matrix(human, auto, labels=[0, 1]).tolist() if n else [[0, 0], [0, 0]]
    tn, fp = matrix[0]
    fn, tp = matrix[1]
    # Kappa is undefined for empty sets or one identical constant label.
    kappa = float(cohen_kappa_score(human, auto, labels=[0, 1])) if len(set(human + auto)) > 1 else None
    return {
        "n": n,
        "agreement": ratio(tn + tp, n),
        "cohen_kappa": kappa,
        "confusion_matrix": matrix,
        "precision_positive": ratio(tp, tp + fp),
        "recall_positive": ratio(tp, tp + fn),
        "disagreements": fp + fn,
    }


def emit(result):
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
