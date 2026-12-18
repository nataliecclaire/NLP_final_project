#!/usr/bin/env python3
"""Audit saved vs. automatic semantic entropy on the same questions; no inference."""
import argparse
import math
from collections import Counter
from pathlib import Path

from sklearn.metrics import average_precision_score, roc_auc_score
from validation_utils import binary, emit, read_index, same_ids, ratio


def entropy(clusters):
    return -sum((n / len(clusters)) * math.log(n / len(clusters))
                for n in Counter(clusters).values())


def canonical_partition(clusters):
    """Ignore arbitrary cluster-ID numbering while preserving sample order."""
    mapping = {}
    return [mapping.setdefault(c, len(mapping)) for c in clusters]


def valid_entropy(rows):
    valid = {}
    for rid, row in rows.items():
        value = row["semantic_entropy"]
        if value is None:
            continue
        value = float(value)
        if math.isnan(value):
            continue
        if not math.isfinite(value) or value < -1e-6:
            raise ValueError(f"{rid}: invalid semantic entropy {value}")
        valid[rid] = value
    return valid


def verify_clusters(rows, values, expected_samples, tolerance):
    mismatches = []
    for rid, value in values.items():
        clusters = rows[rid]["cluster_ids"]
        if (not isinstance(clusters, list) or len(clusters) != expected_samples
                or any(c is None or isinstance(c, bool) or not isinstance(c, (int, str))
                       or c == "" or c == -1 or c == "-1" for c in clusters)):
            raise ValueError(f"{rid}: invalid cluster IDs for a non-null entropy value")
        if not math.isclose(entropy(clusters), value, rel_tol=0, abs_tol=tolerance):
            mismatches.append(rid)
    return sorted(mismatches)


def performance(y, scores):
    if len(set(y)) < 2:
        return {"auroc": None, "auprc_average_precision": None}
    return {"auroc": float(roc_auc_score(y, scores)),
            "auprc_average_precision": float(average_precision_score(y, scores))}


def audit(old, new, samples_per_question=10, tolerance=1e-6, generations=None):
    same_ids(old, new, "Saved vs automatic entropy")
    if generations is not None:
        same_ids(old, generations, "Pilot vs generation")
        for rid, row in generations.items():
            if len(row["samples"]) != samples_per_question:
                raise ValueError(f"{rid}: unexpected number of generated samples")
    old_values, new_values = valid_entropy(old), valid_entropy(new)
    old_bad = verify_clusters(old, old_values, samples_per_question, tolerance)
    new_bad = verify_clusters(new, new_values, samples_per_question, tolerance)
    common = sorted(set(old_values) & set(new_values))
    changed_entropies = [i for i in common if not math.isclose(
        old_values[i], new_values[i], rel_tol=0, abs_tol=tolerance)]
    changed_partitions = [i for i in common if canonical_partition(old[i]["cluster_ids"])
                          != canonical_partition(new[i]["cluster_ids"])]
    correctness = {i: binary(old[i]["correct"]) for i in common}
    comparable = [i for i in common if correctness[i] is not None]
    y = [1 - correctness[i] for i in comparable]  # Incorrect = positive.
    return {
        "matched_ids": len(old),
        "generation_input_checked": generations is not None,
        "saved_valid": len(old_values),
        "automatic_valid": len(new_values),
        "saved_coverage": ratio(len(old_values), len(old)),
        "automatic_coverage": ratio(len(new_values), len(old)),
        "common_valid": len(common),
        "changed_entropy_ids": changed_entropies,
        "changed_partition_ids": changed_partitions,
        "common_entropy_matches": len(common) - len(changed_entropies),
        "common_partition_matches": len(common) - len(changed_partitions),
        "saved_entropy_recomputation_mismatches": old_bad,
        "automatic_entropy_recomputation_mismatches": new_bad,
        "new_failure_ids": sorted(set(old_values) - set(new_values)),
        "recovered_ids": sorted(set(new_values) - set(old_values)),
        "performance_comparable": len(comparable),
        "performance_positive_class": "incorrect",
        "saved_performance": performance(y, [old_values[i] for i in comparable]),
        "automatic_performance": performance(y, [new_values[i] for i in comparable]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--original", type=Path)
    parser.add_argument("--automatic", type=Path)
    parser.add_argument("--generation", type=Path, help="Optional original generation JSONL")
    parser.add_argument("--samples-per-question", type=int, default=10)
    parser.add_argument("--tolerance", type=float, default=1e-6)
    args = parser.parse_args()
    if args.samples_per_question < 1 or not math.isfinite(args.tolerance) or args.tolerance < 0:
        parser.error("Expected positive sample count and finite nonnegative tolerance")
    emit(audit(
        read_index(args.original or args.root / "pilot50/triviaqa_train_pilot50_v2.jsonl"),
        read_index(args.automatic or args.root / "automatic_audit/semantic_entropy_auto.jsonl"),
        args.samples_per_question, args.tolerance,
        read_index(args.generation) if args.generation else None,
    ))


if __name__ == "__main__":
    main()
