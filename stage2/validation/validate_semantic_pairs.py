#!/usr/bin/env python3
"""Compare blind human same-meaning annotations to the saved automatic cluster key."""
import argparse
from pathlib import Path

from validation_utils import agreement_metrics, binary, emit, read_index, same_ids

# These are the seven consultations recorded for the December 2026 pilot
# (not inferred from agreement, and not adjusted after inspecting outcomes).
PILOT_AI_ASSISTED = ("1", "2", "5", "16", "21", "24", "25")


def validate(manual, key, assisted, annotated=None):
    same_ids(manual, key, "Human audit vs automatic key")
    assisted = set(assisted)
    if assisted - set(manual):
        raise ValueError(f"Unknown AI-assisted pair IDs: {sorted(assisted - set(manual))}")
    if annotated is not None:
        same_ids(manual, annotated, "Human audit vs combined annotations")
    rows = {}
    for rid in manual:
        h = binary(manual[rid]["human_same"])
        a = binary(key[rid]["auto_same"])
        if a is None:
            raise ValueError(f"{rid}: missing automatic cluster decision")
        for col in ("id", "question", "answer_a", "answer_b"):
            if col in manual[rid] and col in key[rid] and manual[rid][col] != key[rid][col]:
                raise ValueError(f"{rid}: different {col} in annotation and key")
        if annotated is not None:
            row = annotated[rid]
            if binary(row["human_same"]) != h or binary(row["auto_same"]) != a:
                raise ValueError(f"{rid}: combined annotation differs")
            if binary(row["ai_assisted"]) != int(rid in assisted):
                raise ValueError(f"{rid}: combined AI-assisted flag differs")
        rows[rid] = (h, a)

    def summarize(ids):
        human = [rows[i][0] for i in ids]
        auto = [rows[i][1] for i in ids]
        result = agreement_metrics(human, auto)
        result["false_splits"] = result["confusion_matrix"][1][0]
        result["false_merges"] = result["confusion_matrix"][0][1]
        result["disagreement_pair_ids"] = [i for i in ids if rows[i][0] != rows[i][1]]
        return result

    comparable = [i for i, (h, _) in rows.items() if h is not None]
    independent = [i for i in comparable if i not in assisted]
    return {
        "selected_pairs": len(rows),
        "human_labels": {
            "different": sum(h == 0 for h, _ in rows.values()),
            "same": sum(h == 1 for h, _ in rows.values()),
            "uncertain": sum(h is None for h, _ in rows.values()),
        },
        "uncertain_pair_ids": [i for i, (h, _) in rows.items() if h is None],
        "ai_assisted_pair_ids": sorted(assisted),
        "ai_assisted_comparable_count": len(set(comparable) & assisted),
        "all_comparable": summarize(comparable),
        "independent": summarize(independent),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--human", type=Path)
    parser.add_argument("--key", type=Path)
    parser.add_argument("--annotated", type=Path,
                        help="Optional combined CSV with AI-assisted flags, for cross-checking")
    parser.add_argument("--ai-assisted", nargs="*", default=PILOT_AI_ASSISTED,
                        help="Known assisted IDs; default is the seven recorded pilot pairs. "
                             "Use the flag without IDs only for a verified unassisted audit.")
    args = parser.parse_args()
    audit_root = args.root / "automatic_audit"
    emit(validate(
        read_index(args.human or audit_root / "human_cluster_audit_working.csv", "pair_id"),
        read_index(args.key or audit_root / "cluster_audit_key.csv", "pair_id"),
        args.ai_assisted,
        read_index(args.annotated, "pair_id") if args.annotated else None,
    ))


if __name__ == "__main__":
    main()
