#!/usr/bin/env python3
"""Compare the saved pilot correctness labels and human annotations."""
import argparse
from pathlib import Path

from validation_utils import agreement_metrics, binary, emit, ratio, read_index, same_ids


def validate(labels, human):
    same_ids(labels, human, "Correctness validation")
    auto_values, human_values, extraction_values = {}, {}, {}
    for rid in labels:
        auto_values[rid] = binary(labels[rid]["correct"])
        human_values[rid] = binary(human[rid]["human_correct"])
        extraction_values[rid] = binary(human[rid]["extraction_ok"])
    comparable = [i for i in labels if auto_values[i] is not None and human_values[i] is not None]
    valid_extraction = [v for v in extraction_values.values() if v is not None]
    return {
        "questions": len(labels),
        "automatic_correctness": {
            "correct": sum(v == 1 for v in auto_values.values()),
            "incorrect": sum(v == 0 for v in auto_values.values()),
            "unavailable": sum(v is None for v in auto_values.values()),
        },
        "excluded_correctness_ids": sorted(set(labels) - set(comparable)),
        "correctness": agreement_metrics(
            [human_values[i] for i in comparable],
            [auto_values[i] for i in comparable],
        ),
        "greedy_extraction": {
            "acceptable": sum(v == 1 for v in valid_extraction),
            "reviewed": len(valid_extraction),
            "unavailable": len(labels) - len(valid_extraction),
            "acceptable_fraction_reviewed": ratio(sum(v == 1 for v in valid_extraction), len(valid_extraction)),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."),
                        help="Directory containing pilot50/ and automatic_audit/")
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--human", type=Path)
    args = parser.parse_args()
    emit(validate(
        read_index(args.labels or args.root / "pilot50/triviaqa_train_pilot50_v2.jsonl"),
        read_index(args.human or args.root / "pilot50/human_judge_validation_pilot50.csv"),
    ))


if __name__ == "__main__":
    main()
