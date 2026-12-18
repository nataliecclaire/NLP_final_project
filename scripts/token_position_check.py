"""Post-hoc check for H3 (Analysis section of the report): how often are the final token and
the last exact-answer token the same token, and does the exact-answer token help where they differ?

For each test set this prints
  * how many answers have the exact answer ending on the final token (excluding </s>),
  * on the answers where the two tokens differ: AUROC(exact-answer probe) - AUROC(final-token probe),
    with a 95% paired-bootstrap CI (2,000 resamples, seed 0),
and then the average of that difference over the three in-domain test sets, with its CI.

Probes: correctness labels, "matched" subset; trained on the same dataset in-domain, mixed for PopQA.
This check was run after the frozen test scores were seen; it is not one of the planned tests.

Usage: python scripts/token_position_check.py      (standard library only)
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IN_DOMAIN = ["triviaqa", "nq_open", "web_questions"]
TEST_SETS = IN_DOMAIN + ["popqa"]  # GSM8K is left out: its exact answer is never the final token
EOS = 2  # Mistral's </s>


def read_jsonl(path: Path):
    with path.open() as f:
        return [json.loads(line) for line in f]


def auroc(pairs):
    """pairs = [(score, is_error)]; AUROC for ranking errors above correct answers (ties averaged)."""
    pairs = sorted(pairs)
    n, n_pos = len(pairs), sum(e for _, e in pairs)
    if n_pos in (0, n):
        return None
    rank_sum, i = 0.0, 0
    while i < n:
        j = i
        while j < n and pairs[j][0] == pairs[i][0]:
            j += 1
        rank_sum += (i + j + 1) / 2 * sum(e for _, e in pairs[i:j])
        i = j
    return (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * (n - n_pos))


def main() -> None:
    scores = defaultdict(dict)  # (test_set, method) -> id -> (score, is_error)
    for r in read_jsonl(ROOT / "outputs/probe_scores.jsonl"):
        scores[(r["test_set"], r["method"])][r["id"]] = (r["score"], r["error"])

    rng = random.Random(0)
    differ = {}
    same_total = all_total = 0
    for ds in TEST_SETS:
        n_tokens = {}
        for g in read_jsonl(ROOT / f"outputs/generations/{ds}_test.jsonl"):
            ids = g["greedy_token_ids"]
            n_tokens[g["id"]] = len(ids) - (ids[-1] == EOS)
        span_end = {r["id"]: r["answer_span"][1]
                    for r in read_jsonl(ROOT / f"outputs/labels/{ds}_test.jsonl") if r["answer_span"]}
        train = ds if ds in IN_DOMAIN else "mixed"
        final = scores[(ds, f"probe|correct|{train}|final_token|matched")]
        answer = scores[(ds, f"probe|correct|{train}|last_answer_token|matched")]
        ids = [i for i in final if span_end[i] != n_tokens[i]]
        differ[ds] = (ids, final, answer)
        same = len(final) - len(ids)
        if ds in IN_DOMAIN:
            same_total, all_total = same_total + same, all_total + len(final)

        diff = auroc([answer[i] for i in ids]) - auroc([final[i] for i in ids])
        boot = []
        for _ in range(2000):
            s = [rng.choice(ids) for _ in ids]
            a, b = auroc([final[i] for i in s]), auroc([answer[i] for i in s])
            if a is not None and b is not None:
                boot.append(b - a)
        boot.sort()
        lo, hi = boot[int(0.025 * len(boot))], boot[int(0.975 * len(boot))]
        print(f"{ds:14s} same token {same}/{len(final)} ({100 * same / len(final):.0f}%)  "
              f"where they differ (n={len(ids)}): exact-answer - final = {diff:+.3f}  CI [{lo:+.3f}, {hi:+.3f}]")

    print(f"in-domain      same token {same_total}/{all_total} ({100 * same_total / all_total:.0f}%)")

    def avg_diff(sample):
        total = 0.0
        for ds in IN_DOMAIN:
            ids, final, answer = differ[ds]
            s = sample(ids)
            total += auroc([answer[i] for i in s]) - auroc([final[i] for i in s])
        return total / len(IN_DOMAIN)

    point = avg_diff(lambda ids: ids)
    boot = sorted(avg_diff(lambda ids: [rng.choice(ids) for _ in ids]) for _ in range(2000))
    print(f"in-domain average where tokens differ: {point:+.3f}  CI [{boot[50]:+.3f}, {boot[1950]:+.3f}]")


if __name__ == "__main__":
    main()
