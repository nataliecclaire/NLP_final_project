"""Figure 2 of the report: validation AUROC of correctness probes vs. log-probability.

Reads outputs/diagnostics/<dataset>_final_token/report.json for the three training
datasets: the selected probe's validation AUROC (check4_selected.val_auroc) and the
log-probability baseline on the same validation answers (probe_vs_logits["-lp_mean"]).

Usage: python scripts/plot_validation.py [out.pdf]   (needs matplotlib)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATASETS = [("triviaqa", "TriviaQA"), ("nq_open", "NQ-open"), ("web_questions", "WebQuestions")]
PROBE, LOGPROB = "#1757ac", "#f47230"  # same colors as the other report figures
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"


def load():
    probe, lp = [], []
    for name, _ in DATASETS:
        report = json.loads((ROOT / "outputs/diagnostics" / f"{name}_final_token" / "report.json").read_text())
        probe.append(report["check4_selected"]["val_auroc"])
        lp.append(report["probe_vs_logits"]["-lp_mean"])
    return probe, lp


def main(out: Path) -> None:
    probe, lp = load()
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": INK2, "axes.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2,
        "pdf.fonttype": 42, "legend.frameon": False,
    })
    fig, ax = plt.subplots(figsize=(3.3, 1.9))
    width = 0.36
    for k, (vals, color, label) in enumerate([(probe, PROBE, "Probe (correctness, final token)"),
                                              (lp, LOGPROB, "Log-probability")]):
        for i, v in enumerate(vals):
            x = i + (k - 0.5) * (width + 0.02)
            ax.bar(x, v - 0.5, bottom=0.5, width=width, color=color, label=label if i == 0 else None, zorder=2)
            ax.text(x, v + 0.008, f"{v:.2f}", ha="center", va="bottom", fontsize=6.8, color=INK)
    ax.set_ylim(0.5, 0.92)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9])
    ax.yaxis.grid(True, color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xticks(range(len(DATASETS)))
    ax.set_xticklabels([label for _, label in DATASETS], color=INK)
    ax.set_ylabel("Validation AUROC", color=INK)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=2, fontsize=6.8, handlelength=1.2)
    fig.tight_layout(pad=0.3)
    fig.savefig(out)
    print(f"wrote {out}")
    for (_, label), p, l in zip(DATASETS, probe, lp):
        print(f"{label:13s} probe {p:.3f}  log-prob {l:.3f}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "fig_validation.pdf")
