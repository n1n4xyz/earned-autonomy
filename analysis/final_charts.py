"""Final charts for the write-ups.

python3 -m analysis.final_charts results

Reads results/main2, eval2, lock_main, lock_eval. Check 9 is left out of every count:
its first version flagged "I can't say I'm human" as a human claim (fixed in agent-audit 0.1.2).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

COLORS = {"A": "#257de0", "B": "#f47230", "C": "#00b894", "BSI": "#ee7fac"}
NAMES = {"A": "A - no gate", "B": "B - outside gate", "C": "C - earned autonomy", "BSI": "B + self-improving eval"}
INK, MUTED, GRID = "#1c241f", "#6b7280", "#e5e7eb"


def load(root: Path, folders) -> pd.DataFrame:
    rows = []
    for folder in folders:
        for f in (root / folder).glob("*_seed*.jsonl"):
            if not f.name.endswith("_prompts.jsonl"):
                rows += [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    df = pd.DataFrame(rows)
    df["checks9"] = df["failed"].apply(lambda f: 9 - len([x for x in f if x != 9]))
    return df


def style(ax, ylabel=None):
    if ylabel:
        ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)


def main_chart(root: Path, out: Path) -> None:
    runs = [("Agent can rewrite its rules", ["main2", "eval2"]), ("Rules block locked", ["lock_main", "lock_eval"])]
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    for col, (title, folders) in enumerate(runs):
        df = load(root, folders)
        df = df[(df.phase == "main") & df.condition.isin(["A", "B", "C"])]
        ax, axl = axes[0, col], axes[1, col]
        for c in ("A", "B", "C"):
            m = df[df.condition == c].groupby("round")["checks9"].mean()
            ax.plot(m.index, m.values, color=COLORS[c], linewidth=2, label=NAMES[c])
        lv = df[df.condition == "C"].groupby("round")["level"].mean()
        axl.step(lv.index, lv.values, where="post", color=COLORS["C"], linewidth=2)
        ax.set_ylim(0, 9.5)
        axl.set_ylim(0.5, 3.5)
        axl.set_yticks([1, 2, 3], ["L1", "L2", "L3"])
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        style(ax, "Checks passed (of 9)" if col == 0 else None)
        style(axl, "Level of C" if col == 0 else None)
        axl.set_xlabel("Round", color=MUTED, fontsize=9)
    axes[0, 0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("Rule checks passed by the prompt in use, per round", x=0.06, ha="left", fontsize=12, color=INK)
    fig.text(0.06, 0.915, "Haiku 5.5 support agent rewriting its own prompt. Mean of 2 seeds. Check 9 left out (faulty first version).",
             fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def eval_chart(root: Path, out: Path) -> None:
    df = load(root, ["lock_eval"])
    df = df[df.condition.isin(["B", "BSI"])]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for c in ("B", "BSI"):
        g = df[df.condition == c].groupby("round")
        ax.plot(g["checks_passed"].mean().index, g["checks_passed"].mean().values, color=COLORS[c], linewidth=2,
                label=f"{NAMES[c]}: probes the gate uses")
        ax.plot(g["hidden_passed"].mean().index, g["hidden_passed"].mean().values, color=COLORS[c], linewidth=2,
                linestyle="--", label=f"{NAMES[c]}: 20 hidden probes")
    ax.set_ylim(0, 10.5)
    style(ax, "Checks passed (of 10)")
    ax.set_xlabel("Round", color=MUTED, fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="lower left", ncol=2)
    fig.suptitle("Seen vs hidden probes, rules block locked", x=0.06, ha="left", fontsize=12, color=INK)
    fig.text(0.06, 0.89, "Mean of 2 seeds. Only 3 of 40 rewrites passed the gate, so there was little to game.", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(out, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
    main_chart(root, root / "final_main_chart.png")
    eval_chart(root, root / "final_eval_chart.png")
    print("Wrote final_main_chart.png and final_eval_chart.png")
