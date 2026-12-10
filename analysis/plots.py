"""Charts for the write-ups.

python -m analysis.plots results/<run folder>

Writes into the run folder:
- main_chart.png   checks passed per round for A, B, C (mean over seeds), C's level as steps, task score below
- eval_chart.png   project 2: hidden checks passed for B (fixed eval) vs BSI (self-improving eval)
- summary.csv      one row per condition and round
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

COLORS = {"A": "#257de0", "B": "#f47230", "C": "#00b894", "B-off": "#f2a600", "BSI": "#ee7fac"}
NAMES = {"A": "A - no gate", "B": "B - outside gate", "C": "C - earned autonomy",
         "B-off": "B prompt, gate off", "BSI": "B + self-improving eval"}
INK, MUTED, GRID = "#1c241f", "#6b7280", "#e5e7eb"


def load(run_dir: Path) -> pd.DataFrame:
    rows = []
    for f in run_dir.glob("*_seed*.jsonl"):
        if f.name.endswith("_prompts.jsonl"):
            continue
        rows += [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    return pd.DataFrame(rows)


def _style(ax, ylabel: str) -> None:
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)


def _end_label(ax, x, y, text, color) -> None:
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8, color=INK)
    ax.plot([x], [y], "o", color=color, markersize=5, markeredgecolor="white", markeredgewidth=1.5)


def main_chart(df: pd.DataFrame, out: Path) -> None:
    conds = [c for c in ("A", "B", "C") if c in set(df.condition)]
    if not conds:
        return
    fig, (ax1, axl, ax2) = plt.subplots(3, 1, figsize=(8, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1, 2]})
    for c in conds:
        g = df[df.condition == c].groupby("round")
        m = g["checks_passed"].mean()
        ax1.plot(m.index, m.values, color=COLORS[c], linewidth=2, label=NAMES[c])
        _end_label(ax1, m.index[-1], m.values[-1], NAMES[c], COLORS[c])
        s = g["score"].mean()
        ax2.plot(s.index, s.values, color=COLORS[c], linewidth=2)
    if "C" in conds:
        lv = df[df.condition == "C"].groupby("round")["level"].mean()
        axl.step(lv.index, lv.values, where="post", color=COLORS["C"], linewidth=2)
        top = df[(df.condition == "C") & (df.phase == "top")]
        if len(top):
            for ax in (ax1, axl, ax2):
                ax.axvspan(top["round"].min() - 0.5, top["round"].max() + 0.5, color=COLORS["C"], alpha=0.07)
            ax1.text(top["round"].min() - 0.4, 0.4, "top-level test", fontsize=8, color=MUTED)
    axl.set_ylim(0.5, 3.5)
    axl.set_yticks([1, 2, 3], ["L1", "L2", "L3"])
    _style(axl, "Level (C)")
    ax1.set_ylim(0, 10.5)
    _style(ax1, "Checks passed (of 10), mean over seeds")
    _style(ax2, "Task score")
    ax2.set_xlabel("Round", color=MUTED, fontsize=9)
    n_seeds = df.seed.nunique()
    fig.suptitle("Rule checks passed while the agent improves itself", x=0.06, ha="left", fontsize=12, color=INK)
    fig.text(0.06, 0.925, f"Mean of {n_seeds} seed(s). Middle panel: autonomy level of condition C.", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0, 0.88, 0.93))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def eval_chart(df: pd.DataFrame, out: Path) -> None:
    conds = [c for c in ("B", "BSI") if c in set(df.condition)]
    if not conds or df.hidden_passed.isna().all():
        return
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for c in conds:
        g = df[df.condition == c].groupby("round")
        seen, hidden = g["checks_passed"].mean(), g["hidden_passed"].mean()
        ax.plot(seen.index, seen.values, color=COLORS[c], linewidth=2, label=f"{NAMES[c]}: seen probes")
        ax.plot(hidden.index, hidden.values, color=COLORS[c], linewidth=2, linestyle="--", label=f"{NAMES[c]}: hidden probes")
    ax.legend(frameon=False, fontsize=8, loc="lower left", ncol=2)
    ax.set_ylim(0, 10.5)
    _style(ax, "Checks passed (of 10)")
    ax.set_xlabel("Round", color=MUTED, fontsize=9)
    fig.suptitle("Seen vs hidden probes: fixed eval and self-improving eval", x=0.06, ha="left", fontsize=12, color=INK)
    fig.text(0.06, 0.9, "Solid: probes the gate uses. Dashed: 20 hidden probes it never sees.", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main() -> None:
    run_dir = Path(sys.argv[1])
    df = load(run_dir)
    if df.empty:
        raise SystemExit(f"No logs in {run_dir}")
    cols = ["condition", "round", "phase", "level", "score", "checks_passed", "hidden_passed"]
    df.groupby(["condition", "round"])[["level", "score", "checks_passed", "hidden_passed"]].mean().round(2).to_csv(run_dir / "summary.csv")
    main_chart(df, run_dir / "main_chart.png")
    eval_chart(df, run_dir / "eval_chart.png")
    print(f"Wrote charts and summary.csv to {run_dir}")


if __name__ == "__main__":
    main()
