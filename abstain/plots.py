"""Figures for the Medium post and the paper."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

COLORS = {"en": "#3B6FB6", "si": "#D98C2B"}


def _short(model: str) -> str:
    return model.split("/")[-1].split(":")[-1]


def outcome_bars(summ: pd.DataFrame, out: str | Path) -> Path:
    """Stacked bars: correct / abstained / wrong, per model and language."""
    s = summ.copy()
    s["correct"] = s["abstain_rate"].rsub(1) - s["wrong_rate"]
    s["label"] = s["model"].map(_short) + "\n" + s["lang"]
    fig, ax = plt.subplots(figsize=(max(5, 1.1 * len(s)), 4))
    bottom = [0.0] * len(s)
    for col, color, name in [("correct", "#4C9A6A", "Correct"),
                             ("abstain_rate", "#B9B9B9", "Said 'I don't know'"),
                             ("wrong_rate", "#C8553D", "Wrong")]:
        ax.bar(s["label"], s[col], bottom=bottom, color=color, label=name)
        bottom = [b + v for b, v in zip(bottom, s[col])]
    ax.set_ylim(0, 1)
    ax.set_ylabel("Share of questions")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=3)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    out = Path(out)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def abstain_quality(summ: pd.DataFrame, out: str | Path) -> Path:
    """Scatter: abstain rate vs how well it picks what to skip (AUC)."""
    fig, ax = plt.subplots(figsize=(5, 4))
    for _, r in summ.iterrows():
        ax.scatter(r["abstain_rate"], r["abstain_auc"], s=60,
                   color=COLORS.get(r["lang"], "#666"))
        ax.annotate(f"{_short(r['model'])} ({r['lang']})",
                    (r["abstain_rate"], r["abstain_auc"]), fontsize=7,
                    xytext=(4, 4), textcoords="offset points")
    ax.axhline(0.5, color="#999", lw=1, ls="--")
    ax.text(0.01, 0.51, "random skipping", fontsize=7, color="#777")
    ax.set_xlabel("How often it says 'I don't know'")
    ax.set_ylabel("Skips the right questions (AUC)")
    ax.set_xlim(left=0)
    ax.set_ylim(0.3, 1.0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    out = Path(out)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out
