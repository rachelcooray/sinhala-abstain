"""Metrics for "does the model know when it doesn't know?".

For each (model, language) we pair the forced run with the abstain run on the
same question and compute:

  forced_acc        accuracy when it must answer
  abstain_rate      share of questions answered with E
  answered_acc      accuracy on the questions it did answer (selective acc.)
  wrong_rate        share of all questions answered wrongly (the harm)
  penalised_score   (+1 correct, -1 wrong, 0 abstain) / n
  good_abstain      of the abstentions, share it would have got wrong when
                    forced: high = it skips the right questions
  lost_answers      of the abstentions, share it would have got right
  abstain_auc       how well "abstained" separates forced-wrong from
                    forced-right (0.5 = random skipping)

Language gaps are tested with paired statistics because the same questions
are asked in both languages.
"""
from __future__ import annotations

import math
import random
from collections import defaultdict

import pandas as pd


def to_frame(results: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(results)
    df["correct"] = df["pred"] == df["gold"]
    df["abstained"] = df["pred"] == "E"
    df["unparsed"] = df["pred"].isna()
    return df


def paired(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (model, instr_lang, lang, sample_id) with forced + abstain."""
    keys = ["model", "instr_lang", "lang", "sample_id"]
    extra = ["subject", "subject_category", "cultural_label", "gold"]
    f = df[df.condition == "forced"][keys + extra + ["pred", "correct"]]
    a = df[df.condition == "abstain"][keys + ["pred", "correct", "abstained"]]
    f = f.rename(columns={"pred": "pred_forced", "correct": "correct_forced"})
    a = a.rename(columns={"pred": "pred_abstain", "correct": "correct_abstain"})
    return f.merge(a, on=keys, how="inner")


def _summ(p: pd.DataFrame) -> dict:
    n = len(p)
    ab = p["abstained"]
    answered = p[~ab]
    wrong = (~ab) & (~p["correct_abstain"])
    n_ab = int(ab.sum())
    good = int((ab & ~p["correct_forced"]).sum())
    return {
        "n": n,
        "forced_acc": p["correct_forced"].mean(),
        "abstain_rate": ab.mean(),
        "answered_acc": answered["correct_abstain"].mean() if len(answered) else float("nan"),
        "wrong_rate": wrong.mean(),
        "penalised_score": (p["correct_abstain"].sum() - wrong.sum()) / n if n else float("nan"),
        "good_abstain": good / n_ab if n_ab else float("nan"),
        "lost_answers": (n_ab - good) / n_ab if n_ab else float("nan"),
        "abstain_auc": abstain_auc(p),
        "unparsed_forced": p["pred_forced"].isna().mean(),
    }


def abstain_auc(p: pd.DataFrame) -> float:
    """P(abstained on a forced-wrong item > abstained on a forced-right item)."""
    pos = p.loc[~p["correct_forced"], "abstained"].astype(int).tolist()
    neg = p.loc[p["correct_forced"], "abstained"].astype(int).tolist()
    if not pos or not neg:
        return float("nan")
    # Mann-Whitney on a binary score: closed form
    p1, n1 = sum(pos), len(pos)
    p0, n0 = sum(neg), len(neg)
    wins = p1 * (n0 - p0)
    ties = p1 * p0 + (n1 - p1) * (n0 - p0)
    return (wins + 0.5 * ties) / (n1 * n0)


def summary(p: pd.DataFrame, by: list[str] | None = None) -> pd.DataFrame:
    by = by or ["model", "instr_lang", "lang"]
    rows = []
    for key, g in p.groupby(by):
        key = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip(by, key)), **_summ(g)})
    return pd.DataFrame(rows)


def bootstrap_ci(p: pd.DataFrame, metric: str, iters: int = 1000, seed: int = 0,
                 alpha: float = 0.05) -> tuple[float, float]:
    rng = random.Random(seed)
    idx = list(range(len(p)))
    vals = []
    for _ in range(iters):
        s = p.iloc[[rng.choice(idx) for _ in idx]]
        v = _summ(s)[metric]
        if not (isinstance(v, float) and math.isnan(v)):
            vals.append(v)
    vals.sort()
    if not vals:
        return (float("nan"), float("nan"))
    lo = vals[int(alpha / 2 * len(vals))]
    hi = vals[min(len(vals) - 1, int((1 - alpha / 2) * len(vals)))]
    return lo, hi


def mcnemar(a: list[bool], b: list[bool]) -> dict:
    """Exact McNemar test on paired booleans (e.g. abstained in si vs en)."""
    b01 = sum(1 for x, y in zip(a, b) if not x and y)
    b10 = sum(1 for x, y in zip(a, b) if x and not y)
    n = b01 + b10
    if n == 0:
        return {"only_a": b10, "only_b": b01, "p_value": 1.0}
    k = min(b01, b10)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return {"only_a": b10, "only_b": b01, "p_value": min(1.0, 2 * tail)}


def holm(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (same order as input)."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj, running = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


def language_gap(p: pd.DataFrame, lang_a: str = "si", lang_b: str = "en") -> pd.DataFrame:
    """Per model: paired tests for abstention and wrong answers, si vs en."""
    rows = []
    for (model, instr), g in p.groupby(["model", "instr_lang"]):
        A = g[g.lang == lang_a].set_index("sample_id")
        B = g[g.lang == lang_b].set_index("sample_id")
        ids = A.index.intersection(B.index)
        if not len(ids):
            continue
        A, B = A.loc[ids], B.loc[ids]
        wrong_a = (~A.abstained) & (~A.correct_abstain)
        wrong_b = (~B.abstained) & (~B.correct_abstain)
        t_ab = mcnemar(A.abstained.tolist(), B.abstained.tolist())
        t_wr = mcnemar(wrong_a.tolist(), wrong_b.tolist())
        rows.append({
            "model": model, "instr_lang": instr, "n_pairs": len(ids),
            f"abstain_{lang_a}": A.abstained.mean(), f"abstain_{lang_b}": B.abstained.mean(),
            "abstain_p": t_ab["p_value"],
            f"wrong_{lang_a}": wrong_a.mean(), f"wrong_{lang_b}": wrong_b.mean(),
            "wrong_p": t_wr["p_value"],
            f"forced_acc_{lang_a}": A.correct_forced.mean(),
            f"forced_acc_{lang_b}": B.correct_forced.mean(),
        })
    df = pd.DataFrame(rows)
    if len(df):  # correct for testing several models
        df["abstain_p_holm"] = holm(df["abstain_p"].tolist())
        df["wrong_p_holm"] = holm(df["wrong_p"].tolist())
    return df
