"""Run the abstention eval and write tables + figures.

Example (Colab or laptop):
  export OPENROUTER_API_KEY=...
  python run_eval.py --models openrouter:qwen/qwen3-8b openrouter:google/gemma-3-12b-it \
      --n 300 --out results/

  # an open model on a free Colab T4
  python run_eval.py --models hf:Qwen/Qwen3-4B --n 200 --out results/

  # just re-analyse what is already in results/raw.jsonl
  python run_eval.py --analyse-only --out results/
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from abstain import metrics, plots
from abstain.backends import make_backend
from abstain.data import load_global_mmlu, parallel_sample
from abstain.runner import load_results, run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--langs", nargs="+", default=["si", "en"])
    ap.add_argument("--n", type=int, default=300, help="questions per language")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--instr-lang", choices=["en", "si"], default="en",
                    help="language of the instructions (question text is always in --langs)")
    ap.add_argument("--only-annotated", action="store_true",
                    help="only questions with a CS/CA cultural label")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="results")
    ap.add_argument("--analyse-only", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    raw_path = out / "raw.jsonl"

    if not args.analyse_only:
        rows = {lang: [dict(r) for r in load_global_mmlu(lang)] for lang in args.langs}
        qs = parallel_sample(rows, args.n, seed=args.seed, only_annotated=args.only_annotated)
        (out / "sample_ids.json").write_text(json.dumps([q.sample_id for q in qs[args.langs[0]]]))
        questions = [q for lang in args.langs for q in qs[lang]]
        for spec in args.models:
            backend = make_backend(spec)
            run(backend, questions, raw_path, instr_lang=args.instr_lang, workers=args.workers)

    analyse(load_results(raw_path), out)


def analyse(results: list[dict], out: Path):
    df = metrics.to_frame(results)
    p = metrics.paired(df)
    summ = metrics.summary(p)
    for m in ("wrong_rate", "abstain_rate", "abstain_auc", "forced_acc"):
        cis = [metrics.bootstrap_ci(g, m, iters=500)
               for _, g in p.groupby(["model", "instr_lang", "lang"])]
        summ[f"{m}_lo"] = [c[0] for c in cis]
        summ[f"{m}_hi"] = [c[1] for c in cis]
    gap = metrics.language_gap(p)
    by_cat = metrics.summary(p, ["model", "lang", "subject_category"])
    by_culture = metrics.summary(p[p.cultural_label.isin(["CS", "CA"])],
                                 ["model", "lang", "cultural_label"])

    summ.to_csv(out / "summary.csv", index=False)
    gap.to_csv(out / "language_gap.csv", index=False)
    by_cat.to_csv(out / "by_subject_category.csv", index=False)
    by_culture.to_csv(out / "by_cultural_label.csv", index=False)
    plots.outcome_bars(summ, out / "fig_outcomes.png")
    plots.abstain_quality(summ, out / "fig_abstain_quality.png")

    import pandas as pd
    with pd.option_context("display.width", 160, "display.max_columns", 20,
                           "display.float_format", "{:.3f}".format):
        print(summ[["model", "lang", "n", "forced_acc", "abstain_rate", "wrong_rate",
                    "answered_acc", "good_abstain", "abstain_auc"]])
        print("\nSinhala vs English (paired):")
        print(gap)
    print(f"\nWrote tables and figures to {out}/")


if __name__ == "__main__":
    main()
