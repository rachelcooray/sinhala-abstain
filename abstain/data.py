"""Load parallel Sinhala / English questions from Global-MMLU.

Global-MMLU (CohereLabs/Global-MMLU, Apache 2.0) has the same 14k MMLU test
questions translated into 42 languages, including Sinhala ("si"). Because the
`sample_id` is shared across languages, we can ask a model the *same*
question in both languages and compare its behaviour pair by pair.

Each row also carries `cultural_sensitivity_label`:
  "CS" = culturally sensitive (needs regional/cultural knowledge)
  "CA" = culturally agnostic
  "-"  = not annotated
which lets us check whether a model abstains more on culturally loaded items.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, asdict

LETTERS = ["A", "B", "C", "D"]


@dataclass
class Question:
    sample_id: str
    lang: str
    subject: str
    subject_category: str
    cultural_label: str
    question: str
    options: list[str]
    answer: str  # "A".."D"

    def to_dict(self) -> dict:
        return asdict(self)


def row_to_question(row: dict, lang: str) -> Question:
    return Question(
        sample_id=row["sample_id"],
        lang=lang,
        subject=row["subject"],
        subject_category=row["subject_category"],
        cultural_label=row.get("cultural_sensitivity_label") or "-",
        question=row["question"],
        options=[row["option_a"], row["option_b"], row["option_c"], row["option_d"]],
        answer=row["answer"].strip().upper(),
    )


def load_global_mmlu(lang: str, split: str = "test"):
    """Load one language subset from the Hugging Face Hub."""
    from datasets import load_dataset  # imported lazily so tests run offline

    return load_dataset("CohereLabs/Global-MMLU", lang, split=split)


def parallel_sample(
    rows_by_lang: dict[str, list[dict]],
    n: int,
    seed: int = 0,
    stratify_by: str = "subject_category",
    only_annotated: bool = False,
) -> dict[str, list[Question]]:
    """Pick the same n sample_ids in every language, stratified by a column.

    rows_by_lang: {"si": [row, ...], "en": [row, ...]} (dataset rows as dicts)
    Returns {"si": [Question...], "en": [Question...]} in matching order.
    """
    langs = list(rows_by_lang)
    index = {lang: {r["sample_id"]: r for r in rows} for lang, rows in rows_by_lang.items()}
    shared = set.intersection(*(set(ix) for ix in index.values()))
    base = index[langs[0]]
    if only_annotated:
        shared = {s for s in shared if base[s].get("cultural_sensitivity_label") in ("CS", "CA")}

    groups: dict[str, list[str]] = {}
    for sid in sorted(shared):
        groups.setdefault(base[sid].get(stratify_by, "all"), []).append(sid)

    rng = random.Random(seed)
    total = sum(len(v) for v in groups.values())
    n = min(n, total)
    picked: list[str] = []
    # proportional allocation, then top up from the remainder
    for key in sorted(groups):
        ids = groups[key][:]
        rng.shuffle(ids)
        k = round(n * len(ids) / total)
        picked.extend(ids[:k])
    if len(picked) < n:
        rest = [s for s in sorted(shared) if s not in set(picked)]
        rng.shuffle(rest)
        picked.extend(rest[: n - len(picked)])
    picked = sorted(picked[:n])

    return {lang: [row_to_question(index[lang][s], lang) for s in picked] for lang in langs}
