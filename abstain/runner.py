"""Run every (question, condition) through a backend, caching to JSONL.

Results are appended line by line, so a crashed or rate-limited run can be
resumed by running the same command again: finished items are skipped.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .backends import Backend
from .data import Question
from .prompting import build_messages, parse_answer

CONDITIONS = ("forced", "abstain")


def _key(d: dict) -> tuple:
    return (d["model"], d["sample_id"], d["lang"], d["condition"], d["instr_lang"])


def load_results(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def run(
    backend: Backend,
    questions: list[Question],
    out_path: str | Path,
    instr_lang: str = "en",
    conditions: tuple[str, ...] = CONDITIONS,
    workers: int = 4,
    progress: bool = True,
) -> list[dict]:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {_key(r) for r in load_results(out_path)}

    jobs = []
    for q in questions:
        for cond in conditions:
            rec = {"model": backend.name, "sample_id": q.sample_id, "lang": q.lang,
                   "condition": cond, "instr_lang": instr_lang}
            if _key(rec) not in done:
                jobs.append((q, cond, rec))

    def work(job):
        q, cond, rec = job
        msgs = build_messages(q, cond, instr_lang)
        try:
            raw = backend.chat(msgs, meta={"sample_id": q.sample_id, "lang": q.lang})
            err = None
        except Exception as e:  # keep going; record the failure
            raw, err = None, str(e)[:300]
        pred = parse_answer(raw, cond)
        rec.update({
            "subject": q.subject, "subject_category": q.subject_category,
            "cultural_label": q.cultural_label, "gold": q.answer,
            "raw": raw, "pred": pred, "error": err,
        })
        return rec

    bar = None
    if progress:
        try:
            from tqdm.auto import tqdm
            bar = tqdm(total=len(jobs), desc=backend.name)
        except ImportError:
            pass

    with out_path.open("a", encoding="utf-8") as f, ThreadPoolExecutor(workers) as ex:
        for rec in ex.map(work, jobs):
            if rec["error"] is None:  # errored items are retried on the next run
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
            if bar:
                bar.update(1)
    if bar:
        bar.close()
    return load_results(out_path)
