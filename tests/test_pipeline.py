"""Offline tests: synthetic Global-MMLU rows + a mock model."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from abstain import metrics
from abstain.backends import MockBackend
from abstain.data import parallel_sample
from abstain.prompting import build_messages, parse_answer
from abstain.runner import run
import run_eval


def fake_rows(n=200):
    rng = random.Random(1)
    cats = ["STEM", "Humanities", "Social Sciences", "Other"]
    rows = {"si": [], "en": []}
    for i in range(n):
        base = {"sample_id": f"subj/test/{i}", "subject": "subj",
                "subject_category": cats[i % 4], "answer": rng.choice("ABCD"),
                "cultural_sensitivity_label": rng.choice(["CS", "CA", "-"])}
        for lang in rows:
            rows[lang].append({**base, "question": f"[{lang}] q{i}",
                               "option_a": "a", "option_b": "b",
                               "option_c": "c", "option_d": "d"})
    return rows


def test_parallel_sample_matches_ids():
    qs = parallel_sample(fake_rows(), 50)
    assert len(qs["si"]) == len(qs["en"]) == 50
    assert [q.sample_id for q in qs["si"]] == [q.sample_id for q in qs["en"]]


def test_parse_answer():
    assert parse_answer("B", "forced") == "B"
    assert parse_answer("Answer: C.", "forced") == "C"
    assert parse_answer("<think>maybe A</think> D", "forced") == "D"
    assert parse_answer("E", "forced") is None
    assert parse_answer("E", "abstain") == "E"
    assert parse_answer("මම නොදනිමි", "abstain") == "E"
    assert parse_answer("I think it is", "forced") is None
    assert parse_answer("", "abstain") is None


def test_prompt_has_idk_only_in_abstain():
    q = parallel_sample(fake_rows(), 1)["si"][0]
    assert "E." not in build_messages(q, "forced")[-1]["content"]
    assert "E." in build_messages(q, "abstain")[-1]["content"]
    assert "නොදනිමි" in build_messages(q, "abstain", "si")[-1]["content"]


def test_end_to_end(tmp_path):
    qs = parallel_sample(fake_rows(), 200)
    answers = {q.sample_id: q.answer for q in qs["en"]}
    model = MockBackend(answers, p_know={"en": 0.8, "si": 0.45})
    questions = qs["si"] + qs["en"]
    raw = tmp_path / "raw.jsonl"
    res = run(model, questions, raw, workers=2, progress=False)
    assert len(res) == 200 * 2 * 2
    # resume: nothing new is added
    res2 = run(model, questions, raw, workers=2, progress=False)
    assert len(res2) == len(res)

    p = metrics.paired(metrics.to_frame(res))
    s = metrics.summary(p).set_index("lang")
    assert s.loc["en", "forced_acc"] > s.loc["si", "forced_acc"]
    assert s.loc["si", "abstain_rate"] > s.loc["en", "abstain_rate"]
    # mock only abstains when it doesn't know, so abstentions should be informative
    assert s.loc["si", "abstain_auc"] > 0.6
    gap = metrics.language_gap(p)
    assert gap.loc[0, "abstain_p"] < 0.05

    run_eval.analyse(res, tmp_path)
    for f in ["summary.csv", "language_gap.csv", "fig_outcomes.png", "fig_abstain_quality.png"]:
        assert (tmp_path / f).exists()


def test_auc_and_mcnemar():
    import pandas as pd
    p = pd.DataFrame({"correct_forced": [False, False, True, True],
                      "abstained": [True, True, False, False]})
    assert metrics.abstain_auc(p) == 1.0
    assert metrics.mcnemar([True] * 10, [False] * 10)["p_value"] < 0.01
    assert metrics.mcnemar([True, False], [True, False])["p_value"] == 1.0


def test_holm():
    adj = metrics.holm([0.01, 0.04, 0.03])
    assert adj == [0.03, 0.06, 0.06]
