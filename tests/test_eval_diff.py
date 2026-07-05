import pytest

import eval_diff


def _rec(q, corr, **extra):
    r = {"question": q, "type": "factual", "difficulty": "easy",
         "answer_correctness": corr}
    r.update(extra)
    return r


def test_diff_flags_change_past_threshold():
    a = [_rec("Q1", 0.9), _rec("Q2", 0.5)]
    b = [_rec("Q1", 0.9), _rec("Q2", 0.2)]   # Q2 regressed 0.3, Q1 unchanged
    changes = eval_diff.diff_runs(a, b, "answer_correctness", threshold=0.1)
    assert len(changes) == 1
    assert changes[0]["question"] == "Q2"
    assert changes[0]["a"] == 0.5
    assert changes[0]["b"] == 0.2
    assert changes[0]["delta"] == pytest.approx(-0.3)


def test_diff_ignores_change_below_threshold():
    a = [_rec("Q1", 0.90)]
    b = [_rec("Q1", 0.86)]                    # delta -0.04, under 0.1
    assert eval_diff.diff_runs(a, b, "answer_correctness", threshold=0.1) == []


def test_diff_sorts_regressions_first():
    a = [_rec("Qup", 0.4), _rec("Qdown", 0.9)]
    b = [_rec("Qup", 0.8), _rec("Qdown", 0.4)]   # Qup +0.4, Qdown -0.5
    changes = eval_diff.diff_runs(a, b, "answer_correctness", threshold=0.1)
    assert [c["question"] for c in changes] == ["Qdown", "Qup"]  # most negative first


def test_diff_matches_by_question_text_not_position():
    a = [_rec("Q1", 0.9), _rec("Q2", 0.5)]
    b = [_rec("Q2", 0.9), _rec("Q1", 0.9)]    # reordered; Q2 improved 0.4, Q1 flat
    changes = eval_diff.diff_runs(a, b, "answer_correctness", threshold=0.1)
    assert len(changes) == 1 and changes[0]["question"] == "Q2"


def test_diff_skips_questions_missing_from_one_run():
    a = [_rec("Q1", 0.9), _rec("Qonly", 0.2)]
    b = [_rec("Q1", 0.2)]                      # Qonly absent from b
    changes = eval_diff.diff_runs(a, b, "answer_correctness", threshold=0.1)
    assert [c["question"] for c in changes] == ["Q1"]   # only matched questions


def test_diff_carries_tags_for_context():
    a = [_rec("Q1", 0.9, type="multi-hop", difficulty="hard")]
    b = [_rec("Q1", 0.5, type="multi-hop", difficulty="hard")]
    c = eval_diff.diff_runs(a, b, "answer_correctness", threshold=0.1)[0]
    assert c["type"] == "multi-hop" and c["difficulty"] == "hard"
