import math

import eval_triage


def _rec(corr, recall, **extra):
    r = {"answer_correctness": corr, "context_recall": recall,
         "question": "q", "ground_truth": "gt", "answer": "a", "contexts": []}
    r.update(extra)
    return r


def test_classify_ok_when_correctness_above_threshold():
    assert eval_triage.classify(0.8, 0.2, corr_fail=0.5, recall_ok=0.5) == "ok"


def test_classify_generation_miss_when_failed_but_answer_was_retrieved():
    # low correctness + high recall -> the answer WAS in context; generator blew it
    assert eval_triage.classify(0.2, 0.9, corr_fail=0.5, recall_ok=0.5) == "generation_miss"


def test_classify_retrieval_miss_when_failed_and_answer_not_retrieved():
    # low correctness + low recall -> we never fetched the answer
    assert eval_triage.classify(0.2, 0.1, corr_fail=0.5, recall_ok=0.5) == "retrieval_miss"


def test_triage_buckets_records_and_skips_nan():
    recs = [_rec(0.9, 1.0), _rec(0.1, 0.9), _rec(0.1, 0.1), _rec(float("nan"), 0.5)]
    b = eval_triage.triage(recs, corr_fail=0.5, recall_ok=0.5)
    assert len(b["ok"]) == 1
    assert len(b["generation_miss"]) == 1
    assert len(b["retrieval_miss"]) == 1
    assert sum(len(v) for v in b.values()) == 3   # the nan row is dropped
