import math

import eval_inspect


def test_worst_n_returns_lowest_by_metric_ascending():
    recs = [{"idx": 0, "faithfulness": 0.9}, {"idx": 1, "faithfulness": 0.2},
            {"idx": 2, "faithfulness": 0.5}]
    out = eval_inspect.worst_n(recs, "faithfulness", 2)
    assert [r["idx"] for r in out] == [1, 2]


def test_worst_n_skips_nan():
    recs = [{"idx": 0, "faithfulness": float("nan")}, {"idx": 1, "faithfulness": 0.3}]
    out = eval_inspect.worst_n(recs, "faithfulness", 5)
    assert [r["idx"] for r in out] == [1]


def test_worst_n_caps_at_available():
    recs = [{"idx": 0, "faithfulness": 0.3}]
    assert len(eval_inspect.worst_n(recs, "faithfulness", 5)) == 1


def test_load_jsonl_reads_records(tmp_path):
    import json
    p = tmp_path / "pq.jsonl"
    p.write_text(json.dumps({"idx": 0, "faithfulness": 0.4}) + "\n"
                 + json.dumps({"idx": 1, "faithfulness": 0.7}) + "\n")
    recs = eval_inspect.load_jsonl(str(p))
    assert [r["idx"] for r in recs] == [0, 1]
