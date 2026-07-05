import json

from llama_index.core.schema import NodeWithScore, TextNode

import evaluate


def test_perquestion_path_includes_label_slug():
    # A run with a label gets the label slugified into the filename, so successive
    # runs (A/Bs) stop overwriting each other's per-question dumps — they become
    # a diffable archive (eval_diff.py).
    p = evaluate.perquestion_path("gemini/gemini-2.5-flash", "exp: rerank top_n=4 (vs top_n=5), 100q")
    assert p.startswith("eval/logs/eval_perquestion_")
    assert p.endswith(".jsonl")
    assert "gemini_gemini-2.5-flash" in p   # judge still in the name
    assert "top-n-4" in p                        # label slugified in


def test_perquestion_path_without_label_is_judge_only():
    # No label -> keep the original judge-only name (backward compatible).
    assert evaluate.perquestion_path("judgeX", "") == "eval/logs/eval_perquestion_judgeX.jsonl"


class FakeResponse:
    def __init__(self, text, contexts):
        self._text = text
        self.source_nodes = [
            NodeWithScore(node=TextNode(text=c)) for c in contexts
        ]

    def __str__(self):
        return self._text


class FakeQueryEngine:
    def query(self, question):
        return FakeResponse(f"answer to: {question}", ["ctx one", "ctx two"])


def test_load_golden_set(tmp_path):
    p = tmp_path / "g.json"
    p.write_text(json.dumps([{"question": "q1", "ground_truth": "a1"}]))
    items = evaluate.load_golden_set(str(p))
    assert items == [{"question": "q1", "ground_truth": "a1"}]


def test_generate_samples_collects_answer_and_contexts():
    items = [{"question": "q1", "ground_truth": "a1"}]
    samples = evaluate.generate_samples(FakeQueryEngine(), items)
    assert len(samples) == 1
    s = samples[0]
    assert s["question"] == "q1"
    assert s["ground_truth"] == "a1"
    assert s["answer"] == "answer to: q1"
    assert s["contexts"] == ["ctx one", "ctx two"]


def test_generate_samples_carries_type_and_difficulty_tags():
    items = [{"question": "q1", "ground_truth": "a1", "type": "multi-hop", "difficulty": "hard"}]
    s = evaluate.generate_samples(FakeQueryEngine(), items)[0]
    assert s["type"] == "multi-hop"
    assert s["difficulty"] == "hard"


def test_generate_samples_tags_default_to_untagged_when_absent():
    s = evaluate.generate_samples(FakeQueryEngine(), [{"question": "q", "ground_truth": "a"}])[0]
    assert s["type"] == "untagged"
    assert s["difficulty"] == "untagged"


def test_aggregate_by_groups_and_means():
    rows = [
        {"type": "factual", "faithfulness": 0.8, "context_recall": 1.0},
        {"type": "factual", "faithfulness": 0.6, "context_recall": 0.0},
        {"type": "multi-hop", "faithfulness": 0.4, "context_recall": 0.5},
    ]
    out = evaluate.aggregate_by(rows, "type", ["faithfulness", "context_recall"])
    assert out["factual"]["n"] == 2
    assert out["factual"]["faithfulness"] == 0.7
    assert out["factual"]["context_recall"] == 0.5
    assert out["multi-hop"]["n"] == 1
    assert out["multi-hop"]["faithfulness"] == 0.4


def test_aggregate_by_ignores_nan_in_mean():
    rows = [
        {"type": "x", "faithfulness": float("nan")},
        {"type": "x", "faithfulness": 0.6},
    ]
    out = evaluate.aggregate_by(rows, "type", ["faithfulness"])
    assert out["x"]["n"] == 2
    assert out["x"]["faithfulness"] == 0.6  # nan skipped, not averaged in


def test_aggregate_by_puts_missing_key_under_untagged():
    out = evaluate.aggregate_by([{"faithfulness": 0.5}], "type", ["faithfulness"])
    assert "untagged" in out
    assert out["untagged"]["faithfulness"] == 0.5


def test_append_results_log_writes_header_then_appends(tmp_path, monkeypatch):
    p = tmp_path / "RESULTS.md"
    monkeypatch.setattr(evaluate, "RESULTS_LOG_PATH", str(p))

    evaluate.append_results_log(
        "judgeX",
        {"faithfulness": 0.5, "answer_relevancy": 0.6,
         "context_precision": 0.7, "context_recall": 1.0,
         "answer_correctness": 0.42},
        label="mychange",
    )
    text = p.read_text()
    assert "# Eval Results Timeline" in text
    assert "answer_correctness" in text  # tracked diagnostic column (not gated)
    assert "| judgeX |" in text and "mychange" in text and "0.5000" in text
    assert "0.4200" in text  # answer_correctness value is written

    # second run appends a row without duplicating the header; missing metric -> nan
    evaluate.append_results_log("judgeY", {}, label="other")
    text2 = p.read_text()
    assert text2.count("# Eval Results Timeline") == 1
    assert "| judgeY |" in text2 and "nan" in text2
