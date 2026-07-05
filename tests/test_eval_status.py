import json

import eval_status


def test_format_status_generate_phase():
    s = {"phase": "generate", "generate": {"done": 12, "total": 100}}
    assert eval_status.format_status(s) == "[ 12%] generating answers 12/100"


def test_format_status_judge_phase():
    s = {"phase": "judge", "judge": {"model": "gemini/gemini-2.5-flash", "total_tasks": 500}}
    out = eval_status.format_status(s)
    assert "judging" in out
    assert "gemini/gemini-2.5-flash" in out
    assert "500" in out


def test_format_status_done_reports_metrics():
    s = {"phase": "done", "results": {"faithfulness": 0.6411, "context_precision": 0.6995}}
    out = eval_status.format_status(s)
    assert out.startswith("done")
    assert "faithfulness=0.641" in out
    assert "context_precision=0.700" in out  # 0.6995 rounds to 0.700 at .3f (glance precision)


def test_format_status_starting_phase():
    assert eval_status.format_status({"phase": "starting"}).startswith("starting")


def test_init_flushes_starting_and_clears_previous_run(tmp_path):
    # A prior run left a "done"+results status on disk. Constructing a new StatusWriter
    # must immediately overwrite it with a fresh "starting" state, so the status line can't
    # report the previous run's numbers during the new run's model-load/index-build window.
    status_path = tmp_path / "status.json"
    status_path.write_text(json.dumps(
        {"phase": "done", "results": {"answer_correctness": 0.616}, "label": "old-run"}
    ))

    eval_status.StatusWriter(str(status_path), clock=lambda: 2000.0, label="new-run")

    data = json.loads(status_path.read_text())
    assert data["phase"] == "starting"
    assert data["label"] == "new-run"
    assert "results" not in data  # stale numbers gone


def test_generation_step_writes_status_file(tmp_path):
    status_path = tmp_path / "status.json"
    w = eval_status.StatusWriter(str(status_path), clock=lambda: 1000.0, label="run-x")
    w.start_generation(100)
    w.generation_step(12, "Who is Ahab?")

    data = json.loads(status_path.read_text())
    assert data["phase"] == "generate"
    assert data["generate"] == {"done": 12, "total": 100}
    assert data["label"] == "run-x"


def test_start_judge_updates_phase(tmp_path):
    status_path = tmp_path / "status.json"
    w = eval_status.StatusWriter(str(status_path), clock=lambda: 1000.0)
    w.start_generation(100)
    w.start_judge("judgeX", 500)

    data = json.loads(status_path.read_text())
    assert data["phase"] == "judge"
    assert data["judge"] == {"model": "judgeX", "total_tasks": 500}


def test_events_jsonl_appends_one_line_per_event(tmp_path):
    status_path = tmp_path / "status.json"
    events_path = tmp_path / "events.jsonl"
    w = eval_status.StatusWriter(
        str(status_path), events_path=str(events_path), clock=lambda: 1000.0
    )
    w.start_generation(2)
    w.generation_step(1, "q1")
    w.generation_step(2, "q2")

    lines = [json.loads(x) for x in events_path.read_text().splitlines() if x.strip()]
    assert [e["event"] for e in lines] == ["start_generation", "generation_step", "generation_step"]
    assert lines[0]["ts"] == 1000.0
