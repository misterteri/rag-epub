"""Snapshot-readable status for an eval run.

The launching terminal (Claude Code) can't `tail -f`, and a raw tqdm bar's
carriage-return redraws garble in a snapshot. So the eval writes an overwritten
JSON status file (always the current state) plus an append-only JSONL event log.
A single `python eval_status.py` prints one clean line of where the run is.

    python eval_status.py                 # reads eval/logs/eval_status.json
    python eval_status.py path/to.json    # or an explicit path
"""

import json
import os
import sys
import time

DEFAULT_STATUS_PATH = "eval/logs/eval_status.json"


def format_status(status: dict) -> str:
    """Render a status dict as one human-readable line."""
    phase = status.get("phase")
    if phase == "starting":
        return "starting — loading models / building index…"
    if phase == "generate":
        g = status.get("generate", {})
        done, total = g.get("done", 0), g.get("total", 0)
        pct = (100 * done // total) if total else 0
        return f"[{pct:>3}%] generating answers {done}/{total}"
    if phase == "judge":
        j = status.get("judge", {})
        return f"judging with {j.get('model', '?')} ({j.get('total_tasks', '?')} tasks)"
    if phase == "done":
        results = status.get("results", {})
        metrics = ", ".join(f"{k}={v:.3f}" for k, v in results.items())
        return f"done — {metrics}" if metrics else "done"
    return f"(unknown phase: {phase})"


class StatusWriter:
    """Writes an overwritten status JSON and (optionally) an append-only JSONL log."""

    def __init__(self, status_path, events_path=None, label="", clock=time.time):
        self.status_path = status_path
        self.events_path = events_path
        self.clock = clock
        self._status = {"label": label, "phase": "starting", "started_at": clock()}
        parent = os.path.dirname(status_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        # Flush "starting" immediately so a fresh run overwrites the PREVIOUS run's stale
        # "done"+results on disk. Model load + index build happen before start_generation(),
        # and without this the status line reports the last run's numbers as if current.
        self._flush()

    def _flush(self):
        self._status["updated_at"] = self.clock()
        with open(self.status_path, "w") as f:
            json.dump(self._status, f, indent=2)

    def _event(self, name, **fields):
        if not self.events_path:
            return
        with open(self.events_path, "a") as f:
            f.write(json.dumps({"event": name, "ts": self.clock(), **fields}) + "\n")

    def start_generation(self, total):
        self._status["phase"] = "generate"
        self._status["generate"] = {"done": 0, "total": total}
        self._flush()
        self._event("start_generation", total=total)

    def generation_step(self, i, question):
        self._status["phase"] = "generate"
        self._status.setdefault("generate", {})["done"] = i
        self._flush()
        self._event("generation_step", i=i, question=question[:80])

    def start_judge(self, model, total_tasks):
        self._status["phase"] = "judge"
        self._status["judge"] = {"model": model, "total_tasks": total_tasks}
        self._flush()
        self._event("start_judge", model=model, total_tasks=total_tasks)

    def judge_done(self, model, results):
        self._status["results"] = results
        self._flush()
        self._event("judge_done", model=model, results=results)

    def finish(self):
        self._status["phase"] = "done"
        self._flush()
        self._event("finish")


def read_status(path=DEFAULT_STATUS_PATH) -> str:
    if not os.path.exists(path):
        return f"(no status file at {path} — run not started?)"
    with open(path) as f:
        return format_status(json.load(f))


if __name__ == "__main__":
    print(read_status(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_STATUS_PATH))
