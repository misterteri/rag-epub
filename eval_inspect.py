"""Drill into per-question eval results — find the worst-scoring questions.

`evaluate.py` dumps one JSON record per question to eval/logs/eval_perquestion_<judge>.jsonl
(gitignored) each run. This reads that dump and prints the worst-N questions by a chosen
metric, so you can inspect real failures (question + answer + score) without re-running.

    python eval_inspect.py faithfulness        # 10 worst by faithfulness
    python eval_inspect.py answer_correctness 5
    python eval_inspect.py faithfulness 5 --context   # also show retrieved context
"""

import glob
import json
import math
import sys

DEFAULT_METRIC = "faithfulness"
DEFAULT_N = 10


def load_jsonl(path: str) -> list:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def worst_n(records: list, metric: str, n: int) -> list:
    """The n records with the lowest `metric` (ascending), NaN/missing excluded."""
    scored = [r for r in records
              if isinstance(r.get(metric), (int, float)) and not math.isnan(r[metric])]
    return sorted(scored, key=lambda r: r[metric])[:n]


def _latest_dump() -> str:
    files = sorted(glob.glob("eval/logs/eval_perquestion_*.jsonl"))
    if not files:
        print("no per-question dump found — run `python evaluate.py` first."); sys.exit(1)
    return files[-1]


def main(argv: list) -> None:
    args = [a for a in argv if not a.startswith("--")]
    show_ctx = "--context" in argv
    metric = args[0] if args else DEFAULT_METRIC
    n = int(args[1]) if len(args) > 1 else DEFAULT_N
    path = args[2] if len(args) > 2 else _latest_dump()

    records = load_jsonl(path)
    rows = worst_n(records, metric, n)
    print(f"{len(rows)} worst by {metric}  (from {path}, {len(records)} questions)\n")
    for r in rows:
        print(f"[{r.get('idx')}] {metric}={r.get(metric):.3f}  type={r.get('type', '?')}/{r.get('difficulty', '?')}")
        print(f"  Q:  {r.get('question', '')[:110]}")
        print(f"  A:  {str(r.get('answer', ''))[:150]}")
        print(f"  GT: {r.get('ground_truth', '')[:110]}")
        if show_ctx:
            ctx = " | ".join(c[:120] for c in r.get("contexts", [])[:3])
            print(f"  CTX: {ctx[:400]}")
        print()


if __name__ == "__main__":
    main(sys.argv[1:])
