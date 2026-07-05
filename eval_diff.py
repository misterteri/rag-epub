"""Diff two eval runs at the question level — see which questions flipped.

Aggregate metrics (eval/RESULTS.md) tell you a run moved; they don't tell you
*which* questions moved or why. `evaluate.py` dumps one JSON record per question
per run (eval/logs/eval_perquestion_<judge>_<label>.jsonl). This joins two such
dumps by question text and reports the questions whose `metric` changed past a
threshold, biggest regressions first — turning "answer_correctness −0.026" into
"these 3 questions regressed, here's the answer + context for each."

    python eval_diff.py runA.jsonl runB.jsonl                    # answer_correctness, thr 0.1
    python eval_diff.py runA.jsonl runB.jsonl faithfulness 0.15
    python eval_diff.py runA.jsonl runB.jsonl answer_correctness 0.1 --context
"""

import math
import sys

from eval_inspect import load_jsonl

DEFAULT_METRIC = "answer_correctness"
DEFAULT_THRESHOLD = 0.1


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not math.isnan(v)


def diff_runs(run_a: list, run_b: list, metric: str, threshold: float) -> list:
    """Questions present in BOTH runs whose `metric` moved by >= threshold, as
    [{question, type, difficulty, a, b, delta}] sorted by delta ascending
    (most-negative / biggest regression first). Matched by question text, not
    position, so run order doesn't matter."""
    a_by_q = {r["question"]: r for r in run_a}
    changes = []
    for rb in run_b:
        ra = a_by_q.get(rb["question"])
        if ra is None:
            continue
        av, bv = ra.get(metric), rb.get(metric)
        if not (_num(av) and _num(bv)):
            continue
        delta = bv - av
        if abs(delta) >= threshold:
            changes.append({"question": rb["question"], "type": rb.get("type"),
                            "difficulty": rb.get("difficulty"),
                            "a": av, "b": bv, "delta": delta})
    changes.sort(key=lambda c: c["delta"])
    return changes


def main(argv: list) -> None:
    args = [a for a in argv if not a.startswith("--")]
    show_ctx = "--context" in argv
    if len(args) < 2:
        print("usage: python eval_diff.py <runA.jsonl> <runB.jsonl> [metric] [threshold] [--context]")
        sys.exit(1)
    path_a, path_b = args[0], args[1]
    metric = args[2] if len(args) > 2 else DEFAULT_METRIC
    threshold = float(args[3]) if len(args) > 3 else DEFAULT_THRESHOLD

    run_a, run_b = load_jsonl(path_a), load_jsonl(path_b)
    b_by_q = {r["question"]: r for r in run_b}
    changes = diff_runs(run_a, run_b, metric, threshold)
    regr = sum(1 for c in changes if c["delta"] < 0)
    print(f"{metric}: {len(changes)} questions moved >= {threshold} "
          f"({regr} regressed, {len(changes) - regr} improved)")
    print(f"  A = {path_a}\n  B = {path_b}\n")
    for c in changes:
        arrow = "DOWN" if c["delta"] < 0 else "up"
        print(f"[{arrow}] {c['delta']:+.3f}  {c['a']:.3f} -> {c['b']:.3f}  "
              f"({c.get('type', '?')}/{c.get('difficulty', '?')})")
        print(f"  Q: {c['question'][:110]}")
        if show_ctx:
            rb = b_by_q.get(c["question"], {})
            print(f"  A(B): {str(rb.get('answer', ''))[:180]}")
            print(f"  GT:   {str(rb.get('ground_truth', ''))[:110]}")
        print()


if __name__ == "__main__":
    main(sys.argv[1:])
