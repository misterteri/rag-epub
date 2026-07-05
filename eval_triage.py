"""Failure triage: split the eval's wrong answers by ROOT CAUSE, so the next lever isn't a guess.

For every question we have both an answer_correctness and a context_recall score (per-question
dumps). Cross-tab them on the failures (low correctness):
  * low correctness + HIGH recall  -> the answer WAS in the retrieved chunks; the generator blew it
                                       => a GENERATION problem (stronger local model / prompt).
  * low correctness + LOW recall   -> we never fetched the answer
                                       => a RETRIEVAL problem (HyDE / better reranker).
The third bucket — "the answer looks fine but scored low" (a judge / stale-ground-truth artifact)
— can't be read from the numbers; it hides inside generation_miss, so the CLI prints those cases
(answer vs ground_truth) for a human to eyeball.

    python eval_triage.py                         # latest per-question dump
    python eval_triage.py <dump.jsonl> [corr_fail] [recall_ok]
"""

import math
import sys

DEFAULT_CORR_FAIL = 0.5    # answer_correctness below this = a "failure"
DEFAULT_RECALL_OK = 0.5    # context_recall at/above this = the answer was retrieved


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not math.isnan(v)


def classify(correctness: float, recall: float,
             corr_fail: float = DEFAULT_CORR_FAIL, recall_ok: float = DEFAULT_RECALL_OK) -> str:
    if correctness >= corr_fail:
        return "ok"
    return "generation_miss" if recall >= recall_ok else "retrieval_miss"


def triage(records: list, corr_fail: float = DEFAULT_CORR_FAIL,
           recall_ok: float = DEFAULT_RECALL_OK) -> dict:
    buckets = {"ok": [], "generation_miss": [], "retrieval_miss": []}
    for r in records:
        c, rec = r.get("answer_correctness"), r.get("context_recall")
        if not (_num(c) and _num(rec)):
            continue
        buckets[classify(c, rec, corr_fail, recall_ok)].append(r)
    return buckets


def _latest_dump() -> str:
    import glob
    files = sorted(glob.glob("eval/logs/eval_perquestion_*.jsonl"))
    if not files:
        print("no per-question dump found — run `python evaluate.py` first."); sys.exit(1)
    return files[-1]


def main(argv: list) -> None:
    from eval_inspect import load_jsonl

    args = [a for a in argv if not a.startswith("--")]
    path = args[0] if args else _latest_dump()
    corr_fail = float(args[1]) if len(args) > 1 else DEFAULT_CORR_FAIL
    recall_ok = float(args[2]) if len(args) > 2 else DEFAULT_RECALL_OK

    records = load_jsonl(path)
    b = triage(records, corr_fail, recall_ok)
    scored = len(b["ok"]) + len(b["generation_miss"]) + len(b["retrieval_miss"])
    fails = len(b["generation_miss"]) + len(b["retrieval_miss"])
    print(f"triage of {path}")
    print(f"  scored {scored} questions   |   failures (correctness < {corr_fail}): {fails}\n")
    print(f"  OK (correctness >= {corr_fail})          : {len(b['ok']):>3}")
    print(f"  GENERATION miss (retrieved, wrong answer): {len(b['generation_miss']):>3}"
          f"   <- answer was in context; generation/eval lever")
    print(f"  RETRIEVAL  miss (answer not retrieved)   : {len(b['retrieval_miss']):>3}"
          f"   <- HyDE / reranker lever")
    if fails:
        g = len(b["generation_miss"])
        print(f"\n  => of {fails} failures, {100*g//fails}% generation-side, {100-100*g//fails}% retrieval-side")

    # failures by question type (where is each bucket concentrated?)
    for name in ("generation_miss", "retrieval_miss"):
        by_type = {}
        for r in b[name]:
            by_type[r.get("type", "?")] = by_type.get(r.get("type", "?"), 0) + 1
        if by_type:
            spread = ", ".join(f"{k}:{v}" for k, v in sorted(by_type.items(), key=lambda kv: -kv[1]))
            print(f"  {name} by type: {spread}")

    # print the generation_miss cases — these hide the eval-artifact bucket (looks fine, scored low)
    print("\n--- GENERATION-miss cases (eyeball for eval artifacts: is the answer actually fine?) ---")
    for r in sorted(b["generation_miss"], key=lambda r: r["answer_correctness"]):
        print(f"\n[{r.get('idx')}] corr={r['answer_correctness']:.2f} recall={r['context_recall']:.2f} "
              f"({r.get('type')}/{r.get('difficulty')})")
        print(f"  Q:  {r.get('question','')[:100]}")
        print(f"  A:  {str(r.get('answer',''))[:220]}")
        print(f"  GT: {str(r.get('ground_truth',''))[:150]}")


if __name__ == "__main__":
    main(sys.argv[1:])
