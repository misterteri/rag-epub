"""Validate the LLM judge against your own human ratings.

An automated judge (Gemini here) is only trustworthy if it *agrees with humans*.
This measures that: it samples a few answers, has the judge score them, and lets
you score the same ones by hand — then reports how often you agree.

    python judge_validation.py generate [N]   # -> eval/logs/judge_sheet.md (rate it by hand)
    # ...edit judge_sheet.md: fill each faithful_rating / correct_rating with 1 or 0...
    python judge_validation.py score          # -> agreement (pct + Cohen's kappa)

Ratings: 1 = yes (faithful / correct), 0 = no. Fill only what you're sure about;
blanks are skipped. The judge's own scores are hidden in judge_key.json so you
aren't anchored while rating.
"""

import json
import os
import re
import sys

SHEET_PATH = "eval/logs/judge_sheet.md"
KEY_PATH = "eval/logs/judge_key.json"
DEFAULT_N = 15


def agreement(human: list, judge: list, threshold: float = 0.5) -> dict:
    """Agreement between human 0/1 labels and continuous judge scores (binarized
    at `threshold`). Returns {n, pct_agreement, kappa} (Cohen's kappa, chance-corrected)."""
    jb = [1 if s >= threshold else 0 for s in judge]
    n = len(human)
    po = sum(1 for h, j in zip(human, jb) if h == j) / n
    ph1, pj1 = sum(human) / n, sum(jb) / n
    pe = ph1 * pj1 + (1 - ph1) * (1 - pj1)  # expected agreement by chance
    if po == 1.0:
        kappa = 1.0
    elif 1 - pe == 0:
        kappa = 0.0
    else:
        kappa = (po - pe) / (1 - pe)
    return {"n": n, "pct_agreement": po, "kappa": kappa}


def parse_ratings(text: str) -> list:
    """Parse a filled sheet into [{idx, faithful, correct}] (None where left blank)."""
    rows = []
    blocks = re.split(r"^### \[idx=", text, flags=re.M)[1:]
    for b in blocks:
        idx = int(re.match(r"(\d+)", b).group(1))

        def rating(name):
            m = re.search(rf"{name}:[ \t]*([01])\b", b)
            return int(m.group(1)) if m else None

        rows.append({"idx": idx, "faithful": rating("faithful_rating"),
                     "correct": rating("correct_rating")})
    return rows


def make_sheet(records: list) -> str:
    """records: [{idx, type, question, answer, ground_truth, context}]. Human sheet;
    judge scores are NOT included here (they live in the key file)."""
    out = ["# Judge validation — rate each answer by hand (1 = yes, 0 = no)\n",
           "For each: is the answer **faithful** (grounded in the context shown) and "
           "**correct** (matches the ground truth)? Fill the number after each `:`.\n"]
    for r in records:
        out.append(f"### [idx={r['idx']}] type={r['type']}")
        out.append(f"Q: {r['question']}")
        out.append(f"A: {r['answer']}")
        out.append(f"GT: {r['ground_truth']}")
        out.append("CONTEXT (full retrieved chunks the judge saw — rate faithful against THIS):")
        out.append("```")
        out.append(r["context"])
        out.append("```")
        out.append("faithful_rating: ")
        out.append("correct_rating: \n")
    return "\n".join(out)


def _generate(n: int):
    """Sample n questions, generate answers, judge them, write the sheet + hidden key."""
    import random

    from evaluate import (
        GOLDEN_SET_PATH, JUDGE_EMBED_MODEL, JUDGE_MODEL, build_judge_llm,
        generate_samples, load_golden_set, score,
    )
    from langchain_ollama import OllamaEmbeddings
    from rag_pipeline import (
        RETRIEVE_ALPHA, RETRIEVE_TOP_K, MULTI_QUERY, build_embed_model, build_llm,
        build_query_engine, build_reranker, build_vector_store, connect_weaviate,
    )

    items = load_golden_set(GOLDEN_SET_PATH)
    sample = random.Random(42).sample(items, min(n, len(items)))
    judge = JUDGE_MODEL.split(",")[0].strip()

    client = connect_weaviate()
    try:
        qe = build_query_engine(
            build_vector_store(client), build_embed_model(), build_llm(),
            similarity_top_k=RETRIEVE_TOP_K, alpha=RETRIEVE_ALPHA,
            reranker=build_reranker(top_n=5), num_queries=MULTI_QUERY,
        )
        samples = generate_samples(qe, sample)
    finally:
        client.close()

    _, per_row, _ = score(samples, build_judge_llm(judge), OllamaEmbeddings(model=JUDGE_EMBED_MODEL))

    os.makedirs(os.path.dirname(SHEET_PATH), exist_ok=True)
    records, key = [], []
    for i, (item, s, scores) in enumerate(zip(sample, samples, per_row)):
        # Full retrieved context (all reranked chunks) — faithfulness can only be
        # rated honestly against everything the judge actually saw.
        ctx = "\n    --- chunk break ---\n".join(s["contexts"])
        records.append({"idx": i, "type": item.get("type", "untagged"),
                        "question": s["question"], "answer": s["answer"],
                        "ground_truth": s["ground_truth"], "context": ctx})
        key.append({"idx": i, "faithfulness": scores.get("faithfulness"),
                    "answer_correctness": scores.get("answer_correctness")})
    open(SHEET_PATH, "w").write(make_sheet(records))
    json.dump(key, open(KEY_PATH, "w"), indent=2)
    print(f"wrote {SHEET_PATH} ({len(records)} samples) + {KEY_PATH} (judge scores, hidden).")
    print("Now rate each answer in the sheet (1/0), then: python judge_validation.py score")


def _score():
    """Compare the human-filled sheet to the judge key and print agreement."""
    ratings = parse_ratings(open(SHEET_PATH).read())
    key = {k["idx"]: k for k in json.load(open(KEY_PATH))}
    pairs = {"faithful": ("faithfulness", []), "correct": ("answer_correctness", [])}
    for human_key, (judge_key, acc) in pairs.items():
        for row in ratings:
            hv, jv_ = row[human_key], key.get(row["idx"], {}).get(judge_key)
            if hv is not None and jv_ is not None:
                acc.append((hv, jv_))
    print("Judge vs human agreement:")
    for human_key, (judge_key, acc) in pairs.items():
        if not acc:
            print(f"  {judge_key:20} — no ratings filled"); continue
        h, j = [a for a, _ in acc], [b for _, b in acc]
        a = agreement(h, j)
        verdict = ("strong" if a["kappa"] >= 0.6 else "moderate" if a["kappa"] >= 0.4
                   else "weak — judge may not be trustworthy here")
        print(f"  {judge_key:20} n={a['n']:2}  agree={a['pct_agreement']:.0%}  "
              f"kappa={a['kappa']:.2f}  ({verdict})")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "generate"
    if mode == "generate":
        _generate(int(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_N)
    elif mode == "score":
        _score()
    else:
        print(__doc__)
