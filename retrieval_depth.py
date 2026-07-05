"""Diagnostic: from which retrieval rank does the reranker's final top-5 actually come?

Before spending eval runs on a wider retrieval pool (RAG_TOP_K 40 -> 60/100), check whether
the cross-encoder even reaches deep into the current pool. Retrieve a WIDE pool (default 100),
rerank to 5, and report each final chunk's ORIGINAL retrieval rank. If finals cluster in
ranks 1-15, widening is pointless; if they pull from 40-100, top_k>40 has real headroom
(and would change those answers). No generation -> cheap.

    python retrieval_depth.py            # all golden questions, pool=100
    python retrieval_depth.py 20         # first 20 questions
    python retrieval_depth.py 20 60      # first 20, pool=60
"""

import json
import sys

GOLDEN_SET_PATH = "eval/golden_qa.json"
DEFAULT_POOL = 100
FINAL_TOP_N = 5


def final_ranks(candidate_ids: list, final_ids: list) -> list:
    """1-based rank of each final id within the ordered candidate list (final order
    preserved). Ids absent from the candidates are skipped (shouldn't happen —
    the reranker selects from the pool — but stay robust)."""
    pos = {cid: i + 1 for i, cid in enumerate(candidate_ids)}
    return [pos[fid] for fid in final_ids if fid in pos]


def depth_summary(rank_lists: list) -> dict:
    """Aggregate per-question final-rank lists into headroom stats."""
    flat = [r for ranks in rank_lists for r in ranks]
    return {
        "questions": len(rank_lists),
        "max_rank": max(flat) if flat else 0,
        "q_with_final_beyond_20": sum(1 for ranks in rank_lists if any(r > 20 for r in ranks)),
        "q_with_final_beyond_40": sum(1 for ranks in rank_lists if any(r > 40 for r in ranks)),
        "finals_beyond_20": sum(1 for r in flat if r > 20),
        "finals_beyond_40": sum(1 for r in flat if r > 40),
        "total_finals": len(flat),
    }


def main(argv: list) -> None:
    from llama_index.core import QueryBundle

    from rag_pipeline import (
        RERANK_TOP_N,
        build_embed_model,
        build_reranker,
        build_vector_store,
        connect_weaviate,
        VectorDBRetriever,
    )

    n = int(argv[0]) if len(argv) > 0 else None
    pool = int(argv[1]) if len(argv) > 1 else DEFAULT_POOL

    with open(GOLDEN_SET_PATH) as f:
        items = json.load(f)
    if n:
        items = items[:n]

    client = connect_weaviate()
    try:
        retriever = VectorDBRetriever(
            build_vector_store(client), build_embed_model(),
            query_mode="hybrid", similarity_top_k=pool, alpha=0.75,
        )
        reranker = build_reranker(top_n=RERANK_TOP_N)
        print(f"pool={pool}, rerank top_n={RERANK_TOP_N}, {len(items)} questions\n")

        rank_lists = []
        for i, item in enumerate(items):
            q = item["question"]
            cands = retriever.retrieve(q)
            cand_ids = [nw.node.node_id for nw in cands]
            reranked = reranker.postprocess_nodes(cands, query_bundle=QueryBundle(q))[:FINAL_TOP_N]
            ranks = final_ranks(cand_ids, [nw.node.node_id for nw in reranked])
            rank_lists.append(ranks)
            flag = "  <-- reaches past 40" if any(r > 40 for r in ranks) else ""
            print(f"[{i:>3}] final-5 from ranks {sorted(ranks)}{flag}  {q[:60]}")

        s = depth_summary(rank_lists)
        print(f"\n--- summary (pool={pool}) ---")
        print(f"max retrieval rank ever used by a final chunk: {s['max_rank']}")
        print(f"questions with >=1 final chunk beyond rank 20: {s['q_with_final_beyond_20']}/{s['questions']}")
        print(f"questions with >=1 final chunk beyond rank 40: {s['q_with_final_beyond_40']}/{s['questions']}"
              f"   <-- headroom for top_k>40")
        print(f"final chunks beyond rank 40: {s['finals_beyond_40']}/{s['total_finals']}")
    finally:
        client.close()


if __name__ == "__main__":
    main(sys.argv[1:])
