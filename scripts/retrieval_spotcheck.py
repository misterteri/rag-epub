"""Retrieval-only golden-set check (no generator — usable on machines without Ollama).
Mode 1 (default): every golden question must return a non-empty candidate set.
Mode 2 (--rerank q_idx ...): full retrieve->rerank for a few questions; the top
reranked chunk's file_name (minus .epub) must equal the question's `book` slug.
Reranking with bge-reranker-v2-m3 on CPU is slow (~tens of seconds/query) — that is
why mode 2 takes explicit indices instead of running all 100."""
import argparse
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")

# Allow running as `python scripts/retrieval_spotcheck.py` from the repo root:
# direct script invocation puts this file's own directory on sys.path[0], not
# the repo root, so `import rag_pipeline` would otherwise fail.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llama_index.core import QueryBundle

from rag_pipeline import (
    RETRIEVE_ALPHA,
    RETRIEVE_TOP_K,
    VectorDBRetriever,
    build_embed_model,
    build_reranker,
    build_vector_store,
    connect_weaviate,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rerank", type=int, nargs="*", default=None,
                    help="golden indices to spot-check through the reranker")
    args = ap.parse_args()

    golden = json.load(open("eval/golden_qa.json"))
    client = connect_weaviate()
    try:
        retriever = VectorDBRetriever(
            vector_store=build_vector_store(client),
            embed_model=build_embed_model(),
            query_mode="hybrid",
            similarity_top_k=RETRIEVE_TOP_K,
            alpha=RETRIEVE_ALPHA,
        )

        if args.rerank is None:
            empty = []
            for i, item in enumerate(golden):
                nodes = retriever.retrieve(QueryBundle(item["question"]))
                if not nodes:
                    empty.append(i)
                print(f"{i:3d} {item['book']:<22} candidates={len(nodes)}")
            print(f"\nnon-empty: {len(golden) - len(empty)}/{len(golden)}")
            return 1 if empty else 0

        reranker = build_reranker(top_n=5)
        failures = []
        for i in args.rerank:
            item = golden[i]
            qb = QueryBundle(item["question"])
            top = reranker.postprocess_nodes(retriever.retrieve(qb), qb)[0]
            got = top.node.metadata.get("file_name", "?").removesuffix(".epub")
            ok = got == item["book"]
            print(f"{i:3d} want={item['book']:<22} got={got:<22} {'OK' if ok else 'MISMATCH'}")
            if not ok:
                failures.append(i)
        return 1 if failures else 0
    finally:
        client.close()


if __name__ == "__main__":
    sys.exit(main())
