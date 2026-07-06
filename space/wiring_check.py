"""D8 wiring proof: retrieved chunks must carry TEXT through rerank on the loaded
index (SimpleVectorStore alone returns ids only; the docstore hydrates text —
this check catches it before any deploy). Exit 0 = pass."""
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llama_index.core import QueryBundle, StorageContext, load_index_from_storage

from rag_pipeline import build_embed_model, build_reranker

PERSIST_DIR = str(Path(__file__).resolve().parent / "index")
SMALL_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"   # Space latency choice (D7)


def main() -> int:
    embed = build_embed_model()
    ctx = StorageContext.from_defaults(persist_dir=PERSIST_DIR)
    index = load_index_from_storage(ctx, embed_model=embed)
    retriever = index.as_retriever(similarity_top_k=20)     # dense-only (D8)
    reranker = build_reranker(top_n=5, model=SMALL_RERANKER)

    q = QueryBundle("Why does the narrator hide her journal in The Yellow Wallpaper?")
    t0 = time.time()
    candidates = retriever.retrieve(q)
    top = reranker.postprocess_nodes(candidates, q)
    dt = time.time() - t0

    assert len(candidates) == 20, f"expected 20 candidates, got {len(candidates)}"
    assert len(top) == 5, f"expected 5 reranked, got {len(top)}"
    for n in top:
        text = n.node.get_content()
        assert text and len(text) > 100, "reranked node has no text — D8 hydration failed"
    print(f"WIRING OK: 20 retrieved -> 5 reranked, all with text; {dt:.1f}s retrieve+rerank")
    return 0


if __name__ == "__main__":
    sys.exit(main())
