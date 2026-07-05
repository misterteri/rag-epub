import json
import urllib.request

import gradio as gr
from llama_index.core import Settings

from rag_pipeline import (
    DEFAULT_THINKING,
    LLM_MODEL,
    RERANK_TOP_N,
    RETRIEVE_TOP_K,
    build_embed_model,
    build_llm,
    build_query_engine,
    build_reranker,
    build_vector_store,
    connect_weaviate,
)

# API (litellm) generators — PINNED ids only. Alias ids with a "latest" suffix
# silently resolve to newer, pricier models (the flash alias once resolved to
# 3.5-Flash at ~5x cost; see eval/RESULTS.md judge-pinning note). Needs
# GEMINI_API_KEY in .env.
LITELLM_MODELS = ["gemini/gemini-2.5-flash", "gemini/gemini-2.5-pro"]

# Slider ceiling for the retrieval pool. The evaluated default is RETRIEVE_TOP_K (40);
# leave headroom to experiment upward (top_k=60/100 regressed in eval — see RESULTS.md).
TOP_K_MAX = max(60, RETRIEVE_TOP_K)


def resolve_candidates(similarity_top_k) -> int:
    """UI slider value -> retrieval pool size. No silent floor: what you set is
    what retrieves (the old max(x, 20) floor made slider values 1-19 meaningless)."""
    return int(similarity_top_k)


def list_generator_models() -> list:
    """Dropdown choices: pulled Ollama models (excludes embedding models) + the
    API/litellm generators. The configured default is listed first."""
    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=3) as r:
            data = json.load(r)
        ollama = [m["name"] for m in data.get("models", []) if "embed" not in m["name"].lower()]
    except Exception:
        ollama = []
    ollama = sorted(n for n in set(ollama) if n != LLM_MODEL)
    return [LLM_MODEL] + ollama + LITELLM_MODELS


def init_state() -> dict:
    """Connect + load models ONCE, at launch (not at import — keeps the module
    importable in CI with no Weaviate server and no model downloads)."""
    weaviate_client = connect_weaviate()
    state = {
        "weaviate_client": weaviate_client,
        "embed_model": build_embed_model(),
        "vector_store": build_vector_store(weaviate_client),
        "reranker": build_reranker(top_n=RERANK_TOP_N),
    }
    # Default LLM so anything reading Settings.llm has a sane fallback; the actual
    # per-query LLM is built from the UI inputs in job_rag.
    Settings.llm = build_llm()
    return state


def job_rag(state, question, similarity_top_k, alpha, model, thinking):
    llm = build_llm(model=model, thinking=thinking)
    Settings.llm = llm
    # Two-stage funnel: retrieve a wide candidate set, then the cross-encoder
    # reranker keeps the best RERANK_TOP_N for the generator.
    query_engine = build_query_engine(
        state["vector_store"],
        state["embed_model"],
        llm,
        similarity_top_k=resolve_candidates(similarity_top_k),
        alpha=alpha,
        reranker=state["reranker"],
    )
    response = query_engine.query(question)
    return gr.Markdown(f"{response}")


def build_interface(state):
    def _job(question, similarity_top_k, alpha, model, thinking):
        return job_rag(state, question, similarity_top_k, alpha, model, thinking)

    with gr.Blocks() as interface:
        gr.Interface(
            fn=_job,
            inputs=[
                gr.Textbox(placeholder="Query here...", label="Question"),
                gr.Slider(
                    value=RETRIEVE_TOP_K,   # evaluated default (40)
                    minimum=1,
                    maximum=TOP_K_MAX,
                    step=1,
                    label="Similarity Top K",
                    info=f"Retrieval pool before reranking. Evaluated default: {RETRIEVE_TOP_K}.",
                ),
                gr.Slider(
                    value=0.75, minimum=0.00, maximum=1.00, step=0.05, label="Alpha",
                    info="Hybrid weight: 0 = keyword (BM25), 1 = vector.",
                ),
                gr.Dropdown(
                    choices=list_generator_models(),
                    value=LLM_MODEL,
                    label="LLM model (generator)",
                    info=f"Models pulled in Ollama + pinned API models. Default: {LLM_MODEL}.",
                    allow_custom_value=True,
                ),
                gr.Checkbox(
                    value=DEFAULT_THINKING,
                    label="Enable thinking / reasoning",
                    info="Off = fast & grounded. On = slower (~50x), for hard multi-hop questions.",
                ),
            ],
            outputs="markdown",
            title="Epub RAG Generator",
            description="Ask questions about the ingested books.",
        )
    return interface


def main():
    from rag_tracing import setup_tracing

    setup_tracing()  # no-op unless RAG_TRACE=phoenix
    build_interface(init_state()).launch()


if __name__ == "__main__":
    main()
