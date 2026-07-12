"""Hosted demo of github.com/misterteri/rag-epub on a free CPU Space.
Deltas vs the evaluated config (disclosed in README): dense-only retrieval
(no BM25 hybrid), small reranker for CPU latency, Gemini generator (pinned id).
RAG_DEMO_STUB=1 skips the LLM call (wiring tests without an API key).

Guards run INSIDE these callbacks (answer/generate) — the exact API surface a
direct-endpoint call hits, so there is no UI-only check to bypass (spec §7.6).
The retrieval corpus is a fixed set of public-domain EPUBs committed to the repo
(no user uploads, no live ingestion), so the markdown-exfiltration injection chain
does not apply here (spec §7.5)."""
import os
import random
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gradio as gr
from llama_index.core import QueryBundle, StorageContext, load_index_from_storage

import demo_guard
from rag_pipeline import build_embed_model, build_reranker

GEN_MODEL = "gemini/gemini-2.5-flash"   # PINNED — never a moving/aliased tag (5x price trap).
                                        # Keep Flash, not Flash-Lite (spec §7.1: text-reasoning grounding).
RERANK_MODEL = os.environ.get("RAG_RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
TOP_K = 20
GENERATE_CONTEXT_CHARS = 1500   # truncate the sampled passage so a generate call stays
                                # cheaper than an answer (which sends ~5 reranked chunks)
STUB = os.environ.get("RAG_DEMO_STUB", "") == "1"
PERSIST_DIR = str(Path(__file__).resolve().parent / "index")

# Frozen after live verification (spec §5). Do NOT load from eval/golden_qa.json at
# runtime: that file isn't shipped to the Space, and freezing the list stops future
# golden-set edits from silently changing the demo. One book-identifying question per
# book + 2 extras; quote-attribution / famous-first-line questions deliberately avoided
# (known retrieval-gap class under the lighter demo config — spec §2.2).
#
# 2026-07-13: swapped the Pride and Prejudice question off "Mr. Darcy's estate" --
# consistently failed live ("context does not contain the answer") despite retrieval
# finding the right book. Root cause: the novel never states "Pemberley is Mr. Darcy's
# estate" in one sentence -- it's established by accumulated indirect references across
# many chapters, which no single reranked-to-5 chunk captures. This is a different, harder
# class than the quote-attribution gap above (inferential/multi-hop, not retrieval depth) --
# swapped to a directly-stated fact instead, verified live 3/3.
EXAMPLE_QUESTIONS = [
    "What object in the room does the narrator of The Yellow Wallpaper become obsessed with?",
    "What is the name of Mr. Bennet's estate in Pride and Prejudice?",
    "At which university does Victor Frankenstein study natural philosophy and learn the secret of bestowing life?",
    "What is the name of the captain obsessed with hunting the white whale in Moby-Dick?",
    "Which professor leads the effort to destroy Dracula?",
    "In 'The Adventure of the Speckled Band', what creature is used as the murder weapon?",
    "What is Doctor Manette's daughter's name in A Tale of Two Cities?",
    "What happens to Dorian Gray's portrait as he leads a life of sin?",
    "Which young Englishman visits Dracula's castle at the start of the novel?",
    "Who is Sherlock Holmes's friend and biographer?",
]

DESCRIPTION = (
    "Retrieval-augmented answers over 8 public-domain novels: "
    "The Picture of Dorian Gray · Dracula · Frankenstein · Moby-Dick · "
    "Pride and Prejudice · The Adventures of Sherlock Holmes · "
    "A Tale of Two Cities · The Yellow Wallpaper.\n\n"
    "Hosted demo runs dense retrieval + a light reranker for CPU latency; the "
    "[repo](https://github.com/misterteri/rag-epub) has the full evaluated config "
    "(hybrid BM25+dense, bge-reranker-v2-m3) and the eval harness behind it."
)

# Deep Teal & Terracotta brand palette (see resume/docs/brand-style.md) --
# teal #14555a lands at c600 (buttons/links), terracotta #c9683d at c600
# (secondary accents), replacing Gradio Soft's stock indigo/purple. Font
# override kills Gradio's default Montserrat/IBM Plex Mono Google-Fonts CDN
# pull in favor of the same system-native stack the resume/rag-sql already use.
_SYS_SANS = ("Segoe UI", "-apple-system", "Roboto", "Helvetica Neue", "Arial", "sans-serif")
_SYS_MONO = ("ui-monospace", "SF Mono", "Menlo", "Consolas", "monospace")
_TEAL = gr.themes.Color(
    c50="#eef6f6", c100="#d7e9ea", c200="#b0d3d5", c300="#85b9bc", c400="#56999d",
    c500="#2c7a7f", c600="#14555a", c700="#114245", c800="#0d3336", c900="#082224",
    c950="#051516", name="teal",
)
_TERRACOTTA = gr.themes.Color(
    c50="#fbf2ec", c100="#f5ddc9", c200="#eabf99", c300="#dfa06a", c400="#d4823f",
    c500="#ce7440", c600="#c9683d", c700="#a8502b", c800="#7c3c21", c900="#542915",
    c950="#33170c", name="terracotta",
)
THEME = gr.themes.Soft(
    primary_hue=_TEAL, secondary_hue=_TERRACOTTA, neutral_hue="slate",
    font=_SYS_SANS, font_mono=_SYS_MONO,
)

embed_model = build_embed_model()
index = load_index_from_storage(
    StorageContext.from_defaults(persist_dir=PERSIST_DIR), embed_model=embed_model
)
retriever = index.as_retriever(similarity_top_k=TOP_K)
reranker = build_reranker(top_n=5, model=RERANK_MODEL)

if not STUB:
    from llama_index.llms.litellm import LiteLLM
    # reasoning_effort="none" -> thinkingBudget=0 (litellm's Gemini 2.5 mapping): without this,
    # gemini-2.5-flash's default "thinking" silently ate ~95% of max_tokens on invisible reasoning
    # (confirmed live: finish_reason='length', reasoning_tokens=380/396 completion_tokens), cutting
    # real answers off mid-sentence. Disabling it is correct here: this is a single-turn extractive
    # QA prompt, not a reasoning task.
    llm = LiteLLM(model=GEN_MODEL, temperature=0.0, max_tokens=400,
                  additional_kwargs={"reasoning_effort": "none"})


def answer(question: str, request: gr.Request):
    try:
        demo_guard.check(demo_guard.client_ip(request), question)
    except demo_guard.DemoLimitError as e:
        return f"⚠️ {e}"

    qb = QueryBundle(question.strip())
    top = reranker.postprocess_nodes(retriever.retrieve(qb), qb)
    context = "\n\n---\n\n".join(n.node.get_content() for n in top)
    sources = ", ".join(
        sorted({n.node.metadata.get("file_name", "?").removesuffix(".epub") for n in top})
    )
    if STUB:
        return f"**[stub mode — no LLM call]**\n\nSources: {sources}\n\n{context[:1200]}…"

    prompt = (
        "Answer the question using ONLY the context below. If the context does not "
        f"contain the answer, say so.\n\n<context>\n{context}\n</context>\n\n"
        f"Question: {question.strip()}"
    )
    try:
        resp = llm.complete(prompt)
    except Exception:
        return "⚠️ The demo's LLM backend is unavailable right now (rate limit or quota). Please try again shortly."
    return f"{resp.text}\n\n*Sources: {sources}*"


def generate(request: gr.Request):
    # 1. Guard first, fail-closed — before any LLM call (spec §2.3 step 1). On refusal,
    #    surface a toast and leave the textbox UNCHANGED (never write the error into it —
    #    it could get submitted as a fake question).
    try:
        demo_guard.check_generate(demo_guard.client_ip(request))
    except demo_guard.DemoLimitError as e:
        gr.Warning(str(e))
        return gr.update()
    # 2. Stub mode: no LLM built — return a canned example so the button stays wired.
    if STUB:
        return random.choice(EXAMPLE_QUESTIONS)
    # 3. Sample one passage from the in-memory docstore (free — no retrieval). No length
    #    floor: a weak question is low-stakes, the visitor can just click the dice again.
    node = random.choice(list(index.docstore.docs.values()))
    passage = node.get_content()[:GENERATE_CONTEXT_CHARS]  # 4. truncate to stay cheap
    # 5. Prompt the SAME llm instance (do not build a second one).
    prompt = (
        "Based only on this passage, write one specific, interesting question a reader "
        "could answer just from it. Return only the question, with no preamble.\n\n"
        f"<passage>{passage}</passage>"
    )
    # 6. On LLM failure, same toast surface as the guard refusal; textbox unchanged.
    try:
        resp = llm.complete(prompt)
    except Exception:
        gr.Warning("The demo's LLM backend is unavailable right now (rate limit or quota). Please try again shortly.")
        return gr.update()
    # 7. Return the question into the textbox — do NOT auto-submit (one click = one spend).
    return resp.text.strip()


with gr.Blocks(title="📚 rag-epub — RAG over classic books", theme=THEME) as demo:
    gr.Markdown("# 📚 rag-epub — RAG over classic books")
    gr.Markdown(DESCRIPTION)
    question_box = gr.Textbox(
        label="Ask about the books",
        placeholder="e.g. Why does the narrator hide her journal in The Yellow Wallpaper?",
        # gradio==4.40.0's Textbox has no max_length kwarg (added later); the char cap is
        # still enforced server-side by demo_guard.check() in answer().
        info=f"Max {demo_guard.MAX_QUESTION_CHARS} characters.",
    )
    with gr.Row():
        submit_btn = gr.Button("Submit", variant="primary")
        generate_btn = gr.Button("🎲 Generate a question")
    output = gr.Markdown()
    gr.Examples(
        examples=[[q] for q in EXAMPLE_QUESTIONS],
        inputs=question_box,
        cache_examples=False,   # no fn/outputs: a click only fills the textbox (zero cost)
    )
    submit_btn.click(fn=answer, inputs=question_box, outputs=output)
    question_box.submit(fn=answer, inputs=question_box, outputs=output)
    generate_btn.click(fn=generate, inputs=None, outputs=question_box)

demo.queue(default_concurrency_limit=2)

if __name__ == "__main__":
    demo.launch()
