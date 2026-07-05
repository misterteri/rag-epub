import os
import re
import warnings
from pathlib import Path
from typing import Any, Optional

import torch
from llama_index.core import Document, PromptTemplate, QueryBundle
from llama_index.readers.file import EpubReader
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import NodeWithScore
from llama_index.core.vector_stores import VectorStoreQuery
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

warnings.filterwarnings("ignore")


def _load_dotenv(path: str = ".env") -> None:
    """Load KEY=VALUE lines from a local .env into os.environ (no dependency), so API
    keys (e.g. GEMINI_API_KEY for litellm generators/judges) are available everywhere.
    Existing env vars win."""
    if not os.path.exists(path):
        return
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key, value = key.strip(), value.strip().strip("'\"")
            if key and key not in os.environ:
                os.environ[key] = value


_load_dotenv()

INDEX_NAME = "Epub"
TEXT_KEY = "content"
# Env-overridable so retrieval knobs A/B one variable without a code change (Step 0 of the
# tuning runbook). Defaults = the measured baseline (see eval/RESULTS.md), so leaving the
# env unset reproduces it exactly.
EMBED_MODEL_NAME = os.environ.get("RAG_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
# Prompt prepended to the QUERY (not documents) before embedding. Instruction-aware
# models need their own prompt, e.g. Qwen3-Embedding wants
# "Instruct: <task>\nQuery: ". Empty by default (bge-small doesn't need one).
EMBED_QUERY_INSTRUCTION = os.environ.get("RAG_EMBED_QUERY_INSTRUCTION", "") or None
# Hybrid retrieval funnel: retrieve RETRIEVE_TOP_K candidates, rerank to the top 5. alpha
# weights dense (1.0) vs BM25 (0.0); 0.75 leans semantic. Consumed by evaluate.py / query.py.
# top_k=40 adopted 2026-07-01: widening 20->40 under the bge-reranker-v2-m3 cross-encoder
# lifted context_precision +0.016 (the deeper pool the stronger reranker can exploit).
RETRIEVE_TOP_K = int(os.environ.get("RAG_TOP_K", "40"))
# How many reranked chunks the generator actually reads (the "select" side of the funnel).
# Default 5 — kept after the top_n sweep (2026-07-03): top_n=4 AND top_n=3 both REGRESSED
# (answer_correctness 0.616->0.602->0.587, context_recall 0.643->0.615->0.580 — both breach
# the gates). Fewer chunks = less coverage. This does NOT contradict the num_ctx=4096 clip:
# num_ctx keeps all 5 chunks *retrieved* (recall intact) while limiting the generator's token
# exposure to the 5th; cutting top_n drops the 5th from retrieval entirely (recall falls). The
# clip and the count are different levers — the clip helped, cutting the count hurt.
RERANK_TOP_N = int(os.environ.get("RAG_RERANK_TOP_N", "5"))
RETRIEVE_ALPHA = float(os.environ.get("RAG_ALPHA", "0.75"))
# Multi-query expansion: >1 generates that many query variations (including the original)
# via the LLM, retrieves for each, and fuses with reciprocal rank fusion before reranking.
# 1 = off (plain single query). Targets question<->passage vocabulary mismatch.
MULTI_QUERY = int(os.environ.get("RAG_MULTI_QUERY", "1"))

# Default generator. granite4.1:8b adopted 2026-07-03: the first *local* generator to beat
# the qwen2.5:3b baseline on the trusted metric — answer_correctness 0.5712 -> 0.6160 (+0.045,
# confirmed over 3 deterministic runs; decide.py ADOPT). The generator was the ceiling: on
# worst-correctness questions the 3B model abstained/garbled on context it *had* retrieved;
# granite uses the same context better. REQUIRES a bounded context window (see RAG_NUM_CTX
# below) — its native 128K KV cache spills to system RAM and OOMs a small host.
# History: qwen2.5:3b was the prior sweet spot (faithfulness 0.25 -> 0.62 vs qwen3.5:0.8b on
# the 30q eval); qwen2.5:7b (faithfulness-only gain, HOLD) and gemini-flash (+0.059 corr but
# cloud — declined to keep local/offline) were the other rungs. Full ladder in eval/RESULTS.md.
# Env-overridable so the model swaps without code changes. Thinking/reasoning is OFF by
# default (extractive task; reasoning adds ~50x latency and drifts off-context).
LLM_MODEL = os.environ.get("RAG_LLM_MODEL", "granite4.1:8b")
DEFAULT_THINKING = os.environ.get("RAG_LLM_THINKING", "false").lower() in (
    "1",
    "true",
    "yes",
)

# Cross-encoder reranker: scores (query, chunk) pairs jointly for the second stage of
# the retrieve-wide-then-rerank funnel. Downloads once, runs on get_device().
# bge-reranker-v2-m3 (568M, ~2.2GB, MIT) adopted 2026-07-01: replacing the 33M
# ms-marco-MiniLM-L-6-v2 lifted context_precision +0.019, and with top_k=40 the pair
# cleared the +0.03 bar (0.6645 -> 0.6995). Env-overridable to A/B other cross-encoders.
RERANK_MODEL = os.environ.get("RAG_RERANK_MODEL", "BAAI/bge-reranker-v2-m3")

ANSWER_TEMPLATE = PromptTemplate(
    """
            **Book Summarization and Fact-Checking Template**

            **Step 1: Parse Context Information**
            Extract and utilize relevant knowledge from the provided context within `<context></context>` XML tags.

            **Step 2: Analyze User Query**
            Carefully read and comprehend the user's query, pinpointing the key concepts, entities, and intent behind the question.

            **Step 3: Determine Response**
            If the answer to the user's query can be directly inferred from the context information, provide a concise and accurate response in the same language as the user's query.

            **Step 4: Handle Uncertainty**
            If the answer is not clear, ask the user for clarification to ensure an accurate response.

            **Step 5: Avoid Context Attribution**
            When formulating your response, do not indicate that the information was derived from the context.

            **Step 6: Respond in User's Language**
            Maintain consistency by ensuring the response is in the same language as the user's query.

            **Step 7: Provide Response**
            Generate a clear, concise, and informative response to the user's query, adhering to the guidelines outlined above.

            User Query: [query]
            <context>
            [context]
            </context>
            """
)

# Concise-answer mode (RAG_CONCISE). The failure triage (2026-07-03) found ~1/4 of "wrong"
# answers were actually correct-but-verbose: answer_correctness is an F1 over claims, so every
# extra sentence granite adds counts as a false positive and tanks the score. A terse one-fact
# answer should lift correctness by cutting those false positives (and is better UX). This
# template also uses the correct {context_str}/{query_str} placeholders and is passed as the
# `summary_template` that tree_summarize actually reads (ANSWER_TEMPLATE above was passed as
# refine_template, which tree_summarize ignores — so it never took effect). Default off, tested.
CONCISE_ANSWER = os.environ.get("RAG_CONCISE", "false").lower() in ("1", "true", "yes")

CONCISE_TEMPLATE = PromptTemplate(
    "Use only the context below to answer the question.\n"
    "Reply with the shortest correct answer — ideally a single sentence giving just the fact "
    "asked. Do not restate the question, add background, hedge, or explain your reasoning.\n"
    "---------------------\n"
    "{context_str}\n"
    "---------------------\n"
    "Question: {query_str}\n"
    "Short answer: "
)


def select_answer_template(concise: bool) -> PromptTemplate:
    """Concise one-fact prompt when `concise`, else the legacy verbose template."""
    return CONCISE_TEMPLATE if concise else ANSWER_TEMPLATE


_GUTENBERG_START = re.compile(
    r"\*\*\*\s*START OF TH(?:E|IS) PROJECT GUTENBERG EBOOK.*?\*\*\*",
    re.IGNORECASE | re.DOTALL,
)
_GUTENBERG_END = re.compile(
    r"\*\*\*\s*END OF TH(?:E|IS) PROJECT GUTENBERG EBOOK.*?\*\*\*",
    re.IGNORECASE | re.DOTALL,
)


def strip_gutenberg_boilerplate(text: str) -> str:
    """Remove Project Gutenberg license header/footer, keeping only the work itself.

    Gutenberg texts wrap the actual book between standard
    `*** START OF THE PROJECT GUTENBERG EBOOK ... ***` and `*** END ... ***`
    markers. Everything outside those is license boilerplate that pollutes
    retrieval. If a marker is absent, that side is left untouched.
    """
    start = _GUTENBERG_START.search(text)
    if start:
        text = text[start.end():]
    end = _GUTENBERG_END.search(text)
    if end:
        text = text[: end.start()]
    return text.strip()


_TAG_RE = re.compile(r"<[^>]+>")
_SCRIPT_STYLE_RE = re.compile(r"<(script|style)[^>]*>.*?</\1>", re.DOTALL | re.IGNORECASE)
_WS_RE = re.compile(r"\s+")
_LICENSE_PHRASES = ("PROJECT GUTENBERG", "START OF THE PROJECT", "END OF THE PROJECT")


def html_to_text(html: str) -> str:
    html = _SCRIPT_STYLE_RE.sub("", html)
    text = _TAG_RE.sub("", html)
    return _WS_RE.sub(" ", text).strip()


def is_boilerplate_only(text: str) -> bool:
    cleaned = strip_gutenberg_boilerplate(text)
    stripped = cleaned.strip()
    if len(stripped) < 200:
        return True
    upper = stripped.upper()
    has_license = any(p in upper for p in _LICENSE_PHRASES)
    has_sentences = any(ch in stripped for ch in ".!?")
    return has_license and not has_sentences


def chapter_title_from_toc(toc, href: str, index: int) -> str:
    target = href.split("#")[0]
    for entry in toc or []:
        link = entry[0] if isinstance(entry, tuple) else entry
        entry_href = getattr(link, "href", "") or ""
        if entry_href.split("#")[0] == target:
            title = getattr(link, "title", "") or ""
            if title.strip():
                return title.strip()
    return f"Chapter {index}"


def context_header(book_title: str, chapter_title: str) -> str:
    return f"[Book: {book_title} — Chapter: {chapter_title}]"


def prepend_context_headers(nodes):
    """Prepend the book/chapter context header to each node's text in place,
    for nodes carrying both book_title and chapter_title metadata. Returns nodes."""
    for n in nodes:
        book_title = n.metadata.get("book_title")
        chapter_title = n.metadata.get("chapter_title")
        if book_title and chapter_title:
            n.text = context_header(book_title, chapter_title) + "\n\n" + n.text
    return nodes


def load_epub_chapters(path: str) -> list:
    """Parse an EPUB into one LlamaIndex Document per spine chapter.

    Iterates the EPUB spine (reading order), converts HTML to plain text,
    strips Gutenberg boilerplate, drops boilerplate-only items, and attaches
    per-chapter metadata. Does not mutate Document.text — context headers are
    applied at the node level (after splitting) by prepend_context_headers().

    On any exception (including corrupted or non-EPUB files), issues a warning
    and falls back to ``EpubReader`` for a single whole-book Document. If
    EpubReader also fails, a minimal placeholder Document is returned so the
    caller always receives at least one Document.
    """
    import ebooklib
    from ebooklib import epub as _epub

    try:
        book = _epub.read_epub(path)
        title = (book.get_metadata("DC", "title") or [["Unknown"]])[0][0]
        creators = book.get_metadata("DC", "creator")
        author = creators[0][0] if creators else "Unknown"

        docs = []
        index = 0
        for spine_id, _linear in book.spine:
            item = book.get_item_with_id(spine_id)
            if item is None or item.get_type() != ebooklib.ITEM_DOCUMENT:
                continue
            raw = item.get_content().decode("utf-8", errors="ignore")
            # Check boilerplate on extracted text, not raw HTML — HTML attribute
            # URLs contain dots which would falsely set has_sentences=True.
            text = html_to_text(raw)
            if is_boilerplate_only(text):
                continue
            text = strip_gutenberg_boilerplate(text)
            chapter_title = chapter_title_from_toc(book.toc, item.get_name(), index)
            docs.append(
                Document(
                    text=text,
                    metadata={
                        "book_title": title,
                        "author": author,
                        "chapter_title": chapter_title,
                        "chapter_index": index,
                        "source_file": path,
                    },
                )
            )
            index += 1

        if not docs:
            raise ValueError(f"no content chapters parsed from {path}")
        return docs

    except Exception as exc:
        warnings.warn(
            f"load_epub_chapters failed for {path} ({exc}); falling back to EpubReader.",
            stacklevel=2,
        )
        try:
            docs = EpubReader().load_data(Path(path))
            for d in docs:
                d.metadata.setdefault("source_file", path)
            return docs
        except Exception as exc2:
            warnings.warn(
                f"EpubReader fallback also failed for {path} ({exc2}); returning placeholder Document.",
                stacklevel=2,
            )
            return [Document(
                text="",
                metadata={
                    "book_title": "Unknown",
                    "author": "Unknown",
                    "chapter_title": "Unknown",
                    "chapter_index": -1,
                    "source_file": path,
                },
            )]


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def connect_weaviate():
    import weaviate  # lazy: the Space variant runs without weaviate installed

    return weaviate.connect_to_local(port=8080, grpc_port=50051)


def build_embed_model() -> HuggingFaceEmbedding:
    return HuggingFaceEmbedding(
        model_name=EMBED_MODEL_NAME,
        device=get_device(),
        query_instruction=EMBED_QUERY_INSTRUCTION,
    )


def build_llm(
    model: Optional[str] = None,
    thinking: bool = DEFAULT_THINKING,
    temperature: float = 0.0,
):
    """Build the generator LLM. A name with a '/' is a LiteLLM/API model
    (e.g. 'gemini/gemini-2.5-flash'); otherwise it is a local Ollama model.
    The matching provider key (GEMINI_API_KEY, loaded from .env) must be set.

    Defaults to greedy decoding (temperature=0.0) so generation is deterministic:
    without it the Ollama generator sampled (~0.8), adding ~0.03 run-to-run noise to
    faithfulness/answer_relevancy (see eval/RESULTS.md variance check). Extractive Q&A
    doesn't benefit from sampling anyway."""
    name = model or LLM_MODEL
    if "/" in name:
        from llama_index.llms.litellm import LiteLLM

        return LiteLLM(model=name, temperature=temperature)
    # RAG_NUM_CTX caps the Ollama context window. Default is 4096 (not native): granite4.1's
    # native 128K KV cache spills to system RAM and OOMs a small host, so the default generator
    # requires a bound. 4096 is also the *measured-best* value — an 8192 A/B (2026-07-03) let
    # granite see all 5 reranked chunks but answer_correctness DROPPED 0.6160 -> 0.5902: the 5th
    # (lowest-reranked) chunk is a distractor, so truncating to the top-relevance chunks helps.
    # Set RAG_NUM_CTX=0 for the model's native window (only safe for small-context models).
    # Only affects the local Ollama path.
    from llama_index.llms.ollama import Ollama  # lazy: Space has no ollama adapter
    num_ctx = int(os.environ.get("RAG_NUM_CTX", "4096")) or None
    extra = {"context_window": num_ctx} if num_ctx else {}
    return Ollama(
        model=name, thinking=thinking, temperature=temperature, request_timeout=120.0,
        **extra,
    )


def build_reranker(
    top_n: int = 5, model: str = RERANK_MODEL
) -> SentenceTransformerRerank:
    """Cross-encoder reranker: re-scores retrieved candidates and keeps the top_n.
    Used as a node postprocessor between retrieval and generation."""
    return SentenceTransformerRerank(top_n=top_n, model=model, device=get_device())


def build_vector_store(weaviate_client):
    from llama_index.vector_stores.weaviate import WeaviateVectorStore  # lazy: see connect_weaviate

    return WeaviateVectorStore(
        weaviate_client=weaviate_client, index_name=INDEX_NAME, text_key=TEXT_KEY
    )


class VectorDBRetriever(BaseRetriever):
    def __init__(
        self,
        vector_store: Any,
        embed_model: Any,
        query_mode: str = "default",
        similarity_top_k: int = 10,
        alpha: float = 0.75,
    ) -> None:
        self._vector_store = vector_store
        self._embed_model = embed_model
        self._query_mode = query_mode
        self._similarity_top_k = similarity_top_k
        self._alpha = alpha
        super().__init__()

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        query_embedding = self._embed_model.get_query_embedding(query_bundle.query_str)

        vector_store_query = VectorStoreQuery(
            query_embedding=query_embedding,
            query_str=query_bundle.query_str,
            similarity_top_k=self._similarity_top_k,
            mode=self._query_mode,
            alpha=self._alpha,
        )

        query_result = self._vector_store.query(vector_store_query)

        nodes_with_scores = []
        for index, node in enumerate(query_result.nodes):
            score: Optional[float] = None
            if query_result.similarities is not None:
                score = query_result.similarities[index]
            nodes_with_scores.append(NodeWithScore(node=node, score=score))
        return nodes_with_scores


def build_query_engine(
    vector_store,
    embed_model,
    llm,
    *,
    similarity_top_k: int = 10,
    alpha: float = 0.75,
    query_mode: str = "hybrid",
    reranker=None,
    num_queries: int = 1,
) -> RetrieverQueryEngine:
    retriever = VectorDBRetriever(
        vector_store=vector_store,
        embed_model=embed_model,
        query_mode=query_mode,
        similarity_top_k=similarity_top_k,
        alpha=alpha,
    )
    if num_queries and num_queries > 1:
        # Multi-query expansion: generate num_queries variations, retrieve each, fuse (RRF).
        # Reranker still runs once on the fused pool downstream.
        from llama_index.core.retrievers import QueryFusionRetriever

        retriever = QueryFusionRetriever(
            [retriever],
            llm=llm,
            num_queries=num_queries,
            mode="reciprocal_rerank",
            similarity_top_k=similarity_top_k,
            use_async=False,
            verbose=False,
        )
    node_postprocessors = [reranker] if reranker is not None else []
    if CONCISE_ANSWER:
        # Pass as summary_template — the prompt tree_summarize actually uses.
        return RetrieverQueryEngine.from_args(
            retriever,
            llm=llm,
            response_mode="tree_summarize",
            summary_template=CONCISE_TEMPLATE,
            node_postprocessors=node_postprocessors,
        )
    return RetrieverQueryEngine.from_args(
        retriever,
        llm=llm,
        response_mode="tree_summarize",
        refine_template=ANSWER_TEMPLATE,
        node_postprocessors=node_postprocessors,
    )
