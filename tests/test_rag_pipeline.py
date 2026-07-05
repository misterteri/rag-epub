import importlib
import os
import warnings as _warnings

import pytest
from ebooklib import epub
from llama_index.core.schema import TextNode
from llama_index.core.vector_stores import VectorStoreQueryResult

import rag_pipeline
import rag_pipeline as rp


class TestRetrievalEnvKnobs:
    """Step 0: the retrieval knobs are env-overridable (defaults = today's baseline),
    so experiments A/B one variable without a code change. Mirrors populate.py's knobs."""

    KNOBS = [
        "RAG_EMBED_MODEL",
        "RAG_EMBED_QUERY_INSTRUCTION",
        "RAG_RERANK_MODEL",
        "RAG_TOP_K",
        "RAG_ALPHA",
        "RAG_MULTI_QUERY",
    ]

    @pytest.fixture(autouse=True)
    def _restore_module(self):
        yield
        for name in self.KNOBS:
            os.environ.pop(name, None)
        importlib.reload(rp)

    def test_embed_model_defaults_to_bge_small(self, monkeypatch):
        monkeypatch.delenv("RAG_EMBED_MODEL", raising=False)
        importlib.reload(rp)
        assert rp.EMBED_MODEL_NAME == "BAAI/bge-small-en-v1.5"

    def test_embed_model_env_override(self, monkeypatch):
        monkeypatch.setenv("RAG_EMBED_MODEL", "BAAI/bge-m3")
        importlib.reload(rp)
        assert rp.EMBED_MODEL_NAME == "BAAI/bge-m3"

    def test_embed_query_instruction_defaults_none(self, monkeypatch):
        # No instruction by default (bge doesn't need one). Instruction-aware models
        # like Qwen3-Embedding set RAG_EMBED_QUERY_INSTRUCTION to prepend their prompt.
        monkeypatch.delenv("RAG_EMBED_QUERY_INSTRUCTION", raising=False)
        importlib.reload(rp)
        assert rp.EMBED_QUERY_INSTRUCTION is None

    def test_embed_query_instruction_env_override(self, monkeypatch):
        monkeypatch.setenv("RAG_EMBED_QUERY_INSTRUCTION", "Instruct: T\nQuery: ")
        importlib.reload(rp)
        assert rp.EMBED_QUERY_INSTRUCTION == "Instruct: T\nQuery: "

    def test_rerank_model_defaults_to_bge_v2_m3(self, monkeypatch):
        # Adopted 2026-07-01 (see eval/RESULTS.md).
        monkeypatch.delenv("RAG_RERANK_MODEL", raising=False)
        importlib.reload(rp)
        assert rp.RERANK_MODEL == "BAAI/bge-reranker-v2-m3"

    def test_rerank_model_env_override(self, monkeypatch):
        monkeypatch.setenv("RAG_RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
        importlib.reload(rp)
        assert rp.RERANK_MODEL == "cross-encoder/ms-marco-MiniLM-L-6-v2"

    def test_top_k_defaults_to_40(self, monkeypatch):
        # Adopted 2026-07-01 (see eval/RESULTS.md).
        monkeypatch.delenv("RAG_TOP_K", raising=False)
        importlib.reload(rp)
        assert rp.RETRIEVE_TOP_K == 40

    def test_top_k_env_override(self, monkeypatch):
        monkeypatch.setenv("RAG_TOP_K", "60")
        importlib.reload(rp)
        assert rp.RETRIEVE_TOP_K == 60

    def test_alpha_defaults_to_075(self, monkeypatch):
        monkeypatch.delenv("RAG_ALPHA", raising=False)
        importlib.reload(rp)
        assert rp.RETRIEVE_ALPHA == 0.75

    def test_alpha_env_override(self, monkeypatch):
        monkeypatch.setenv("RAG_ALPHA", "0.5")
        importlib.reload(rp)
        assert rp.RETRIEVE_ALPHA == 0.5

    def test_multi_query_defaults_to_1_off(self, monkeypatch):
        # 1 = plain single query (no fusion). >1 turns on multi-query expansion.
        monkeypatch.delenv("RAG_MULTI_QUERY", raising=False)
        importlib.reload(rp)
        assert rp.MULTI_QUERY == 1

    def test_multi_query_env_override(self, monkeypatch):
        monkeypatch.setenv("RAG_MULTI_QUERY", "4")
        importlib.reload(rp)
        assert rp.MULTI_QUERY == 4


class FakeEmbed:
    def get_query_embedding(self, text):
        return [0.1, 0.2, 0.3]


class FakeVectorStore:
    def __init__(self, nodes):
        self._nodes = nodes
        self.last_query = None

    def query(self, vector_store_query, **kwargs):
        self.last_query = vector_store_query
        return VectorStoreQueryResult(
            nodes=self._nodes,
            similarities=[0.9] * len(self._nodes),
            ids=[n.node_id for n in self._nodes],
        )


class FakeLink:
    def __init__(self, href, title):
        self.href = href
        self.title = title


def test_get_device_returns_cpu_or_cuda():
    assert rag_pipeline.get_device() in ("cpu", "cuda")


def test_strip_gutenberg_boilerplate_keeps_only_the_work():
    raw = (
        "The Project Gutenberg eBook of Something\n"
        "This eBook is for the use of anyone... LICENSE HEADER\n"
        "*** START OF THE PROJECT GUTENBERG EBOOK SOMETHING ***\n"
        "Real story content here.\n"
        "*** END OF THE PROJECT GUTENBERG EBOOK SOMETHING ***\n"
        "Section 1. License footer legalese... donations...\n"
    )
    out = rag_pipeline.strip_gutenberg_boilerplate(raw)
    assert out == "Real story content here."
    assert "LICENSE HEADER" not in out
    assert "footer legalese" not in out


def test_strip_gutenberg_boilerplate_passthrough_without_markers():
    text = "Just some text with no Gutenberg markers."
    assert rag_pipeline.strip_gutenberg_boilerplate(text) == text


def test_build_llm_defaults_thinking_off():
    llm = rag_pipeline.build_llm()
    assert llm.model == rag_pipeline.LLM_MODEL
    assert llm.thinking is False


def test_build_llm_model_is_swappable_and_thinking_toggleable():
    llm = rag_pipeline.build_llm(model="llama3.2:3b", thinking=True)
    assert llm.model == "llama3.2:3b"
    assert llm.thinking is True


def test_build_llm_defaults_to_greedy_temperature():
    # Greedy (temp=0) makes generation deterministic so faithfulness/answer_relevancy
    # are reproducible across eval runs, not ~0.03 sampling noise (see eval/RESULTS.md
    # variance check). The LiteLLM/judge path was already temp=0; this matches the local
    # Ollama generator to it.
    llm = rag_pipeline.build_llm(model="qwen2.5:3b-instruct")
    assert llm.temperature == 0.0


def test_retriever_builds_query_with_defaults():
    nodes = [TextNode(text="hello world", id_="a")]
    store = FakeVectorStore(nodes)
    retriever = rag_pipeline.VectorDBRetriever(
        vector_store=store,
        embed_model=FakeEmbed(),
        similarity_top_k=10,
        alpha=0.75,
    )
    out = retriever.retrieve("what happens?")
    assert store.last_query.similarity_top_k == 10
    assert store.last_query.alpha == 0.75
    assert len(out) == 1
    assert out[0].score == 0.9


def test_retriever_passes_query_str_and_hybrid_mode():
    nodes = [TextNode(text="hello world", id_="a")]
    store = FakeVectorStore(nodes)
    retriever = rag_pipeline.VectorDBRetriever(
        vector_store=store,
        embed_model=FakeEmbed(),
        query_mode="hybrid",
        similarity_top_k=20,
        alpha=0.5,
    )
    retriever.retrieve("who is the narrator?")
    assert store.last_query.query_str == "who is the narrator?"
    assert store.last_query.mode == "hybrid"
    assert store.last_query.alpha == 0.5


def test_query_engine_wires_reranker_when_provided():
    from llama_index.core.llms import MockLLM
    from llama_index.core.postprocessor.types import BaseNodePostprocessor

    class NoOpPostprocessor(BaseNodePostprocessor):
        def _postprocess_nodes(self, nodes, query_bundle=None):
            return nodes

    engine = rag_pipeline.build_query_engine(
        FakeVectorStore([]), FakeEmbed(), MockLLM(), reranker=NoOpPostprocessor()
    )
    assert len(engine._node_postprocessors) == 1


def test_query_engine_has_no_postprocessor_by_default():
    from llama_index.core.llms import MockLLM

    engine = rag_pipeline.build_query_engine(
        FakeVectorStore([]), FakeEmbed(), MockLLM()
    )
    assert len(engine._node_postprocessors) == 0


def test_query_engine_plain_retriever_when_single_query():
    from llama_index.core.llms import MockLLM

    engine = rag_pipeline.build_query_engine(
        FakeVectorStore([]), FakeEmbed(), MockLLM(), num_queries=1
    )
    assert isinstance(engine._retriever, rag_pipeline.VectorDBRetriever)


def test_query_engine_wraps_fusion_retriever_when_multi_query():
    from llama_index.core.llms import MockLLM
    from llama_index.core.retrievers import QueryFusionRetriever

    engine = rag_pipeline.build_query_engine(
        FakeVectorStore([]), FakeEmbed(), MockLLM(), num_queries=4
    )
    assert isinstance(engine._retriever, QueryFusionRetriever)


class TestIngestionHelpers:
    def test_html_to_text_strips_tags(self):
        assert rp.html_to_text("<p>Hello <b>world</b></p>") == "Hello world"

    def test_html_to_text_drops_script_style(self):
        out = rp.html_to_text("<style>x{}</style><p>Keep</p><script>y()</script>")
        assert out == "Keep"

    def test_is_boilerplate_only_true_for_short_license(self):
        assert rp.is_boilerplate_only("PROJECT GUTENBERG LICENSE") is True

    def test_is_boilerplate_only_false_for_prose(self):
        prose = "Call me Ishmael. " * 30
        assert rp.is_boilerplate_only(prose) is False

    def test_chapter_title_from_toc_match(self):
        toc = [FakeLink("chap1.xhtml", "The Beginning")]
        assert rp.chapter_title_from_toc(toc, "chap1.xhtml", 0) == "The Beginning"

    def test_chapter_title_from_toc_match_ignores_fragment(self):
        toc = [FakeLink("chap1.xhtml#sec", "The Beginning")]
        assert rp.chapter_title_from_toc(toc, "chap1.xhtml", 0) == "The Beginning"

    def test_chapter_title_from_toc_default(self):
        assert rp.chapter_title_from_toc([], "missing.xhtml", 3) == "Chapter 3"

    def test_context_header_format(self):
        assert rp.context_header("Dracula", "Chapter 2") == "[Book: Dracula — Chapter: Chapter 2]"


def _make_epub(path, chapters, title="Test Book", author="A. Author"):
    book = epub.EpubBook()
    book.set_title(title)
    book.add_author(author)
    items = []
    for i, (fname, ctitle, html) in enumerate(chapters):
        ch = epub.EpubHtml(title=ctitle, file_name=fname, content=html)
        book.add_item(ch)
        items.append(ch)
    book.toc = tuple(epub.Link(c.file_name, c.title, f"id{i}") for i, c in enumerate(items))
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = items
    epub.write_epub(str(path), book)


class TestLoadEpubChapters:
    def test_returns_one_document_per_content_chapter(self, tmp_path):
        p = tmp_path / "b.epub"
        _make_epub(p, [
            ("c1.xhtml", "Opening", "<p>" + "Real prose here. " * 30 + "</p>"),
            ("c2.xhtml", "Closing", "<p>" + "More real prose. " * 30 + "</p>"),
        ])
        docs = rp.load_epub_chapters(str(p))
        assert len(docs) == 2
        assert docs[0].metadata["book_title"] == "Test Book"
        assert docs[0].metadata["author"] == "A. Author"
        assert docs[0].metadata["chapter_title"] == "Opening"
        assert docs[0].metadata["chapter_index"] == 0
        assert "Real prose" in docs[0].text

    def test_drops_boilerplate_only_chapter(self, tmp_path):
        p = tmp_path / "b.epub"
        _make_epub(p, [
            ("lic.xhtml", "License", "<p>PROJECT GUTENBERG LICENSE</p>"),
            ("c1.xhtml", "Story", "<p>" + "Real prose here. " * 30 + "</p>"),
        ])
        docs = rp.load_epub_chapters(str(p))
        titles = [d.metadata["chapter_title"] for d in docs]
        assert "License" not in titles
        assert "Story" in titles

    def test_loader_does_not_mutate_text(self, tmp_path):
        """load_epub_chapters must not prepend headers — that happens at node level."""
        p = tmp_path / "b.epub"
        _make_epub(p, [("c1.xhtml", "Opening", "<p>" + "Real prose here. " * 30 + "</p>")])
        docs = rp.load_epub_chapters(str(p))
        assert not docs[0].text.startswith("[Book:")

    def test_fallback_on_unreadable_file(self, tmp_path):
        bad = tmp_path / "not.epub"
        bad.write_text("this is not an epub")
        with _warnings.catch_warnings(record=True) as caught:
            _warnings.simplefilter("always")
            docs = rp.load_epub_chapters(str(bad))
        assert len(docs) >= 1  # fallback produced at least one Document
        assert any("fall" in str(w.message).lower() or "fail" in str(w.message).lower()
                   for w in caught)
        # Verify all five metadata keys exist in every returned Document
        required_keys = {"book_title", "author", "chapter_title", "chapter_index", "source_file"}
        for doc in docs:
            assert required_keys.issubset(set(doc.metadata.keys())), (
                f"Document missing keys. Expected {required_keys}, got {set(doc.metadata.keys())}"
            )


class TestPrependContextHeaders:
    """Tests for prepend_context_headers — the node-level header injection that
    ensures EVERY chunk (not just the first) carries the book/chapter context."""

    def test_all_nodes_get_header_prepended(self):
        """Core regression for I1: both nodes of a chapter must carry the header."""
        meta = {"book_title": "Dracula", "chapter_title": "Chapter 1"}
        n1 = TextNode(text="First chunk of prose.", metadata=meta)
        n2 = TextNode(text="Second chunk of prose.", metadata=meta)
        result = rp.prepend_context_headers([n1, n2])
        header = rp.context_header("Dracula", "Chapter 1")
        assert result is [n1, n2] or result == [n1, n2]  # returns same list
        assert n1.text.startswith(header)
        assert n2.text.startswith(header)
        assert "First chunk" in n1.text
        assert "Second chunk" in n2.text

    def test_node_missing_book_metadata_unchanged(self):
        """A node without book_title or chapter_title must not be modified."""
        n = TextNode(text="No metadata here.", metadata={"author": "Someone"})
        original_text = n.text
        rp.prepend_context_headers([n])
        assert n.text == original_text

    def test_node_missing_chapter_title_unchanged(self):
        """A node with book_title but no chapter_title must not be modified."""
        n = TextNode(text="Partial metadata.", metadata={"book_title": "SomeBook"})
        original_text = n.text
        rp.prepend_context_headers([n])
        assert n.text == original_text

    def test_returns_nodes_list(self):
        """prepend_context_headers must return the nodes list for chaining."""
        nodes = [TextNode(text="x", metadata={"book_title": "B", "chapter_title": "C"})]
        result = rp.prepend_context_headers(nodes)
        assert result is nodes


def test_select_answer_template_switches_on_concise():
    import rag_pipeline
    assert rag_pipeline.select_answer_template(True) is rag_pipeline.CONCISE_TEMPLATE
    assert rag_pipeline.select_answer_template(False) is rag_pipeline.ANSWER_TEMPLATE


def test_concise_template_uses_llamaindex_placeholders():
    # must use {context_str}/{query_str} (not the [context]/[query] the old template had,
    # which LlamaIndex never substitutes) or the context/question never reach the model.
    import rag_pipeline
    t = rag_pipeline.CONCISE_TEMPLATE.template
    assert "{context_str}" in t and "{query_str}" in t


def test_build_llm_context_window_from_env(monkeypatch):
    # RAG_NUM_CTX caps the Ollama context window (needed for big-context models on
    # a small-RAM host; also the lever for "does the generator seeing all chunks help").
    import rag_pipeline
    monkeypatch.setenv("RAG_NUM_CTX", "4096")
    llm = rag_pipeline.build_llm("qwen2.5:3b-instruct")
    assert llm.context_window == 4096


def test_build_llm_default_caps_context_at_4096(monkeypatch):
    # Unset RAG_NUM_CTX now defaults to 4096 (bundled with the granite4.1:8b generator
    # adoption 2026-07-03): granite's native 128K OOMs a small host, and 4096 was also the
    # measured-best window (8192 let a distractor chunk in and dropped correctness).
    import rag_pipeline
    monkeypatch.delenv("RAG_NUM_CTX", raising=False)
    llm = rag_pipeline.build_llm("qwen2.5:3b-instruct")
    assert llm.context_window == 4096


def test_build_llm_num_ctx_zero_uses_native_context(monkeypatch):
    # RAG_NUM_CTX=0 is the explicit escape hatch back to the model's native window.
    import rag_pipeline
    monkeypatch.setenv("RAG_NUM_CTX", "0")
    llm = rag_pipeline.build_llm("qwen2.5:3b-instruct")
    assert llm.context_window != 4096
