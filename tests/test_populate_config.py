import importlib
import os

import populate
import rag_pipeline


def test_populate_uses_shared_env_driven_embed_model():
    # Ingestion must embed with the SAME model the query path uses, or stored vectors
    # won't match query vectors. populate must delegate to rag_pipeline.build_embed_model
    # (which honors RAG_EMBED_MODEL), not hardcode its own embedder.
    assert populate.build_embed_model is rag_pipeline.build_embed_model


def test_read_int_env_default(monkeypatch):
    monkeypatch.delenv("RAG_CHUNK_SIZE", raising=False)
    assert populate.read_int_env("RAG_CHUNK_SIZE", 1024) == 1024


def test_read_int_env_override(monkeypatch):
    monkeypatch.setenv("RAG_CHUNK_SIZE", "512")
    assert populate.read_int_env("RAG_CHUNK_SIZE", 1024) == 512


def test_chunk_config_reads_env(monkeypatch):
    monkeypatch.setenv("RAG_CHUNK_SIZE", "512")
    monkeypatch.setenv("RAG_CHUNK_OVERLAP", "64")
    importlib.reload(populate)
    assert populate.CHUNK_SIZE == 512
    assert populate.CHUNK_OVERLAP == 64


def test_build_documents_uses_chapter_loader(monkeypatch):
    monkeypatch.setenv("RAG_CHAPTER_AWARE", "true")
    import importlib
    import populate
    importlib.reload(populate)

    calls = {}

    def fake_loader(path):
        calls["path"] = path
        from llama_index.core import Document
        return [Document(text="x", metadata={"chapter_title": "C0"})]

    monkeypatch.setattr(populate, "load_epub_chapters", fake_loader, raising=False)
    monkeypatch.setattr(populate, "list_epub_paths", lambda: ["epub/a.epub"], raising=False)

    docs = populate.build_documents()
    assert calls["path"] == "epub/a.epub"
    assert docs[0].metadata["chapter_title"] == "C0"
