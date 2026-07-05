import rag_tracing


def test_setup_tracing_noop_when_disabled(monkeypatch):
    # Default (no RAG_TRACE): must be a no-op returning None, with NO phoenix import
    # or side effects, so normal runs are completely unaffected.
    monkeypatch.delenv("RAG_TRACE", raising=False)
    assert rag_tracing.setup_tracing() is None


def test_setup_tracing_noop_when_not_phoenix(monkeypatch):
    monkeypatch.setenv("RAG_TRACE", "false")
    assert rag_tracing.setup_tracing() is None


def test_setup_tracing_is_case_insensitive_off(monkeypatch):
    monkeypatch.setenv("RAG_TRACE", "NONE")
    assert rag_tracing.setup_tracing() is None
