"""Opt-in Phoenix tracing for the RAG pipeline.

Off by default. Set `RAG_TRACE=phoenix` to stream OpenTelemetry traces (retrieve
-> rerank -> generate spans) to a local Phoenix server for a browsable dashboard
with per-run history. See `compose.yaml` (phoenix-rag-epub service, port 6006).

IMPORTANT pin: `openinference-instrumentation-llama-index` must be `<4` — the 4.x
line requires llama-index-core >= 0.14.19, which collides with this project's
`llama-index-core <0.13` pin. pip's resolver does NOT catch this (the version is
enforced at instrument() time), so 4.x installs fine then silently no-ops. 3.3.3
(needs llama-index-core >= 0.10.43) is verified working; see requirements.txt.
"""

import os


def setup_tracing():
    """Enable Phoenix tracing iff RAG_TRACE=phoenix. Returns the tracer provider,
    or None when disabled (a pure no-op that imports nothing extra)."""
    if os.environ.get("RAG_TRACE", "").strip().lower() != "phoenix":
        return None

    from phoenix.otel import register

    endpoint = os.environ.get("PHOENIX_ENDPOINT", "http://localhost:6006/v1/traces")
    project = os.environ.get("PHOENIX_PROJECT", "rag-epub")
    tracer_provider = register(project_name=project, endpoint=endpoint, auto_instrument=False)

    from openinference.instrumentation.llama_index import LlamaIndexInstrumentor

    LlamaIndexInstrumentor().instrument(tracer_provider=tracer_provider)
    print(f"tracing: Phoenix ON (project={project}, endpoint={endpoint})", flush=True)
    return tracer_provider
