---
title: rag-epub — RAG over classic books
emoji: 📚
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: 4.40.0
python_version: "3.11"
app_file: app.py
license: mit
---

# rag-epub — hosted demo

Ask questions about 8 public-domain novels (Moby-Dick, Dracula, Frankenstein, …).
Answers are grounded in retrieved passages and cite their source book.

**Honest deltas vs the evaluated config** (this is a free-CPU demo):
- Retrieval here is dense-only; the repo's evaluated config uses Weaviate hybrid BM25+dense (α=0.75).
- Reranker here is `ms-marco-MiniLM-L-6-v2` (fast on CPU); the evaluated config uses `bge-reranker-v2-m3`.
- Generator: `gemini/gemini-2.5-flash` (pinned id). The repo default is a fully local `granite4.1:8b` via Ollama.
- Rate limits apply (per-visitor and daily) — clone the repo to run without limits.

**The engineering:** eval-gated tuning against a 100-question golden set —
methodology, experiment log, and all numbers in the
[GitHub repo](https://github.com/misterteri/rag-epub).
