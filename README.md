# rag-epub

Local-first **Retrieval-Augmented Generation** over EPUB books, built around an
eval-gated tuning loop: every retrieval or generation change is measured against a
100-question golden set before it's kept.

[![Try the live demo](https://huggingface.co/datasets/huggingface/badges/resolve/main/open-in-hf-spaces-md-dark.svg)](https://huggingface.co/spaces/misterteri/rag-epub)

Want to try it with zero setup first? The [hosted Space](https://huggingface.co/spaces/misterteri/rag-epub)
runs a lighter CPU-friendly config (dense-only retrieval, a smaller reranker) — see
[`space/README.md`](space/README.md) for the exact deltas vs. the evaluated config below.

## Quickstart

Prerequisites: Python 3.11 (a conda env works well: `conda create -n rag-epub
python=3.11`), Docker + Docker Compose, and [Ollama](https://ollama.com/) if you want the
local generator.

```bash
git clone <this repo> && cd rag-epub
python3 -m venv .venv && source .venv/bin/activate   # or your conda env
pip install -r requirements.txt
ollama pull granite4.1:8b                            # local generator (see GPU note below)
```

**A. Instant sample** — the repo bundles one public-domain book (*The Yellow
Wallpaper*), so you can see the whole pipeline run in a few minutes, including the
first-run model downloads (embedder ~130 MB, reranker ~2.2 GB):

```bash
sudo docker compose up -d weaviate-rag-epub   # Weaviate (sudo if your user isn't in the docker group)
python populate.py                            # ingests ./epub — the bundled book
python query.py                               # Gradio UI at http://127.0.0.1:7860
```

**B. Full corpus** — the 8 public-domain books the eval's golden set was written
against:

```bash
./download_books.sh   # fetches the other 7 EPUBs from Project Gutenberg into ./epub

# populate.py appends, so wipe the old collection before re-ingesting the full corpus:
python -c "import rag_pipeline; c = rag_pipeline.connect_weaviate(); c.collections.delete('Epub'); c.close()"

python populate.py
python query.py
```

**GPU note.** The default local generator, `granite4.1:8b` via Ollama, wants roughly a
6 GB GPU. No GPU? Skip Ollama and point the pipeline at a cloud generator instead:
set `RAG_LLM_MODEL=gemini/gemini-2.5-flash` and put your own `GEMINI_API_KEY` in a
local `.env` (copy `.env.example`) — same retrieval pipeline, cloud generation.

## Architecture

```mermaid
flowchart TD
    subgraph ingest["📥 Ingest — populate.py"]
        EP["epub/ — 8 public-domain books<br/>(download_books.sh, Project Gutenberg)"] --> STRIP[Strip Gutenberg boilerplate]
        STRIP --> CHUNK["Chunk 1024 tokens / 200 overlap"]
        CHUNK --> EMB1[["Embed: bge-small-en-v1.5"]]
        EMB1 --> WV[("Weaviate (Docker)<br/>dense vectors + BM25")]
    end

    subgraph queryfunnel["🔍 Query — two-stage retrieval funnel"]
        Q([User question]) --> UI["Gradio UI — query.py"]
        UI --> EMB2[["Embed query: bge-small-en-v1.5"]]
        EMB2 --> HYB["Hybrid search: BM25 + dense<br/>alpha 0.75 → top 40 candidates"]
        WV --> HYB
        HYB --> RR["Cross-encoder rerank:<br/>bge-reranker-v2-m3 → keep top 5"]
        RR --> GEN{Generator}
        GEN -->|"local (GPU)"| OLL["granite4.1:8b via Ollama<br/>num_ctx 4096, temp 0"]
        GEN -->|"API (zero-GPU)"| GMN["gemini/gemini-2.5-flash<br/>via LiteLLM (pinned id)"]
        OLL --> ANS([Grounded answer])
        GMN --> ANS
    end

    subgraph evalloop["📏 Eval harness — every change is measured"]
        GOLD["golden_qa.json<br/>100 Q / 8 books"] --> EV["evaluate.py → RAGAS<br/>(judge: pinned gemini/gemini-2.5-flash)"]
        EV --> RES["RESULTS.md timeline<br/>(one row per run)"]
        RES --> DEC{"decide.py gates:<br/>Δcorrectness ≥ +0.02?"}
        DEC -->|adopt| KEEP[New baseline]
        DEC -->|reject / hold| REV[Revert change]
    end

    ANS -.->|answers scored against ground truth| EV
```

## Stack

| Layer | Choice |
|---|---|
| Orchestration | [LlamaIndex](https://www.llamaindex.ai/) |
| Vector store | [Weaviate](https://weaviate.io/) (Docker), hybrid BM25 + dense search, alpha 0.75 |
| Embeddings | `BAAI/bge-small-en-v1.5` (HuggingFace, CPU/GPU auto-detect) |
| Reranker | `BAAI/bge-reranker-v2-m3` (568M params, ~2.2 GB download) — retrieves 40 candidates, reranks to the top 5 |
| Generator | `granite4.1:8b` via [Ollama](https://ollama.com/), `num_ctx=4096` — swap via `RAG_LLM_MODEL` |
| Evaluation | [RAGAS](https://docs.ragas.io/), judge `gemini/gemini-2.5-flash` (pinned) |
| UI | [Gradio](https://www.gradio.app/) |

## Engineering highlights

- **100-question golden set** over 8 public-domain books (`eval/golden_qa.json`),
  size-weighted across the corpus and tagged by type/difficulty, adversarially
  verified against the source texts.
- **One variable at a time.** Every retrieval or generation change is run as its own
  experiment and logged as a row in [`eval/RESULTS.md`](eval/RESULTS.md) — the full
  timeline of what was tried, what moved, and what was kept or reverted.
- **`decide.py` adoption gates**, not eyeballed deltas: the target metric is
  `answer_correctness` (adopt at Δ ≥ +0.02), guarded by `context_recall` and
  `context_precision` (reject on a regression past −0.02). One target, explicit
  guardrails, never a blended composite score.
- **The judge-pinning war story.** The eval judge was originally configured as
  `gemini/gemini-flash` + a rolling alias suffix. That alias silently resolved to a
  newer, ~5× pricier model mid-project — a live pricing trap, and a reproducibility
  hazard since a moving alias can drift the judge without warning. Every model id in
  this repo — generator and judge alike — is now pinned to an exact version for
  exactly that reason.
- See [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) for the full eval methodology, and
  [`docs/rag-tuning-runbook.md`](docs/rag-tuning-runbook.md) for the general (project-agnostic)
  tuning loop this repo follows.

## Results

The pipeline is deterministic (greedy generation + temperature-0 judge), so these
numbers reproduce exactly on the same golden set and judge.

| Config | answer_correctness | Judge |
|---|---|---|
| granite4.1:8b @ 4096 (shipped default) | **0.6115** | gemini/gemini-2.5-flash (pinned) |
| same pipeline, earlier judge | 0.6160 | gemini-flash‑latest (alias — see caveat) |
| gemini-flash as generator (best measured) | 0.6297 | same alias; generator=judge → treat with caution |

With the two disclosures: the judge alias resolved to a different model mid-project
(hence the re-baseline), and the 0.6297 row's generator and judge were the same model
family.

<sub>The alias above uses a non-breaking hyphen before the word "latest", not a plain
ASCII one, kept legible while rendering visibly distinct from a literal alias id.</sub>

## Knobs reference

Core pipeline knobs (`rag_pipeline.py`, env-overridable, no code changes needed):

| Knob | Env var | Default | UI honors it? |
|---|---|---|---|
| Generator | `RAG_LLM_MODEL` | `granite4.1:8b` | Yes — "LLM model" dropdown. A name with `/` routes through LiteLLM instead of Ollama |
| Context clip | `RAG_NUM_CTX` | `4096` | No dedicated control — applied on the Ollama path for both the UI and `evaluate.py`; `0` restores the model's native window |
| Thinking | `RAG_LLM_THINKING` | `false` | Yes — "Enable thinking" checkbox (the env var only sets its default); silently dropped on the LiteLLM path |
| Temperature | — | `0.0`, pinned | No — always greedy, not exposed anywhere |
| Embedder | `RAG_EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | No dedicated control — read once at process start, shared by ingestion and query; changing it requires re-ingesting under the same setting |
| Retrieval pool | `RAG_TOP_K` | `40` | Yes — "Similarity Top K" slider; the env var sets the slider's default (no floor) |
| Rerank keep | `RAG_RERANK_TOP_N` | `5` | Yes, at launch — the reranker is built once per server start with this value |
| Reranker | `RAG_RERANK_MODEL` | `BAAI/bge-reranker-v2-m3` | No dedicated control — read once at launch, shared by the UI and `evaluate.py` |
| Hybrid alpha | `RAG_ALPHA` | `0.75` | Partially — the "Alpha" slider is a live per-query UI control (default `0.75`, hardcoded, not read from this env var); `evaluate.py` reads the env var directly |
| Multi-query expansion | `RAG_MULTI_QUERY` | `1` (off) | No — eval-only; the UI never enables query fusion |
| Concise prompt | `RAG_CONCISE` | `false` | No dedicated control — read once at import, applies to both the UI and `evaluate.py` equally |

Eval-only knobs (`evaluate.py`):

- `RAG_JUDGE_MODEL` — judge LLM. A plain name is a local Ollama model; a
  `provider/model` name (e.g. `gemini/gemini-2.5-flash`) routes through LiteLLM.
  Comma-separate to sweep several judges in one run. Local small models can't reliably
  score `faithfulness`/`context_recall` — use an API judge for full metrics.
- `RAG_JUDGE_WORKERS` — judge concurrency (default `4`, right for a local Ollama
  judge). For a cloud judge, `RAG_JUDGE_WORKERS=100` is dramatically faster with no
  extra errors.
- `RAG_RUN_LABEL` — tag the run with what changed (shown in the `eval/RESULTS.md` timeline).
- `RAG_EVAL_RERANK=false` — A/B the pipeline without the reranker.

Ingestion knobs (`populate.py`; re-ingest after deleting the `Epub` collection to apply):

- `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` — chunker settings (default `1024` / `200`).
- `RAG_CHAPTER_AWARE=true` — parse each EPUB into per-chapter documents instead of one
  document per book; chapters become chunk boundaries and carry book/chapter metadata.
- `RAG_EMBED_METADATA=true` — (requires `RAG_CHAPTER_AWARE`) prepend a
  `[Book: … — Chapter: …]` header into every chunk's text.

> None of chunk size 512, chapter-aware boundaries, or metadata-in-text improved
> `context_precision` past the adoption threshold on this corpus/judge, so the defaults
> stay `1024`/`200` with the legacy (whole-book) reader. The flags above are available,
> default-off, and tested. See `eval/RESULTS.md`.

API keys go in a local `.env` (gitignored; copy `.env.example`):

```
GEMINI_API_KEY=your_key_here
RAG_JUDGE_MODEL=gemini/gemini-2.5-flash
```

## Notes

- A conda env works as well as a venv (`conda create -n rag-epub python=3.11 && pip
  install -r requirements.txt`). `weaviate-client` is pinned exactly to `4.18.3` to
  match the vector-store adapter pin (`llama-index-vector-stores-weaviate==1.3.1`) — a
  looser range resolves to an incompatible pair.
- Embeddings and the reranker run on CPU by default and auto-switch to CUDA if a
  compatible GPU + torch build is available; both models are small enough that CPU is
  fine. The Ollama generator uses its own GPU runtime, separate from torch.
  `gemini/*` generators run entirely on the API side (no local GPU needed).
- Weaviate data persists in `./weaviate_data_rag_epub` (gitignored); delete the `Epub`
  collection (see Quickstart) rather than the directory to re-ingest cleanly.
- If running Docker via `sudo`, start Weaviate with `sudo docker compose up -d`.
- `python -m pytest tests/ -q` is the CI gate (`.github/workflows/tests.yml`, green on
  every push/PR) and runs fully on fakes — no Weaviate/Ollama/GPU/API key needed. Two
  tests can fail in an *unpinned* local environment (`AttributeError: 'Ollama' object
  has no attribute 'thinking'`) — that's env skew, not a code bug: install
  `llama-index-llms-ollama>=0.3` to match what CI installs.

## License

MIT — see [LICENSE](LICENSE).
