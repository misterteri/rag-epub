# RAGAS Baseline

First baseline of the retrieval pipeline, captured **before the reranker upgrade**,
so the reranker's lift can be measured against it.

## ⭐ Authoritative baseline — 8-book corpus (2026-06-29)

The original baseline used a single short story (11 chunks) and was unrepresentative:
context_recall was a trivial 1.00 because the answer was always in the top-5. We switched
to a realistic corpus — **8 full-length Gutenberg novels, 1,671 chunks** — with a 16-question
golden set (2 per book). Same gemini-flash judge, hybrid, top_k=5, no reranker:

| Metric | toy (1 book, 11 ch) | **real (8 books, 1671 ch)** |
|---|---|---|
| context_recall | 1.0000 | **0.5625** |
| context_precision | 0.7958 | **0.5910** |
| answer_relevancy | 0.7782 | 0.7650 |
| faithfulness | 0.3908 | **0.1945** |

**What the real corpus reveals (the toy corpus hid all of this):**
- **Retrieval is the bottleneck.** context_recall 0.56 → the right chunks are missing from
  the top-5 ~44% of the time. precision 0.59 → lots of noise.
- **faithfulness 0.19 is downstream of bad retrieval** — the generator is handed wrong
  context, so it can't ground well (garbage in, garbage out).
- **This flips the priority:** on the toy corpus the reranker looked pointless; here it
  (retrieve 20 → rerank 5) directly targets the recall/precision problem. Retrieval work
  (reranker, top_k, chunking, embeddings) is now the high-leverage path.

The single-book numbers below are kept for history only.

## Change 2 — cross-encoder reranker (retrieve 20 → rerank 5)

`build_reranker()` (cross-encoder/ms-marco-MiniLM-L-6-v2) added as a node postprocessor;
retrieval widened to 20 candidates, reranked to the top 5. Same 8-book corpus, gemini-flash:

| Metric | baseline (no rerank) | + reranker | Δ |
|---|---|---|---|
| context_recall | 0.5625 | **0.7500** | +0.19 |
| faithfulness | 0.1945 | **0.3961** | +0.20 (doubled) |
| context_precision | 0.5910 | 0.5921 | ~flat |
| answer_relevancy | 0.7650 | 0.6361 | -0.13 |

The predicted wins *appeared* large here — but the 16-question set was too small to trust
the magnitude (see the 30q confirmation below, which overturns two of these).

## Change 2 confirmed — A/B on a 30-question golden set

Grew the golden set 16 → 30 (3-4 Q/book) and ran the **same 30 questions** both ways
(`RAG_EVAL_RERANK=false` vs default). Same 8-book corpus, gemini-flash judge:

| Metric | no-reranker | + reranker | Δ |
|---|---|---|---|
| context_recall | 0.6000 | **0.7000** | +0.10 |
| context_precision | 0.6007 | **0.6406** | +0.04 |
| faithfulness | 0.2622 | 0.2526 | ~flat |
| answer_relevancy | 0.6691 | 0.6603 | ~flat |

**Corrected conclusions (30q overrules 16q):**
- ✅ **The reranker reliably improves retrieval** — recall +0.10, precision +0.04. Replicated, real.
- ❌ **The 16q "faithfulness doubled" was noise.** On 30q faithfulness is flat (~0.25) with or
  without the reranker.
- ❌ **The 16q answer_relevancy "regression" was noise too.** Flat on 30q. Resolved — not real.
- 🎯 **faithfulness (~0.25) is bottlenecked by the 0.8B generator, not retrieval** — better
  context (higher recall) doesn't lift it. Next lever: a stronger generator.

Lesson: 16 questions was too few to trust deltas; 30 dissolved two spurious findings and
confirmed one. The authoritative reranker result is the 30q A/B above.

## Change 3 — bigger generator (the faithfulness fix)

faithfulness was stuck at ~0.25 regardless of retrieval → generator-bound. Swapped the
generator only (retrieval identical: reranker on, 30q, gemini-flash judge):

| generator | faithfulness | answer_relevancy | precision | recall |
|---|---|---|---|---|
| qwen3.5:0.8b (old) | 0.2526 | 0.6603 | 0.6406 | 0.7000 |
| **qwen2.5:3b-instruct** | **0.6167** | **0.9105** | 0.6406 | 0.7000 |
| qwen2.5:7b-instruct | 0.7014 | 0.9044 | 0.6406 | 0.7000 |

- **Huge win, 100% attributable to the generator** — precision/recall identical across all
  three (retrieval untouched), so the lift is purely generation quality.
- 0.8b → 3b: faithfulness **+0.36**, answer_relevancy **+0.25**.
- 3b → 7b: only +0.08 faithfulness for ~2x cost → diminishing returns.
- **Adopted qwen2.5:3b-instruct as the default** (sweet spot: most of the gain, stays fast).
  `RAG_LLM_MODEL=qwen2.5:7b-instruct` for max quality.

---

## Run config (2026-06-29)

- Pipeline: hybrid retrieval, `alpha=0.75`, `similarity_top_k=5`, **no reranker**, `tree_summarize`.
- Generator LLM: `qwen3.5:0.8b`, thinking **off**.
- Judge embeddings: `nomic-embed-text`. Judge LLM swappable via `RAG_JUDGE_MODEL`.
- Golden set: `eval/golden_qa.json` (4 Q&A over *The Yellow Wallpaper*).
- Command: `python evaluate.py`

## Results by judge (raw corpus, 15 chunks)

| Metric | qwen2.5:3b | qwen2.5:7b | **gemini-flash-latest** |
|---|---|---|---|
| context_recall | `nan` | `nan` | **1.0000** |
| context_precision | 0.9792 | 0.9510 | **0.8000** |
| answer_relevancy | 0.4039 | 0.5623 | **0.6886** |
| faithfulness | `nan` | `nan` | **0.3363** |

Only **gemini-flash-latest** scores all four metrics. (Run via
`RAG_JUDGE_MODEL=gemini/gemini-flash-latest` with `GEMINI_API_KEY` in `.env`.)

## Change 1 — strip Project Gutenberg boilerplate (15 → 11 chunks)

`strip_gutenberg_boilerplate()` in `populate.py` removes the license header/footer
(~half the file) before chunking. Same gemini-flash judge, before vs after:

| Metric | before (15 ch) | after (11 ch) | Δ |
|---|---|---|---|
| context_recall | 1.0000 | 1.0000 | — |
| context_precision | 0.8000 | 0.7958 | ~flat |
| answer_relevancy | 0.6886 | **0.7782** | +0.090 |
| faithfulness | 0.3363 | **0.3908** | +0.055 |

Generation metrics improved (cleaner context → more on-topic, better-grounded answers);
retrieval metrics flat (story chunks already out-ranked the license chunks in the top-5).
**Authoritative baseline is now the "after" column (11 chunks).**

> Caveat: the golden set is only 4 questions, so deltas this size are suggestive, not
> conclusive. Nothing regressed, direction is positive. Grow the set for firmer numbers.

## The NaNs were judge capability, not a RAGAS bug

`faithfulness` and `context_recall` NaN'd on **all samples at both 3B and 7B** local
Ollama judges, even through RAGAS's `fix_output_format` self-repair. Both emit **lists of
structured objects** (`n_l_i_statement_prompt`, `context_recall_classification_prompt`)
that local models don't honor. Switching to an **API judge (gemini-flash-latest) resolved
both** — confirming the limitation was the local judge's structured-output reliability, not
RAGAS or the pipeline.

## What the baseline says

- **Retrieval is strong:** context_recall 1.0 (finds all needed info), precision 0.8.
- **Generation is the bottleneck:** faithfulness **0.34** — the `qwen3.5:0.8b` generator
  drifts from / isn't grounded in the retrieved context (matches the hallucinated answers
  seen during manual testing). The reranker upgrade targets retrieval, which is already
  good here; the bigger lever is a stronger generator and/or better grounding.

## Caveats

- Treat absolute scores as **rough**; the harness's value is *relative* before/after
  comparison. Re-run after each retrieval change and keep only what improves the metrics.
- Tiny golden set (4 questions) — expand it for more stable numbers.
