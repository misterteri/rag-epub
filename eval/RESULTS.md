# Eval Results Timeline

Append-only log of every `evaluate.py` run (newest at the bottom). Tag a run with
what changed via `RAG_RUN_LABEL="..."`. Higher is better for all metrics.

| date | label | judge | faithfulness | answer_relevancy | context_precision | context_recall | answer_correctness |
|---|---|---|---|---|---|---|---|
| 2026-06-29 | baseline: hybrid, raw corpus 15ch | qwen2.5:3b-instruct | nan | 0.4039 | 0.9792 | nan |
| 2026-06-29 | baseline: hybrid, raw corpus 15ch | qwen2.5:7b-instruct | nan | 0.5623 | 0.9510 | nan |
| 2026-06-29 | baseline: hybrid, raw corpus 15ch | gemini/gemini-flash-latest | 0.3363 | 0.6886 | 0.8000 | 1.0000 |
| 2026-06-29 | strip gutenberg boilerplate 11ch | gemini/gemini-flash-latest | 0.3908 | 0.7782 | 0.7958 | 1.0000 |
| 2026-06-29 | strip boilerplate 11ch (judge=pro) | gemini/gemini-pro-latest | 0.2616 | 0.8073 | 0.8278 | 1.0000 |
| 2026-06-29 | 8-book corpus 1671ch, 16q golden set | gemini/gemini-flash-latest | 0.1945 | 0.7650 | 0.5910 | 0.5625 |
| 2026-06-29 | add reranker (retrieve 20, rerank 5) | gemini/gemini-flash-latest | 0.3961 | 0.6361 | 0.5921 | 0.7500 |
| 2026-06-29 | 30q no-reranker | gemini/gemini-flash-latest | 0.2622 | 0.6691 | 0.6007 | 0.6000 |
| 2026-06-29 | 30q + reranker | gemini/gemini-flash-latest | 0.2526 | 0.6603 | 0.6406 | 0.7000 |
| 2026-06-29 | generator qwen2.5:3b (+reranker) | gemini/gemini-flash-latest | 0.6167 | 0.9105 | 0.6406 | 0.7000 |
| 2026-06-29 | generator qwen2.5:7b (+reranker) | gemini/gemini-flash-latest | 0.7014 | 0.9044 | 0.6406 | 0.7000 |
| 2026-06-30 | phase2 baseline: 1024/200, 40q | gemini/gemini-flash-latest | 0.6459 | 0.7968 | 0.6645 | 0.6500 |
| 2026-06-30 | exp1: chunk 512/64, 40q | gemini/gemini-flash-latest | 0.5453 | 0.7628 | 0.6140 | 0.5500 |

> **Exp 1 DECISION: DISCARDED.** chunk 512/64 vs 1024/200 baseline: context_precision 0.6645→0.6140 (−0.05, wanted ≥+0.03); ALL guardrails regressed (faithfulness −0.10, answer_relevancy −0.03, context_recall −0.10). Smaller chunks fragment context badly under the 20→5 reranker funnel. Kept config: **1024/200**.
| 2026-06-30 | exp2a: chapter-bounded, 1024/200, 40q | gemini/gemini-flash-latest | 0.5601 | 0.7990 | 0.6588 | 0.6375 |

> **Exp 2a DECISION: DISCARDED.** chapter-bounded chunking (1024/200) vs baseline: context_precision 0.6645→0.6588 (−0.006, flat; wanted ≥+0.03); faithfulness −0.086 (guardrail breach). Chapter boundaries alone don't help retrieval here. (Note: 2b adds metadata-in-text on top of this; 2b's metadata effect is judged vs 2a, adoption vs baseline.)
| 2026-06-30 | exp2b: chapter-bounded + metadata-in-text, 1024/200, 40q | gemini/gemini-flash-latest | 0.6247 | 0.8499 | 0.6765 | 0.6410 |

> **Exp 2b DECISION: DISCARDED (for adoption); metadata lever is positive but insufficient.**
> - 2b vs 2a (isolates metadata-in-text, one variable): precision +0.018, answer_relevancy +0.051, faithfulness +0.065 — metadata-in-every-chunk clearly helps vs chapter-aware-alone.
> - 2b vs baseline (adoption): context_precision 0.6645→0.6765 (+0.012, below +0.03 bar); faithfulness −0.021 (marginal guardrail breach); answer_relevancy +0.053. Net does not clear the rule.
>
> **PHASE 2 OUTCOME: all three chunking experiments DISCARDED. Kept config = Phase 1 baseline (1024/200, legacy ingestion).** context_precision (~0.66) is NOT chunking-bound on this corpus/judge — smaller chunks hurt, chapter boundaries are flat-to-negative, metadata-in-text helps modestly but only claws back to ~baseline. Next indicated lever: **embeddings (roadmap step 4)**. The chapter-aware + metadata machinery remains available behind RAG_CHAPTER_AWARE/RAG_EMBED_METADATA (default off, tested) for future phases.
| 2026-07-01 | expA: reranker bge-reranker-v2-m3, 40q | gemini/gemini-flash-latest | 0.6128 | 0.8802 | 0.6836 | 0.6625 |
| 2026-07-01 | expA-rerun: reranker bge-reranker-v2-m3 variance, 40q | gemini/gemini-flash-latest | 0.5802 | 0.8530 | 0.6836 | 0.6625 |
| 2026-07-01 | expA-topk40: bge-reranker-v2-m3 + top_k=40, 40q | gemini/gemini-flash-latest | 0.6859 | 0.8848 | 0.6995 | 0.6875 |

> **Exp A DECISION: reranker `bge-reranker-v2-m3` + `top_k=40` ADOPTED — new baseline context_precision 0.6995 (was 0.6645).**
> Clean one-variable path: baseline (L-6, k=20) 0.6645 → expA (bge-reranker-v2-m3, k=20) 0.6836 [**+0.019**, reranker model] → expA-topk40 (k=40) 0.6995 [**+0.016**, wider candidate pool]. Combined **+0.035 clears the +0.03 bar**; recall +0.038, faithfulness +0.040, answer_relevancy +0.088 — every guardrail up, none regressed. The stronger 568M cross-encoder rescues relevant chunks in positions 21–40 that the 33M L-6 never saw (recall rose in lockstep).
> **Variance note (expA vs expA-rerun, identical config):** context_precision/recall were *bit-identical* (0.6836 / 0.6625), but faithfulness swung 0.6128→0.5802 (−0.033) and answer_relevancy 0.8802→0.8530. Retrieval metrics are **deterministic**; faithfulness/answer_relevancy carried ~±0.03 noise from the Ollama generator sampling (temp ~0.8). So expA's apparent faithfulness "breach" was noise, not a real regression. **Fix applied:** the generator now runs greedy (temp=0) via `build_llm`, matching the already-deterministic judge — future faithfulness/answer_relevancy columns are reproducible.
> Defaults flipped in `rag_pipeline.py` (`RERANK_MODEL`, `RETRIEVE_TOP_K`). Cost trade: 568M reranker + retrieve-40 raises per-query latency/VRAM and adds a ~2.2GB model download on fresh setup.
| 2026-07-01 | alpha-sweep: alpha=0.5, 40q | gemini/gemini-flash-latest | 0.6218 | 0.8792 | 0.7026 | 0.6625 |
| 2026-07-01 | alpha-sweep: alpha=0.9, 40q | gemini/gemini-flash-latest | 0.6090 | 0.8661 | 0.6643 | 0.6500 |

> **Alpha-sweep DECISION: no change — keep `alpha=0.75`.** Ternary bracket on the
> deterministic retrieval metrics (adopted config: bge-reranker-v2-m3, top_k=40):
>
> | alpha | precision | recall |
> |---|---|---|
> | 0.5 (BM25-leaning) | 0.7026 | 0.6625 |
> | 0.75 (current) | 0.6995 | 0.6875 |
> | 0.9 (dense-leaning) | 0.6643 | 0.6500 |
>
> alpha=0.9 clearly worse (precision −0.035). alpha=0.5 gives precision +0.003 (far below
> the +0.03 bar) but recall −0.025 — a precision/recall wash, not a win. 0.75 sits near the
> precision plateau *and* at the recall peak, so both flanks trade one metric for the other
> with no net gain. Alpha is not a meaningful lever on this corpus/judge. Next lever:
> **embeddings**. (faithfulness/answer_relevancy now greedy/deterministic, but the 0.75
> reference for them predates the temp=0 fix, so the decision rests on precision/recall,
> which are deterministic across all three.)
| 2026-07-01 | embed: Qwen3-Embedding-0.6B, 40q | gemini/gemini-flash-latest | 0.5599 | 0.8623 | 0.6861 | 0.7000 |
| 2026-07-01 | embed: Qwen3-Embedding-0.6B + query-instruct, 40q | gemini/gemini-flash-latest | 0.5661 | 0.8676 | 0.6936 | 0.6875 |
| 2026-07-01 | embed: BGE-M3, 40q | gemini/gemini-flash-latest | 0.6632 | 0.8251 | 0.6904 | 0.6750 |

> **Embeddings DECISION: DISCARDED — `bge-small-en-v1.5` kept. The embedder is NOT the precision lever on this corpus/judge.**
> Two independent strong, truncation-free embedders both failed to beat the 384-dim bge-small baseline (precision 0.6995):
>
> | embedder | dim / ctx | precision | recall |
> |---|---|---|---|
> | bge-small-en-v1.5 (baseline) | 384 / 512 | **0.6995** | 0.6875 |
> | Qwen3-Embedding-0.6B (no instruction) | 1024 / 32K | 0.6861 | 0.7000 |
> | Qwen3-Embedding-0.6B (+ query instruction) | 1024 / 32K | 0.6936 | 0.6875 |
> | BGE-M3 | 1024 / 8K | 0.6904 | 0.6750 |
>
> Qwen3's query instruction helped as predicted (0.6861→0.6936, confirming it's instruction-aware and was under-used without it) but still fell short. **Interpretation:** with the `bge-reranker-v2-m3` cross-encoder deciding the final top-5, the embedder's job is candidate generation (recall); **precision is reranker-bound**. A stronger/truncation-free embedder nudges recall, not precision — same shape as Phase 2 (chunking not the lever). Index reverted to bge-small. The `RAG_EMBED_QUERY_INSTRUCTION` knob was added + tested and kept for future instruction-aware models. Next precision levers to weigh: **heavier reranker** (zerank-1-small w/ adapter, bge-reranker-v2-gemma) or **query transforms** (HyDE / rewrite).
| 2026-07-01 | multi-query N=4, 40q | gemini/gemini-flash-latest | 0.6083 | 0.9005 | 0.7273 | 0.6875 |
| 2026-07-01 | multi-query N=1, 40q (greedy) | gemini/gemini-flash-latest | 0.6411 | 0.8694 | 0.6995 | 0.6875 |
| 2026-07-01 | multi-query N=6, 40q (greedy) | gemini/gemini-flash-latest | 0.5761 | 0.8502 | 0.7062 | 0.7375 |
| 2026-07-01 | multi-query N=2, 40q (greedy) | gemini/gemini-flash-latest | 0.5698 | 0.8698 | 0.7039 | 0.6875 |

> **Multi-query DECISION: DISCARDED — query expansion doesn't beat the baseline here.** N-curve (greedy, adopted config: bge-small + bge-reranker-v2-m3 + top_k=40 + alpha=0.75):
>
> | N | precision | recall | faithfulness |
> |---|---|---|---|
> | 1 (baseline) | 0.6995 | 0.6875 | 0.6411 |
> | 2 | 0.7039 | 0.6875 | 0.5698 |
> | 4 | 0.7273 | 0.6875 | 0.6083 |
> | 6 | 0.7062 | 0.7375 | 0.5761 |
>
> Precision peaks at N=4 (**+0.028, below the +0.03 bar**) — an inverted-U in N, so more paraphrases won't help. **Faithfulness regresses at every N** (−0.033 to −0.071 vs the clean greedy baseline 0.6411): fusing a broader candidate pool from N sub-queries dilutes the context the generator grounds on. Multi-query trades faithfulness for a sub-threshold precision gain → net loss. The `RAG_MULTI_QUERY` knob is kept (default 1 = off, tested) for future use with a stronger paraphrase generator.
>
> **Also establishes the clean greedy N=1 baseline** (faithfulness **0.6411**, answer_relevancy **0.8694**, precision 0.6995, recall 0.6875) — the reference for all greedy query-side comparisons, replacing the pre-temp0 expA-topk40 generation-metric numbers (which used the old sampling generator). Precision reproduced at exactly 0.6995, confirming the harness + index after the embedder re-ingests.
| 2026-07-01 | validation: baseline + answer_correctness, 40q | gemini/gemini-flash-latest | 0.6411 | 0.8694 | 0.6995 | 0.6875 | 0.6562 |

> **Baseline validation (all 5 metrics).** Reproduces the adopted baseline exactly under greedy
> (precision 0.6995, recall 0.6875, faithfulness 0.6411, answer_relevancy 0.8694 — all bit-identical
> to prior greedy runs), confirming the harness + index. New diagnostic **answer_correctness = 0.6562**
> — notably below answer_relevancy (0.8694): answers address the question but are only ~66% correct vs
> ground truth, the blind spot the other four metrics miss. This row is the current canonical baseline.

---

## ═══ 100-question era begins here ═══
> **Do not compare rows above this line with rows below it.** The golden set grew
> 40 → 100 questions here; absolute metric values shift with the question mix. All future
> runs compare *within* the 100-set era; the row below is the new canonical baseline.
>
> The 100-set is 40 original + 60 new, every question adversarially verified (100/100 PASS: independent
> re-answer against the source book, 0 fixes/rejects). New questions are size-weighted across the 8 books,
> tagged by `type`/`difficulty` (42/43/15 easy/med/hard), and include 15 deliberate retrieval-stress cases
> (vocab-gap + multi-hop) that probe the reranker-bound plateau.

| 2026-07-02 | 100-set baseline: kept config (bge-small + v2-m3 + topk40, greedy) | gemini/gemini-flash-latest | 0.5719 | 0.8316 | 0.6550 | 0.6433 | 0.5727 |

> **All metrics dropped vs the 40-set baseline (faith 0.6411→0.5719, ans_rel 0.8694→0.8316, precision
> 0.6995→0.6550, recall 0.6875→0.6433, ans_corr 0.6562→0.5727) — expected, not a regression:** the old
> set skewed toward famous easy opening facts the system had nearly saturated; the new set is uniformly
> harder and more discriminating, restoring headroom to detect improvements. The largest drops are
> `answer_correctness` and `faithfulness` — the local 3B generator struggles most on the new multi-hop
> questions, a genuine actionable signal the old set couldn't surface. n=100 also tightens the
> generation-metric bootstrap CI (~0.05 vs ~0.08 at n=40).
| 2026-07-02 | 100-set, workers=100 + phoenix trace | gemini/gemini-flash-latest | 0.5716 | 0.8312 | 0.6550 | 0.6433 | 0.5712 |

> **Reproduces the 100-set baseline** (all metrics within judge noise of the workers=4 row;
> retrieval metrics bit-identical) — `RAG_JUDGE_WORKERS` changes only speed, not results.
> **Judge phase 27 min → 1m37s (~16×) at workers=100, zero 429s.** The `max_workers=4` default was
> the bottleneck, not the async wrapper (earlier hypothesis refuted). Use `RAG_JUDGE_WORKERS=100`
> for the Gemini judge.
>
> **Per-type diagnosis (via the new `type` tags; `eval/logs/eval_breakdown_*.md`):** low aggregate
> faithfulness is **retrieval-driven and type-specific**, NOT a blanket generator weakness. Where
> retrieval is good (`factual`: precision/recall 0.74) faithfulness is fine (0.68); it collapses exactly
> where retrieval fails — **multi-hop** (faith 0.32, precision **0.29**, answer spans passages),
> **vocab-gap** (faith 0.29, question↔passage vocab mismatch), **quote-attribution** (recall **0.33**,
> exact quote passage not retrieved). Next lever = **retrieval on the hard types**; this is the
> data-justified case for the deferred **HyDE-via-gemini** (targets vocab-gap directly).
| 2026-07-02 | exp: generator qwen2.5-7b (vs 3b), 100q | gemini/gemini-flash-latest | 0.6321 | 0.8486 | 0.6550 | 0.6433 | 0.5648 |

> **DECISION: HOLD → keep qwen2.5:3b (discard 7B for now).** 3B→7B: **faithfulness +0.060** (0.5716→0.6321,
> the bigger generator grounds better / hallucinates less) and answer_relevancy +0.017, but **answer_correctness
> flat** (−0.006) and retrieval **byte-identical** (0.6550/0.6433 — the generator doesn't touch retrieval, as
> expected). `decide.py`: gates clear (Δcorr −0.006, Δrecall 0.000 both ≥ −0.02) but **ΔS +0.0084 < +0.02 → HOLD**.
> The gain sits entirely in the **least-trusted** metric (faithfulness, κ=0.32); the truth-grounded metric didn't
> move, and 7B costs more VRAM/latency — not a confident win. Default stays `qwen2.5:3b-instruct`. Open question
> for a per-question look: does 7B actually fix the false-abstentions (where 3B refused answers that were in
> context)? The trust-weighted rule correctly refused to adopt on a faithfulness-only gain.
| 2026-07-02 | exp: generator gemini-flash (vs 3b), 100q | gemini/gemini-flash-latest | 0.8895 | 0.7600 | 0.6550 | 0.6433 | 0.6297 |

> **DECISION: ADOPT-by-metric, but KEEP local qwen2.5:3b (design choice).** gemini-flash as the *generator*
> (retrieval byte-identical): **answer_correctness +0.059** (0.5712→0.6297, the trusted metric — a real gain),
> faithfulness +0.318 (**inflated** — generator=judge=gemini-flash self-preference; discount it), answer_relevancy
> −0.071. `decide.py`: ΔS +0.0435, gates clear → ADOPT. **This decisively confirms the generator was the ceiling:**
> the 3B model abstains/garbles on context it *did* retrieve; a strong generator uses the same context far better
> (qwen-7b wasn't a big enough jump; gemini is). We nonetheless **keep qwen2.5:3b-instruct** as the default to
> preserve the local/offline design — a cloud generator means per-query cost, latency, and an API dependency.
> gemini-flash stays reachable via `RAG_LLM_MODEL` for max-quality runs. **Next lever: a stronger *local*
> generator** (one that fits 16GB) to capture the correctness gain without going cloud.
| 2026-07-02 | exp: generator qwen3.5-9b (vs 3b), 100q | gemini/gemini-flash-latest | 0.5719 | 0.8541 | 0.6550 | 0.6433 | 0.5381 |

> **DECISION (2026-07-02): REJECT — keep 3b.** qwen3.5:9b (newer/bigger, local): answer_correctness **0.5712→0.5381 (−0.033)**
> breaches the −0.02 gate; faithfulness flat, answer_relevancy +0.023, retrieval byte-identical. `decide.py` → REJECT.
> Newer/bigger ≠ better here — qwen3.5's answers score lower vs ground truth (more verbose/divergent phrasing) despite
> slightly higher relevancy. Second local generator that fails to beat 3b (7b=HOLD, qwen3.5-9b=REJECT); only cloud
> gemini lifted correctness. (Superseded 2026-07-03: granite4.1:8b — the third local try — clears it; see below.)

> **granite4.1:8b — initially BLOCKED, then UNBLOCKED (2026-07-03).** Reproducibly crashed the Ollama runner at ~q4
> (0.30.10) across 3 attempts. Root cause (via `journalctl`: `ollama.service killed by OOM`): llama-index's default
> `context_window=-1` loads granite at its **native 131072**, whose KV cache spills to the 15GB WSL host and gets
> OOM-killed — not a size/VRAM issue (8B, ~6GB weights). **Fixed by the `RAG_NUM_CTX` knob** (default 4096): granite
> then runs clean at 5.9GB/100% GPU and completed 4 full 100q evals. This is what unblocked the ADOPT below.
| 2026-07-02 | exp: generator granite4.1-8b @ num_ctx=4096 (vs 3b), 100q | gemini/gemini-flash-latest | 0.5401 | 0.8571 | 0.6550 | 0.6433 | 0.6160 |
| 2026-07-02 | exp: generator granite4.1-8b @ num_ctx=4096 (vs 3b), 100q | gemini/gemini-flash-latest | 0.5401 | 0.8571 | 0.6550 | 0.6433 | 0.6160 |
| 2026-07-03 | exp: generator granite4.1-8b @ num_ctx=4096 (vs 3b), 100q | gemini/gemini-flash-latest | 0.5401 | 0.8571 | 0.6550 | 0.6433 | 0.6160 |
| 2026-07-03 | exp: generator granite4.1-8b @ num_ctx=8192 (vs 3b), 100q | gemini/gemini-flash-latest | 0.5870 | 0.8628 | 0.6550 | 0.6433 | 0.5902 |

> **DECISION (2026-07-03): ADOPT granite4.1:8b @ num_ctx=4096 as the default local generator.**
> The first *local* model to beat the qwen2.5:3b baseline on the trusted metric: **answer_correctness
> 0.5712 → 0.6160 (+0.045)**, confirmed over **3 deterministic runs** (greedy gen + temp-0 judge →
> bit-identical), gates clear (Δrecall 0.000), `decide.py` → ADOPT. Retrieval byte-identical (0.6550/
> 0.6433) — the generator was the ceiling, exactly as the gemini-flash A/B predicted; granite captures
> the gain *locally* (5.9GB/100% GPU) with no cloud dependency. **num_ctx=4096 is required AND optimal:**
> granite's native 128K OOMs a 15GB WSL host (KV cache spills to RAM), and a `num_ctx=8192` A/B (row
> above) that let granite see all 5 reranked chunks *dropped* correctness 0.6160 → 0.5902 while raising
> faithfulness — the 5th (lowest-reranked) chunk is a distractor, so **truncating to the top-relevance
> chunks helps**. Tie-break went to correctness (κ=0.86) over faithfulness (κ=0.32) per the trust rule.
> New defaults live in `rag_pipeline.py` (`LLM_MODEL`, `RAG_NUM_CTX=4096`). The baseline row below opens
> the granite era — the next generator/ctx experiment compares against it. qwen2.5:3b reachable via
> `RAG_LLM_MODEL=qwen2.5:3b-instruct`; gemini-flash still available for max-quality runs.
| 2026-07-03 | granite-era baseline: granite4.1:8b @ num_ctx=4096 (kept config) | gemini/gemini-flash-latest | 0.5401 | 0.8571 | 0.6550 | 0.6433 | 0.6160 |
| 2026-07-03 | exp: granite rerank top_n=4 (vs top_n=5), 100q | gemini/gemini-flash-latest | 0.4830 | 0.8455 | 0.6542 | 0.6150 | 0.6015 |
| 2026-07-03 | exp: granite rerank top_n=3 (vs top_n=5), 100q | gemini/gemini-flash-latest | 0.5508 | 0.8600 | 0.6575 | 0.5800 | 0.5873 |

> **DECISION (2026-07-03): REJECT top_n=4 and top_n=3 — keep top_n=5.** Hypothesis (from the
> num_ctx=8192 finding) was that dropping the distractor 5th chunk via `top_n=4` would *raise*
> correctness. **Refuted.** Both regressed, monotonically: answer_correctness 0.6160 → 0.6015 (n=4)
> → 0.5873 (n=3); context_recall 0.6433 → 0.6150 → 0.5800. `decide.py` → REJECT (recall gate
> breached at both; correctness gate breached at n=3). **Why the earlier finding didn't transfer —
> `top_n` and `num_ctx` are different levers:** RAGAS `context_recall` is computed over the
> *retrieved* contexts. The `num_ctx=4096` clip keeps all **5 chunks retrieved** (recall intact,
> 0.6433) and only limits the generator's *token exposure* to the tail of the 5th; cutting `top_n`
> removes the 5th from **retrieval entirely**, so its ground-truth content is lost and recall falls.
> So the 5th chunk is **not a pure distractor** — it carries real signal (dropping it costs recall +
> correctness); it's its *full-length* exposure at 8192 that distracted. The 4096 clip on 5 retrieved
> chunks threads the needle and remains the kept config. (First A/B where the per-question diff tool
> would have pinpointed which questions lost their answer-bearing 5th chunk — dumps were clobbered
> this run under the old filename; `eval_diff.py` + per-run dump persistence land next.)
| 2026-07-03 | exp: judge gemini-flash-lite (vs flash), granite baseline, 100q | gemini/gemini-flash-lite-latest | 0.6978 | 0.8421 | 0.5691 | 0.6500 | 0.5801 |

> **DECISION (2026-07-03): keep gemini-flash as judge — flash-lite is NOT a drop-in.** Re-judged
> the granite-era baseline (generation deterministic → *identical* answers, so every delta is purely
> the judge). flash-lite vs flash: **faithfulness +0.158**, **context_precision −0.086**,
> **answer_correctness −0.036**, answer_relevancy −0.015, context_recall +0.007. The two mechanical
> metrics (recall, relevancy) agree within noise; the three judgment-heavy ones diverge sharply.
> Two blockers: (1) **answer_correctness −0.036 exceeds the +0.02 decision bar** — the judges aren't
> interchangeable for keep/discard verdicts; (2) switching judges **breaks comparability** with the
> whole flash-calibrated 100-set era. And flash-lite is **human-unvalidated** (flash is κ=0.86 on
> correctness), so "different" ≠ "worse or better" — just untrustworthy until validated. flash at
> `RAG_JUDGE_WORKERS=100` already runs ~1.5 min, so no cost pressure forces a switch. Reinforces the
> faithfulness-is-least-trustworthy finding (two Gemini judges disagree 0.16 on it). To revisit:
> human-κ validate flash-lite via `judge_validation.py` first, then re-baseline. Judge stays flash.
| 2026-07-03 | exp: retrieval top_k=60 (vs 40), granite, 100q | gemini/gemini-flash-latest | 0.5368 | 0.8566 | 0.6642 | 0.6733 | 0.6072 |
| 2026-07-03 | exp: retrieval top_k=100 (vs 40), granite, 100q | gemini/gemini-flash-latest | 0.5160 | 0.8554 | 0.6751 | 0.6833 | 0.5981 |

> **DECISION (2026-07-03): keep `top_k=40` — widening the retrieval pool is a Goodhart trap here.**
> Motivated by `retrieval_depth.py`: on a pool of 100, the reranker sourced ≥1 of the final-5 from
> *beyond rank 40* on **67/100** questions — real headroom, so we swept top_k 40→60→100. Result is a
> clean **monotonic split**: retrieval metrics rise (context_recall 0.6433→0.6733→0.6833 **+0.040**,
> precision 0.6550→0.6642→0.6751 **+0.020**) while **answer quality falls** (answer_correctness
> 0.6160→0.6072→**0.5981** −0.018; faithfulness 0.5401→0.5160 −0.024). The wider pool feeds the reranker
> more deep chunks that *look* relevant (recall ↑) but **distract the 8B generator** (correctness ↓) —
> the same distractor pattern as num_ctx=8192. `decide.py` returns CONFIRM (ΔS +0.0063, gates barely
> clear) because its trust-weighted blend lets the recall/precision gains offset the correctness loss —
> **but that contradicts the stated rule "primary = answer quality, not the retrieval proxy."** Decided
> on answer quality → **DECLINE, keep top_k=40.** (Flags a `decide.py` weighting flaw: it can wave
> through a correctness regression on retrieval-proxy gains — a fix-later is to gate/weight correctness
> harder. `retrieval_depth.py` kept as a reusable headroom diagnostic.)
| 2026-07-03 | baseline: granite @ 2.5-flash judge (vs 3.5-flash), 100q | gemini/gemini-2.5-flash | 0.6932 | 0.8087 | 0.6320 | 0.6633 | 0.6115 |

> **JUDGE PINNED (2026-07-03): `gemini-flash-latest` → `gemini/gemini-2.5-flash`. Cost ~5× lower,
> decision metric preserved.** The `-latest` alias had silently resolved to **Gemini 3.5 Flash**
> ($1.50 in / **$9.00 out** per 1M — near Pro pricing), which was burning **~$6–8/run (~$100/day)**.
> `gemini-2.5-flash` is $0.30/$2.50 → **~$1.5/run** (~5×), and being *pinned* ends the moving-alias
> reproducibility hazard (the judge had almost certainly drifted 2.5→3.5 mid-project without us
> noticing — a latent ledger break). **Re-judged the granite baseline** (generation deterministic →
> identical answers, so every delta is purely the judge): **answer_correctness −0.0045** (κ=0.86, the
> metric we decide on — *within noise, preserved*), context_recall +0.020. The generation/precision
> metrics shift more — faithfulness **+0.153**, answer_relevancy −0.048, precision −0.023 — so their
> *absolute* values open a soft new comparability era, but decisions (correctness+recall) carry over
> near-seamlessly. Contrast flash-lite, which moved correctness −0.036 (past the bar) — 2.5-flash is
> the far safer swap. The faithfulness spread across three judges on identical answers (3.5-flash 0.54,
> 2.5-flash 0.69, flash-lite 0.70) again flags faithfulness as least-trustworthy. **This `baseline:
> granite @ 2.5-flash` row is the new incumbent** for 2.5-flash-judged experiments (`decide.py` picks
> it as the non-`exp:` baseline). Set in gitignored `.env`; use a *pinned* version, never `-latest`.
| 2026-07-03 | exp: concise-answer prompt (vs verbose), granite, 100q | gemini/gemini-2.5-flash | 0.6492 | 0.6721 | 0.6339 | 0.6650 | 0.6106 |

> **DECISION (2026-07-03): DECLINE concise-answer prompt (`RAG_CONCISE`) — hypothesis refuted, kept off.**
> The failure triage (`eval_triage.py`) suggested ~¼ of misses were correct-but-verbose answers whose
> extra claims count as false positives under the F1-based answer_correctness — so a terse one-fact
> answer *should* raise correctness. **It didn't:** answer_correctness 0.6115 → 0.6106 (flat), and
> answer_relevancy cratered 0.8087 → 0.6721 (−0.137). `decide.py` (new one-target rule) → DECLINE. The
> `eval_diff` per-question view showed high churn (21 regressed / 16 improved, net ~0), and reading the
> answers revealed the **opposite mechanism**: (1) a one-word answer is brutally exact-match sensitive —
> "Bennett" vs "Bennet", "221" vs "221B" tank to ~0.14 because there are no other correct claims to
> *buffer* a tiny slip (verbosity was a buffer, not a penalty); (2) `tree_summarize` compressing 5 chunks
> into one line sometimes *lost the fact* ("the wheel unmanned" instead of "a dead man lashed to it"); (3)
> RAGAS answer_relevancy reverse-generates questions from the answer, so a terse reply starves it. Real
> lesson: the low "verbose" scores are the metric's **exact-phrasing strictness** (helm≈wheel, Mrs≈Mr),
> which conciseness worsens. `RAG_CONCISE` knob kept (default off, tested). Side-finding: the custom
> `ANSWER_TEMPLATE` was passed as `refine_template`, which `tree_summarize` ignores — the verbose baseline
> is actually LlamaIndex's *default* summary prompt (a latent cleanup, not chased here).
