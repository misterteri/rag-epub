# RAG Tuning Runbook (portable)

> A **reusable map** for improving *any* RAG system. Pure logic — no project specifics.
> Copy it onto a new build and follow the loop. For *this* project's current position and
> next lever see the `## Results` section in the top-level `README.md`; for the full
> experiment history see `eval/RESULTS.md`.

## The core idea

RAG is not one algorithm — it's a **pipeline of stages, each with a knob**. There's no
universal setting; the right knob depends on which stage is *broken*, which you learn by
*measuring*, not guessing. So tuning is a loop: measure → find the broken stage → pull its
highest-ROI unpulled lever → re-measure → keep or revert.

## The universal tuning loop

```mermaid
flowchart TD
    A([Any RAG system]) --> B[["0 · Build eval FIRST — golden Q&A set + metric harness.<br/>Capture a baseline. Tune NOTHING before this exists."]]
    B --> C{"Which STAGE is broken?<br/>Read metrics in causal order, not by lowest number."}
    C -->|"recall low"| R1["retrieval — right answer isn't even retrieved (the ceiling)"]
    C -->|"precision low"| R2["retrieval — right chunk is buried in noise"]
    C -->|"faithfulness low, retrieval OK"| G1["generation — model ignores its context"]
    C -->|"answer-relevancy low, rest OK"| G2["generation — prompt / format"]
    R1 --> D
    R2 --> D
    G1 --> D
    G2 --> D
    D{{"Pick the highest-ROI UNPULLED lever in that stage.<br/>Tie-break: free query-time knobs before re-ingest knobs."}}
    D --> E{"What kind of knob is it?"}
    E -->|"a number on a line"| K1["ternary-bracket: low / mid / high.<br/>It's a peak, not a slope — NOT binary search."]
    E -->|"a set of models"| K2["prior-ranked shortlist → eval picks the winner"]
    E -->|"on / off"| K3["straight A/B"]
    K1 --> F
    K2 --> F
    K3 --> F
    F[["Change ONE variable → re-run eval (same judge, same set)"]]
    F --> G{"target metric UP and<br/>guardrail metrics not DOWN?"}
    G -->|yes| H["keep as new baseline"]
    G -->|no| I["revert + log why"]
    H --> J{"metric on plateau / stage healthy?"}
    I --> J
    J -->|"no"| C
    J -->|"yes, but a big upstream change was made"| L["loop back — re-open downstream knobs<br/>(a new embedder moves the chunk-size optimum)"]
    L --> C
    J -->|"yes"| DONE([ship])
```

## First: assess your inputs

Every stage choice below is driven by these five inputs. Assess them before tuning anything.

1. **Query type** — factoid lookup? multi-hop (combine facts across chunks)? whole-corpus summarization?
2. **Corpus** — how big, how diverse? One short doc or 10,000 documents?
3. **Latency budget** — interactive (seconds) or batch (who cares)?
4. **Accuracy bar** — "good enough" demo vs must-be-faithful?
5. **Hardware** — what fits in your VRAM?

## The stage-by-stage decision tree

Where the loop says *pull the highest-ROI lever*, this says **which branch to pick per stage**,
given your inputs.

```mermaid
flowchart TD
    Start([New RAG task]) --> Inputs{{"Assess inputs: query type, corpus size,
    latency budget, accuracy bar, hardware"}}
    Inputs --> S1

    S1{"1. CHUNKING"} -->|"short / clean docs"| S1a["fixed-size + small overlap (~512 tok)"]
    S1 -->|"dense / structured"| S1b["semantic / structure-aware split + metadata"]
    S1a --> S1E
    S1b --> S1E

    S1E{"2. EMBEDDING MODEL"} -->|"general English, tight VRAM"| S1Ea["small general encoder (bge-small / bge-large)"]
    S1E -->|"multilingual / long chunks"| S1Eb["long-context encoder (BGE-M3 / Qwen3-Embedding)"]
    S1E -->|"max retrieval quality"| S1Ec["top-MTEB encoder, size permitting"]
    S1Ea --> S2
    S1Eb --> S2
    S1Ec --> S2

    S2{"3. RETRIEVAL MODE (alpha)"} -->|"exact terms: names, codes"| S2a["lean BM25 (alpha to 0)"]
    S2 -->|"paraphrase / concepts"| S2b["lean dense (alpha to 1)"]
    S2 -->|"mixed / unsure"| S2c["hybrid (alpha ~0.5)"]
    S2a --> S3
    S2b --> S3
    S2c --> S3

    S3{"4. RERANK?"} -->|"accuracy matters, latency ok"| S3a["retrieve big K ~20 then cross-encoder"]
    S3 -->|"tight latency / tiny corpus"| S3b["skip — retrieve small K ~5"]
    S3a --> S4top["feed top ~5 to LLM"]
    S3b --> S4top
    S4top --> S4

    S4{"5. SYNTHESIS MODE"} -->|"chunks fit in context"| S4a["compact — 1 LLM call"]
    S4 -->|"many chunks, broad synthesis"| S4b["tree_summarize — N calls"]
    S4 -->|"needs iterative correction"| S4c["refine"]
    S4a --> S5
    S4b --> S5
    S4c --> S5

    S5{"6. LLM: two dials"} -->|"extractive Q&A"| S5a["capable model, reasoning OFF — fast path"]
    S5 -->|"multi-hop / numeric"| S5b["reasoning ON"]
    S5 -->|"answers wrong"| S5c["bump model SIZE, not reasoning"]
    S5a --> Eval
    S5b --> Eval
    S5c --> Eval

    Eval[["7. EVALUATION: golden Q&A + metric harness"]] --> Decision{"Metrics improved?"}
    Decision -->|"yes"| Keep["keep the change"]
    Decision -->|"no"| Revert["revert — tune next stage"]
    Keep --> Done([Ship / iterate next stage])
    Revert --> Inputs
```

### Stage notes (the *why* behind each branch)

**1. Chunking.** Smaller chunks (~512 tokens) retrieve more precisely; oversized chunks
dilute relevance. Structure-aware splitting + metadata (title/chapter) helps when documents
have meaningful structure. *Caveat: the optimum is a peak — too small fragments context under
a reranker funnel — and it moves when the embedder changes. Watch the embedder's max context;
chunks longer than it get silently truncated.*

**2. Embedding model.** The bi-encoder that turns chunks and queries into vectors — it sets the
ceiling on dense retrieval quality, so it's a high-ROI lever (rung #2 on the ladder) even though
in data-flow terms it's an early stage. Pick by language + hardware: a small general encoder
(bge-small/large) for English on tight VRAM; a long-context multilingual encoder (BGE-M3,
Qwen3-Embedding) when chunks are long or non-English; a top-MTEB model when quality outranks
cost. *Match the embedder's max context to your chunk size — a 512-token encoder silently
truncates 1024-token chunks. Changing the embedder is a re-ingest and moves the chunk-size optimum.*

**3. Retrieval mode (the `alpha` knob).** Hybrid fuses dense (semantic) and sparse (BM25
keyword) retrieval. `alpha→0` favors keyword (exact terms, names, codes); `alpha→1` favors
vector (paraphrase, concepts). When unsure, `~0.5`.

**4. Rerank.** A cross-encoder re-scores candidates by reading query+chunk *together* (more
accurate than the bi-encoder used for retrieval). The pattern: retrieve a wide net (~20),
rerank, feed only the top ~5 to the LLM. Often the single biggest, easiest win. Costs latency,
so skip it for tiny corpora / tight budgets.

**5. Synthesis mode.** How retrieved chunks get through the LLM:
- `compact` — stuff as many chunks as fit into **one** prompt → 1 LLM call. Best when chunks fit.
- `tree_summarize` — summarize chunks in groups, then merge recursively → **N** calls. Good
  for broad synthesis over many chunks, but slow.
- `refine` — answer from chunk 1, then iteratively revise with each subsequent chunk.

**6. LLM — two independent dials.** *Capability* (model size/quality) and *reasoning mode*
(chain-of-thought on/off) are separate. Answer synthesis is mostly extractive, so reasoning
adds large latency and tends to drift the model off the retrieved context. Default reasoning
**off**; turn it **on** only for multi-hop/numeric queries. If answers are *wrong*, that's a
capability problem — bump model **size**, not reasoning.

**7. Evaluation — the loop, not a final stage.** A golden Q&A set + metric harness gives a
number, so every change above is *measured, not guessed*. Build it first; re-run it after each
change; keep only changes that improve the metrics on your actual corpus.

## Metric → stage decoder

Metrics form a **causal chain**; fix the most *upstream* broken one, not the lowest number.

```
recall  →  precision  →  faithfulness  →  answer_relevancy
 (is the     (is it near     (did the LLM      (did it answer
  answer      the top,        stick to the      the question?)
  retrieved?) uncluttered?)   context?)
 └──────── retrieval ───────┘ └─────── generation ────────┘
```

- **recall low** → retrieval: the answer isn't in the retrieved set. This is the ceiling —
  nothing downstream can fix it. Widen/repair retrieval first.
- **precision low, recall OK** → retrieval: right chunk is buried. Improve ranking.
- **faithfulness low, retrieval OK** → generation: weak model / bad prompt / ignoring context.
- **answer_relevancy low, rest OK** → generation: prompt or output format.

## The lever ladder (which knob next, by ROI)

| # | Lever | Stage | Re-ingest? | Knob type → tactic |
|---|-------|-------|-----------|--------------------|
| 0 | **Eval harness + golden set** | — | — | prerequisite, not optional |
| 1 | **Data / parsing quality** (clean text in) | ingest | yes | fix — garbage in caps everything |
| 2 | **Embedding model** | retrieval | yes | shortlist |
| 3 | **Hybrid BM25 + dense** (`alpha`) | retrieval | no | numeric → bracket |
| 4 | **Reranker** (add, then upgrade model) | retrieval | no | bool / shortlist |
| 5 | **top_k / retrieve-then-rerank width** | retrieval | no | numeric → bracket |
| 6 | **Chunk size / overlap** | ingest | yes | numeric → bracket |
| 7 | **Generator model** | generation | no | shortlist |
| 8 | **Prompt / grounding** | generation | no | iterate |
| 9 | **Synthesis mode** (compact / tree_summarize / refine) | generation | no | pick by whether chunks fit; usually minor |
| 10 | **Query transforms** (multi-query / HyDE / step-back / rewrite) | pre-retrieval | no | +1 LLM call/query; can *hurt* faithfulness — see note |

*Order is by raw ROI. Among comparable-ROI levers, pull the no-re-ingest ones first — they
cost one eval run; re-ingest levers cost a full re-embed of the corpus.*

> **Query-transform note.** Multi-query/HyDE add one LLM call *per query, forever* (not a
> one-time cost like a model swap) and apply to *every* question, not just the broken ones.
> They mostly lift **recall**, but broadening the retrieved set can **dilute grounding and
> hurt faithfulness** — so watch that guardrail. The number of expansions (paraphrases in
> multi-query) is a numeric knob with an inverted-U — ternary-bracket it, don't assume more
> is better. On a weak/small local generator the expansions are unreliable; route the
> generation step through a stronger model if you can.

## The six laws (the transferable discipline)

1. **Measure before you touch.** No baseline eval = no tuning. It gates everything.
2. **Fix the most *upstream broken* stage, not the lowest number.** Metrics are a causal chain.
3. **One variable per experiment. Keep only on measured improvement**, guardrails intact.
4. **Numbers get ternary-bracketed; models get a prior-ranked shortlist.** RAG optima are
   unimodal *peaks*, so binary search doesn't apply — bracket low / mid / high instead.
5. **Loop back after big upstream changes.** A better embedder moves the chunk-size optimum;
   a wider retrieve changes ideal top_k. Re-open what a big change disturbed.
6. **Optimize the goal, not a proxy — and threshold to noise.** Make your *primary* metric the
   one closest to user value (for QA that's answer quality: groundedness/faithfulness + answer
   relevance, ideally an answer-vs-truth correctness check), not a convenient upstream proxy like
   retrieval precision — optimizing a proxy invites Goodhart (the number climbs while real quality
   stalls). Use **one target + per-metric guardrails, never a single composite score** (a blend
   hides tradeoffs). Set the "improved enough" bar **per metric, calibrated to that metric's noise**:
   deterministic metrics count any real gain; stochastic (LLM-judged) metrics must clear their
   empirical noise floor (re-run to estimate it), and small eval sets (tens of questions) are
   underpowered — report a confidence interval, don't trust a single point delta.

## When a metric plateaus — diagnose before you spend

If a metric stalls across several levers, don't reach for a bigger/more-expensive model on a
hunch. Find out *why* it's stuck first — it's cheap and it tells you which lever (or whether to
stop):

1. **Per-question breakdown.** Dump the metric per question, not just the mean. Is the average
   dragged down by a **few zero-scorers** (possibly a measurement ceiling — the golden set / judge,
   not retrieval → maybe stop) or is it **uniformly mediocre** (real headroom → keep going)? A
   spread of scores means there's room; a wall of 1.0s plus a few 0.0s means the "wall" is grading.
2. **Inspect a concrete failure.** For a zero-scoring question, look at *what actually got retrieved*.
   Two very different diagnoses:
   - the answer chunk is **absent from the candidate pool** → a **retrieval/matching** problem
     (embedder, query transforms) — a reranker can't rank what was never retrieved;
   - the answer chunk is **retrieved but ranked out of the top-k** → a **reranker** problem.
3. **Name the failure mode.** e.g. a question↔passage **vocabulary gap** (question and answer
   share almost no words, so BM25 and dense both miss it) points at query transforms / a stronger
   embedder — *not* the reranker. The failure mode names the lever, so you stop guessing.

This turns "throw models at it" into "fix the thing that's actually broken."

## How to record runs

Keep an **append-only results table** (one row per one-variable experiment: date, label,
judge, metrics, keep/discard verdict). A table — not a tree — is the right shape for a log:
it's chronological, holds numbers, and appends cleanly. The tree above is the *map* (what to
try next); the table is the *ledger* (what was tried and what it scored). Keep them separate.
