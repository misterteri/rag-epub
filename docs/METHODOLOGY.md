# Methodology

How this project tunes a RAG pipeline: measure first, change one thing at a time, and
let a fixed decision rule — not a feeling — decide what survives. This document is the
curated telling of that process; the full run-by-run log lives in
[`eval/RESULTS.md`](../eval/RESULTS.md).

## 1. Why an eval harness first

Tuning a retrieval pipeline by eyeballing a handful of answers is guessing with extra
steps — a change that "feels" better can easily be a regression on the questions you
didn't happen to read. Before touching rerankers, chunk sizes, or generators, we built
a 100-question golden set spanning 8 public-domain books, size-weighted across the
corpus and split 42/43/15 across easy/medium/hard difficulty. Each question has a
ground-truth answer and was adversarially verified — re-answered independently against
the source text — before being trusted as a scoring reference.

Every experiment runs the same 100 questions through [RAGAS](https://docs.ragas.io/)
and gets scored on five metrics: faithfulness, answer relevancy, context precision,
context recall, and answer correctness. With a greedy generator and a temperature-0
judge, the whole pipeline is deterministic — the same config produces bit-identical
scores on every re-run. That determinism turned out to matter more than expected: it
meant re-running an experiment to "confirm" a result measures nothing, and pushed the
project toward bootstrap resampling instead (see §3) for the question that actually
carries uncertainty — would this hold on *other* questions, not this exact 100.

## 2. One variable at a time

Every change — reranker, chunk size, embedder, generator, prompt — is run as its own
experiment against the current baseline, with everything else held fixed, and logged as
a row in `eval/RESULTS.md` whether it won or lost. The clearest example is the reranker
upgrade: swapping in a stronger cross-encoder (`bge-reranker-v2-m3` for a lightweight
MiniLM model) moved context precision from 0.6645 to 0.6836 — **+0.019** — on its own.
Widening the retrieval pool it reranks from top_k=20 to top_k=40 added another **+0.016**
(0.6836 → 0.6995) *(measured on the then-current 40-question set; the later 100-question
era re-baselined precision at 0.6550 — see the era boundary in `eval/RESULTS.md`)*, with
every guardrail metric moving up alongside it. Because each step was isolated, we could
attribute the combined **+0.035** gain to two specific, independently-confirmed causes
rather than a single conflated "retrieval got better" result.

The log is equally full of changes that didn't survive contact with the golden set, and
those are kept in the record rather than quietly dropped. Shrinking the chunk size to
512 tokens looked like it should help precision — it fragmented context instead, and
every guardrail regressed. Chunking on chapter boundaries came out flat. Reducing the
reranker's kept chunks from 5 down to 4 or 3, on the hypothesis that the lowest-ranked
chunk was a pure distractor, regressed both recall and answer correctness monotonically
— the hypothesis was simply wrong; the fifth chunk carried real signal. And bigger
wasn't automatically better on the generator side either: a newer, larger local model
(`qwen3.5:9b`) was **rejected** outright, with answer correctness dropping 0.033 against
the smaller incumbent despite a slight relevancy gain. Query expansion (multi-query)
raised precision at some settings but hurt faithfulness at every one we tried, for a net
loss. None of these were wasted work — each one closed off a lever and pointed at the
next one to try. The local-generator search did eventually close: a later local model,
`granite4.1:8b`, cleared the adoption gate where `qwen3.5:9b` hadn't — answer correctness
0.5712 → 0.6160 (+0.045), confirmed over three deterministic runs — and now ships as the
default generator.

## 3. Adoption gates

Early on, results were combined into a single trust-weighted composite score. That
approach broke down: it let gains in retrieval-proxy metrics (context precision,
context recall) buy back a real regression in answer quality, which is exactly the kind
of tradeoff a good decision rule should surface, not hide. It was replaced with a
one-target-plus-guardrails rule, implemented in `decide.py` and run after every
experiment.

The target metric is `answer_correctness` — the only metric checked against ground
truth rather than judged in the abstract, and the one metric independently validated
against human ratings (Cohen's kappa 0.86, the highest agreement of the five). A change
is adopted only if answer correctness rises by at least +0.02; nothing else can earn an
adoption on its own. Two metrics act as guardrails — `context_recall` and
`context_precision` — and a regression past −0.02 in either is an automatic reject even
if correctness improved. The remaining two metrics, faithfulness and answer relevancy,
are reported as directional context but never gate a decision, for reasons covered in
§5. The result is four possible verdicts per experiment: **ADOPT**, **DECLINE**
(correctness didn't improve), **REJECT** (a guardrail broke), or **BOOTSTRAP** (a small
positive correctness delta too close to call from a single point estimate, resolved by
paired-resampling the per-question scores rather than by re-running the same
deterministic questions again).

## 4. The judge-pinning war story

For a stretch of the project, the eval judge was configured with a rolling alias rather
than a pinned model id — the kind of shorthand that silently tracks whatever a provider
currently calls "the flash model." It turned out to have quietly resolved to a newer,
substantially different model mid-project: roughly 5× the per-run cost (input tokens 5×,
output 3.6×) of the model we thought we were running. That's a real budget problem on its
own, but the sharper issue was reproducibility — a moving alias means the judge itself
can drift out from under an eval without any code change or log entry to explain why
numbers moved.

We re-judged an already-scored baseline — same deterministic answers, so any delta was
purely the judge — against a pinned, older, cheaper model in the same family. The target
metric held: answer correctness moved by −0.0045, within noise, so every prior adoption
decision built on it stayed valid. Two of the less-trusted generation metrics moved
substantially more (faithfulness by +0.153, answer relevancy by −0.048), which is a
separate lesson in its own right (§5). The concrete fix: every model id in this project —
generator and judge alike — is now a pinned, exact version string. The lesson generalizes
past this one incident: a rolling alias is a live pricing and reproducibility hazard, and
any change to the judge's identity should be treated as a new comparability era with a
fresh baseline, not a transparent swap.

## 5. Metric honesty

Not every metric in the harness deserves equal trust, and pretending otherwise produces
confident-sounding conclusions that don't hold up. Faithfulness is the clearest example:
re-scoring the same deterministic answers under three different judge models produced a
spread of roughly 0.16 in faithfulness alone, with the other judgment-heavy metrics
moving less. That's not sampling noise from the generator — the answers were identical
byte-for-byte — it's disagreement in how a judge model interprets "is this claim
grounded in the context." Faithfulness is reported throughout this project's history,
but it is never allowed to gate an adoption decision, and any faithfulness swing on its
own is treated as a hint rather than a finding.

The project's best-ever measured answer-correctness score came from swapping the
generator for a hosted model in the same family as the eval judge. That result is real
and is logged, but it comes with an explicit caveat attached every time it's cited: when
the generator and the judge are close relatives, a self-preference effect — the judge
rating its own family's phrasing more favorably — is a plausible confound, and the gain
should be read with that discount in mind rather than as a clean win. In the same spirit,
the project's hosted demo (a zero-GPU deployment for anyone who wants to try the system
without local setup) does not run the reranker this methodology validated — the
evaluated 568M-parameter cross-encoder is too slow on a shared CPU tier, so the hosted
version swaps in a smaller, faster reranker and says so plainly rather than implying the
demo reproduces the measured numbers. Measuring honestly means disclosing exactly where
a shipped surface diverges from the configuration the eval harness actually validated.

## 6. Release discipline

This project's development history — every experiment, including the ones that failed —
lives in a private working repository that stays the full archive. The version made
public is a curated export, not a visibility flip on the same repository: pruning
internal working notes after the fact would still leave them reachable in git history,
since GitHub keeps commits accessible by hash even after a branch is deleted or a file is
removed. Instead, a scrub-gated export script builds a fresh history from an explicit
include list, and a set of gate checks — grepping for machine-local paths, stale figures,
and other leftovers of the private notebook — must pass clean before that export is
allowed to become the public repository. This is the same private-source-of-truth,
curated-export pattern used by large engineering orgs for open-sourcing internal work,
applied at a much smaller scale.

The public repository is the only thing the hosted demo deploys from — never the private
one directly — so anything that reaches the live Space has already passed the export
gates. Publishing was also kept behavior-frozen: no pipeline behavior changed as part of
preparing the public release, with one disclosed exception (aligning the UI's default
controls to the already-evaluated configuration), so the numbers in this document and in
`eval/RESULTS.md` continue to describe exactly what the shipped defaults do.
