"""RAGAS evaluation harness for the EPUB RAG pipeline.

Runs the live query engine over a small golden Q&A set, collects each answer plus
its retrieved contexts, and scores faithfulness / answer relevancy / context
precision / context recall with RAGAS.

The deterministic parts (load_golden_set, generate_samples) are unit-tested with
fakes in tests/test_evaluate.py. The live scoring (score/main) needs Ollama as the
judge and is run manually:

    ollama pull nomic-embed-text        # judge embeddings (one-time)
    python evaluate.py

Judge-quality caveat: qwen3.5:0.8b is a weak judge — treat absolute scores as rough
and use them for *relative* before/after comparisons (e.g. baseline vs reranker).
Set JUDGE_MODEL to a larger model for more reliable numbers.
"""

import json
import os
import re
import warnings

from eval_status import StatusWriter
from rag_tracing import setup_tracing

warnings.filterwarnings("ignore")


def _load_dotenv(path: str = ".env") -> None:
    """Load KEY=VALUE lines from a local .env into os.environ (no dependency).
    Existing environment variables win, so an inline `VAR=x python evaluate.py`
    still overrides the file."""
    if not os.path.exists(path):
        return
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key, value = key.strip(), value.strip().strip("'\"")
            if key and key not in os.environ:
                os.environ[key] = value


_load_dotenv()

# RAGAS needs a judge that reliably emits structured JSON. Override the judge without
# editing code via RAG_JUDGE_MODEL. It accepts a comma-separated list to sweep several
# judges in one run (answers are generated once, then scored by each judge).
#   - Plain name  -> local Ollama judge (e.g. "qwen2.5:7b-instruct")
#   - Has a "/"   -> LiteLLM/API judge (e.g. "gemini/gemini-2.5-flash"); the matching
#                    provider key must be in the env (GEMINI_API_KEY for gemini/*).
JUDGE_MODEL = os.environ.get("RAG_JUDGE_MODEL", "qwen2.5:7b-instruct")
JUDGE_EMBED_MODEL = os.environ.get("RAG_JUDGE_EMBED_MODEL", "nomic-embed-text")
GOLDEN_SET_PATH = "eval/golden_qa.json"

# Append-only scoreboard. Tag each run with what changed via RAG_RUN_LABEL so the
# timeline is self-documenting: e.g. RAG_RUN_LABEL="strip boilerplate" python evaluate.py
RESULTS_LOG_PATH = "eval/RESULTS.md"
RUN_LABEL = os.environ.get("RAG_RUN_LABEL", "")

# Snapshot-readable progress (read with `python eval_status.py`); see eval_status.py.
STATUS_PATH = "eval/logs/eval_status.json"
STATUS_EVENTS_PATH = "eval/logs/eval_events.jsonl"
_RESULTS_HEADER = (
    "# Eval Results Timeline\n\n"
    "Append-only log of every `evaluate.py` run (newest at the bottom). Tag a run with\n"
    "what changed via `RAG_RUN_LABEL=\"...\"`. Higher is better for all metrics.\n\n"
    "| date | label | judge | faithfulness | answer_relevancy | context_precision | context_recall | answer_correctness |\n"
    "|---|---|---|---|---|---|---|---|\n"
)

# A single local Ollama serializes requests, so RAGAS's default 16-way concurrency
# makes every job queue past its 180s timeout. Default low for that case; raise via
# RAG_JUDGE_WORKERS for a cloud judge (e.g. Gemini) that can take real concurrency —
# but watch for 429s, and note the wrapper's async path may cap effective parallelism
# regardless (see the judge-throughput caveat in CLAUDE.md). Measure, don't assume.
JUDGE_MAX_WORKERS = int(os.environ.get("RAG_JUDGE_WORKERS", "4"))
JUDGE_TIMEOUT_S = 300

# Reranker on by default; set RAG_EVAL_RERANK=false to A/B the no-reranker pipeline.
USE_RERANKER = os.environ.get("RAG_EVAL_RERANK", "true").lower() in ("1", "true", "yes")


def load_golden_set(path: str) -> list:
    with open(path) as f:
        return json.load(f)


def generate_samples(query_engine, items: list, on_progress=None) -> list:
    """Run the query engine over each golden item, collecting the answer + contexts.

    Prints a flushed per-question progress line ("[ 12/100]  12% ...") so a
    `tail -f` on the log shows live progress through the slow generation phase
    instead of a frozen-looking file. If given, on_progress(i, question) is
    called per item (used to write the snapshot-readable status file).
    """
    samples = []
    total = len(items)
    print(f"generating {total} answers (greedy)...", flush=True)
    for i, item in enumerate(items, 1):
        print(f"  [{i:>3}/{total}] {100 * i // total:>3}%  {item['question'][:60]}", flush=True)
        if on_progress:
            on_progress(i, item["question"])
        response = query_engine.query(item["question"])
        contexts = [n.node.get_content() for n in response.source_nodes]
        samples.append(
            {
                "question": item["question"],
                "answer": str(response),
                "contexts": contexts,
                "ground_truth": item["ground_truth"],
                # Carry the golden-set tags through so scores can be sliced by them.
                "type": item.get("type", "untagged"),
                "difficulty": item.get("difficulty", "untagged"),
            }
        )
    return samples


def aggregate_by(rows: list, key: str, metrics: list) -> dict:
    """Group per-question score rows by rows[key] and mean each metric (NaN skipped).

    Rows missing `key` fall under "untagged". Returns
    {group: {"n": count, metric: mean_or_nan}}.
    """
    import math

    groups: dict = {}
    for row in rows:
        groups.setdefault(row.get(key, "untagged"), []).append(row)
    out = {}
    for group, grows in groups.items():
        agg = {"n": len(grows)}
        for m in metrics:
            vals = [r[m] for r in grows if isinstance(r.get(m), (int, float)) and not math.isnan(r[m])]
            agg[m] = sum(vals) / len(vals) if vals else float("nan")
        out[group] = agg
    return out


def score(samples: list, judge_llm, judge_embeddings) -> dict:
    """Score samples with RAGAS. Returns (means, per_row, metric_cols):
    means = {metric: mean_float}, per_row = one {metric: score} dict per question
    (row order matches `samples`, for tag slicing), metric_cols = metric names.

    Maps our human-friendly sample keys to the RAGAS 0.2 SingleTurn schema
    (user_input / response / retrieved_contexts / reference).
    """
    from ragas import EvaluationDataset
    from ragas import evaluate as ragas_evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (
        answer_correctness,
        answer_relevancy,
        context_precision,
        context_recall,
        faithfulness,
    )
    from ragas.run_config import RunConfig

    dataset = EvaluationDataset.from_list(
        [
            {
                "user_input": s["question"],
                "response": s["answer"],
                "retrieved_contexts": s["contexts"],
                "reference": s["ground_truth"],
            }
            for s in samples
        ]
    )
    result = ragas_evaluate(
        dataset=dataset,
        metrics=[
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
            answer_correctness,  # tracked diagnostic (vs ground truth); not gated
        ],
        llm=LangchainLLMWrapper(judge_llm),
        embeddings=LangchainEmbeddingsWrapper(judge_embeddings),
        run_config=RunConfig(max_workers=JUDGE_MAX_WORKERS, timeout=JUDGE_TIMEOUT_S),
    )

    df = result.to_pandas()
    schema_cols = {"user_input", "response", "retrieved_contexts", "reference"}
    metric_cols = [c for c in df.columns if c not in schema_cols]
    means = {c: float(df[c].mean()) for c in metric_cols}
    per_row = df[metric_cols].to_dict("records")  # one dict of metric->score per question
    return means, per_row, metric_cols


def append_results_log(judge: str, metrics: dict, label: str = RUN_LABEL) -> None:
    """Append one row per run to the RESULTS.md scoreboard (creates header if new)."""
    from datetime import date

    def cell(name):
        v = metrics.get(name)
        return f"{v:.4f}" if isinstance(v, float) else "nan"

    if not os.path.exists(RESULTS_LOG_PATH):
        with open(RESULTS_LOG_PATH, "w") as f:
            f.write(_RESULTS_HEADER)
    row = (
        f"| {date.today().isoformat()} | {label or '-'} | {judge} | "
        f"{cell('faithfulness')} | {cell('answer_relevancy')} | "
        f"{cell('context_precision')} | {cell('context_recall')} | "
        f"{cell('answer_correctness')} |\n"
    )
    with open(RESULTS_LOG_PATH, "a") as f:
        f.write(row)


def format_breakdown(agg: dict, metrics: list, dim: str) -> str:
    """Render aggregate_by output as a markdown table, most-populated group first."""
    header = f"| {dim} | n | " + " | ".join(metrics) + " |\n"
    sep = "|" + "---|" * (len(metrics) + 2) + "\n"
    rows = ""
    for group, agg_row in sorted(agg.items(), key=lambda kv: -kv[1]["n"]):
        cells = " | ".join(
            f"{agg_row[m]:.3f}" if isinstance(agg_row.get(m), float) and agg_row[m] == agg_row[m]
            else "nan"
            for m in metrics
        )
        rows += f"| {group} | {agg_row['n']} | {cells} |\n"
    return header + sep + rows


def write_breakdown(model: str, samples: list, per_row: list, metric_cols: list) -> str:
    """Join per-question scores with the golden-set tags, aggregate by type and
    difficulty, print the tables, and save them under eval/logs/. Returns the path."""
    rows = [
        {**scores, "type": s["type"], "difficulty": s["difficulty"]}
        for s, scores in zip(samples, per_row)
    ]
    by_type = aggregate_by(rows, "type", metric_cols)
    by_diff = aggregate_by(rows, "difficulty", metric_cols)
    type_tbl = format_breakdown(by_type, metric_cols, "type")
    diff_tbl = format_breakdown(by_diff, metric_cols, "difficulty")
    print(f"\n--- per-type breakdown ({model}) ---\n{type_tbl}\n{diff_tbl}")

    os.makedirs(os.path.dirname(STATUS_PATH), exist_ok=True)
    safe = model.replace("/", "_")
    path = f"eval/logs/eval_breakdown_{safe}.md"
    with open(path, "w") as f:
        f.write(f"# Per-question breakdown — {model}\n\n(label: {RUN_LABEL or '-'})\n\n")
        f.write("## By type\n\n" + type_tbl + "\n## By difficulty\n\n" + diff_tbl)
    return path


def perquestion_path(model: str, label: str = "") -> str:
    """Filename for a run's per-question dump. Includes the run label (slugified)
    so successive A/B runs don't overwrite each other — the dumps become a diffable
    archive (eval_diff.py). No label -> the original judge-only name (backward compat)."""
    safe = model.replace("/", "_")
    if label:
        slug = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")
        return f"eval/logs/eval_perquestion_{safe}_{slug}.jsonl"
    return f"eval/logs/eval_perquestion_{safe}.jsonl"


def write_perquestion(model: str, samples: list, per_row: list, metric_cols: list) -> str:
    """Dump one JSON record per question (tags + all metric scores + answer + contexts)
    to eval/logs/, so failures can be drilled with eval_inspect.py without re-running."""
    os.makedirs(os.path.dirname(STATUS_PATH), exist_ok=True)
    path = perquestion_path(model, RUN_LABEL)
    with open(path, "w") as f:
        for i, (s, scores) in enumerate(zip(samples, per_row)):
            rec = {"idx": i, "type": s.get("type"), "difficulty": s.get("difficulty"),
                   "question": s["question"], "ground_truth": s["ground_truth"],
                   "answer": s["answer"], "contexts": s["contexts"], **scores}
            f.write(json.dumps(rec) + "\n")
    return path


def build_judge_llm(model: str):
    """Build a RAGAS judge LLM. A model name with a '/' is treated as a LiteLLM/API
    model (e.g. 'gemini/gemini-2.5-flash'); otherwise it is a local Ollama model."""
    if "/" in model:
        from langchain_community.chat_models import ChatLiteLLM

        return ChatLiteLLM(model=model, temperature=0)

    from langchain_ollama import ChatOllama

    return ChatOllama(model=model, temperature=0)


def main():
    from langchain_ollama import OllamaEmbeddings

    from rag_pipeline import (
        MULTI_QUERY,
        RETRIEVE_ALPHA,
        RETRIEVE_TOP_K,
        RERANK_MODEL,
        RERANK_TOP_N,
        build_embed_model,
        build_llm,
        build_query_engine,
        build_reranker,
        build_vector_store,
        connect_weaviate,
    )

    judge_models = [m.strip() for m in JUDGE_MODEL.split(",") if m.strip()]

    setup_tracing()  # no-op unless RAG_TRACE=phoenix; traces the query pipeline

    # Construct the status writer FIRST — before any model loading — so its "starting"
    # flush overwrites the previous run's stale "done"+results on disk immediately. Building
    # the query engine (reranker weights) takes seconds; without this the status line reports
    # the last run's numbers during that window.
    status = StatusWriter(STATUS_PATH, events_path=STATUS_EVENTS_PATH, label=RUN_LABEL)

    client = connect_weaviate()
    try:
        # Reranker ON: retrieve 20 candidates, rerank to the top 5 fed to the LLM.
        # Reranker OFF (RAG_EVAL_RERANK=false): plain top-5 retrieval, for A/B.
        if USE_RERANKER:
            top_k, reranker = RETRIEVE_TOP_K, build_reranker(top_n=RERANK_TOP_N)
        else:
            top_k, reranker = RERANK_TOP_N, None
        if USE_RERANKER:
            print(f"reranker: ON (retrieve {RETRIEVE_TOP_K} -> rerank {RERANK_TOP_N}, model={RERANK_MODEL})")
        else:
            print("reranker: OFF (top-5)")
        print(f"alpha: {RETRIEVE_ALPHA}  multi_query: {MULTI_QUERY}")
        query_engine = build_query_engine(
            build_vector_store(client),
            build_embed_model(),
            build_llm(),  # thinking off by default
            similarity_top_k=top_k,
            alpha=RETRIEVE_ALPHA,
            reranker=reranker,
            num_queries=MULTI_QUERY,
        )
        items = load_golden_set(GOLDEN_SET_PATH)
        status.start_generation(len(items))
        # Generate answers ONCE so every judge scores the identical samples.
        samples = generate_samples(query_engine, items, on_progress=status.generation_step)

        judge_embeddings = OllamaEmbeddings(model=JUDGE_EMBED_MODEL)
        results = {}
        # RAGAS runs len(samples) * n_metrics judge tasks per model behind its own
        # tqdm bar; we can't hook per-task, but mark the phase so a snapshot is clean.
        n_tasks_per_model = len(samples) * 5
        for model in judge_models:
            print(f"\n--- scoring with judge: {model} ---")
            status.start_judge(model, n_tasks_per_model)
            try:
                means, per_row, metric_cols = score(
                    samples, build_judge_llm(model), judge_embeddings
                )
                results[model] = means
                append_results_log(model, means)
                status.judge_done(model, means)
                write_breakdown(model, samples, per_row, metric_cols)
                write_perquestion(model, samples, per_row, metric_cols)
            except Exception as e:  # one bad judge shouldn't kill the sweep
                print(f"  judge {model} failed: {type(e).__name__}: {e}")
                results[model] = {}
        status.finish()
    finally:
        client.close()

    # Comparison table across all judges.
    metric_names = [
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
        "answer_correctness",
    ]
    print("\n=== RAGAS metrics (BASELINE: hybrid, no reranker) ===")
    header = "metric".ljust(20) + "".join(m.ljust(28) for m in judge_models)
    print(header)
    for metric in metric_names:
        row = metric.ljust(20)
        for model in judge_models:
            val = results.get(model, {}).get(metric)
            row += (f"{val:.4f}" if isinstance(val, float) else "nan").ljust(28)
        print(row)


if __name__ == "__main__":
    main()
