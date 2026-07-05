"""Keep / discard decision for an eval run, from eval/RESULTS.md.

**One target + guardrails — never a composite (rebuilt 2026-07-03).** The earlier
trust-weighted blended score was retired: it let retrieval-proxy gains (recall/precision)
buy back a regression in the thing we actually care about (answer_correctness) — a Goodhart
trap the top_k sweep exposed. The blend also masked exactly the kind of tradeoff CLAUDE.md
says "never a composite" should surface. And the old confirm-band ("re-run to 3, average")
assumed sampling noise that no longer exists: greedy generation + a temp-0 judge make the
whole pipeline deterministic — re-running the same 100 questions gives identical numbers, so
averaging re-runs measures nothing. The real uncertainty ("would this hold on OTHER
questions?") is estimated by bootstrapping the per-question scores, not by re-running.

The rule:
  * TARGET  = answer_correctness (the only ground-truth "are the answers right" signal,
              human-agreement kappa 0.86). A change is adopted only if this rises. Nothing
              else can earn an adoption — retrieval gains are a means, not the goal.
  * GUARDRAILS = context_recall, context_precision (trusted retrieval metrics). They may not
              regress past the guardrail threshold; a breach => REJECT even if correctness rose.
  * DIRECTIONAL = faithfulness, answer_relevancy (least-trustworthy, kappa 0.32/0.50) —
              reported, never gated.

Verdicts:
  ADOPT     — Δcorrectness ≥ +0.02 and no guardrail breach.
  DECLINE   — Δcorrectness ≤ 0 (target didn't improve).
  REJECT    — a guardrail regressed past −0.02.
  BOOTSTRAP — 0 < Δcorrectness < +0.02: too small to call from the point estimate; run the
              shuffle-test on the per-question dumps (`python decide.py bootstrap A.jsonl B.jsonl`).

    python decide.py                          # decide the latest run vs its incumbent (RESULTS.md)
    python decide.py bootstrap A.jsonl B.jsonl  # is the small correctness gain real? (per-question dumps)
"""

import random
import sys

TARGET = "answer_correctness"
GUARDRAILS = ["context_recall", "context_precision"]
DIRECTIONAL = ["faithfulness", "answer_relevancy"]
ALL_METRICS = [TARGET] + GUARDRAILS + DIRECTIONAL

CORRECTNESS_ADOPT = 0.02   # target must rise at least this to adopt outright
GUARDRAIL = -0.02          # a guardrail metric may not drop past this
RESULTS_PATH = "eval/RESULTS.md"


def decide(baseline: dict, candidate: dict) -> dict:
    """One target + guardrails. `baseline`/`candidate` are metric dicts (single runs —
    no re-run averaging; the pipeline is deterministic)."""
    d = {k: candidate[k] - baseline[k] for k in ALL_METRICS}

    def out(verdict, reason):
        return {"verdict": verdict, "reason": reason,
                "delta_correctness": d[TARGET], "deltas": d}

    breaches = [f"{g} {d[g]:+.4f} < {GUARDRAIL}" for g in GUARDRAILS if d[g] < GUARDRAIL]
    if breaches:
        return out("REJECT", "guardrail breached — " + "; ".join(breaches))

    if d[TARGET] >= CORRECTNESS_ADOPT:
        return out("ADOPT", f"answer_correctness {d[TARGET]:+.4f} ≥ +{CORRECTNESS_ADOPT}, guardrails hold")
    if d[TARGET] <= 0:
        return out("DECLINE", f"answer_correctness {d[TARGET]:+.4f} ≤ 0 — the target didn't improve "
                              f"(retrieval gains don't earn a keep)")
    return out("BOOTSTRAP", f"answer_correctness {d[TARGET]:+.4f} in (0, {CORRECTNESS_ADOPT}) — too small to "
                            f"call from the point estimate; run the shuffle-test on the per-question dumps")


def bootstrap_delta(baseline_scores: list, cand_scores: list,
                    n_resamples: int = 10000, seed: int = 0) -> dict:
    """Paired bootstrap on per-question scores (same questions, same order in both).
    Resamples the per-question deltas with replacement to estimate whether the mean
    improvement is real or a fluke of which questions we happened to test — the honest
    replacement for the (now-useless, deterministic) re-run averaging. Deterministic
    given `seed`. Returns the observed mean delta, a 95% interval, and the fraction of
    resamples with a positive mean."""
    if len(baseline_scores) != len(cand_scores):
        raise ValueError("paired scores must be the same length")
    deltas = [c - b for b, c in zip(baseline_scores, cand_scores)]
    m = len(deltas)
    obs = sum(deltas) / m
    rng = random.Random(seed)
    means = []
    for _ in range(n_resamples):
        total = 0.0
        for _ in range(m):
            total += deltas[rng.randrange(m)]
        means.append(total / m)
    means.sort()
    lo = means[int(0.025 * n_resamples)]
    hi = means[min(int(0.975 * n_resamples), n_resamples - 1)]
    frac_pos = sum(1 for x in means if x > 0) / n_resamples
    return {"mean_delta": obs, "ci_low": lo, "ci_high": hi, "frac_positive": frac_pos}


def is_experiment(label: str) -> bool:
    """Ledger convention: candidate/declined runs are labelled `exp: ...`; the incumbent
    (adopted) config is a non-`exp:` baseline row. A declined `exp:` row must never be
    picked as the baseline for the next candidate — adoption *promotes* a config by adding
    a fresh non-`exp:` baseline row for its era."""
    return label.strip().lower().startswith("exp:")


def select_candidate_and_baseline(rows: list):
    """Candidate = the trailing rows sharing the last row's label. Baseline = the most
    recent PRIOR row that is NOT an experiment (the last adopted/incumbent config), so a
    declined `exp:` sitting just above the candidate can't masquerade as the baseline.
    Returns (baseline_row_or_None, candidate_metrics_list, cand_label)."""
    cand_label = rows[-1]["label"]
    candidates = [r["metrics"] for r in rows if r["label"] == cand_label]
    prior = [r for r in rows if r["label"] != cand_label and not is_experiment(r["label"])]
    return (prior[-1] if prior else None), candidates, cand_label


def parse_results_rows(text: str) -> list:
    """Parse eval/RESULTS.md table rows into [{label, metrics}], skipping the
    header, separators, and prose (`>`) notes."""
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) < 8:
            continue
        try:
            metrics = {
                "faithfulness": float(cells[3]), "answer_relevancy": float(cells[4]),
                "context_precision": float(cells[5]), "context_recall": float(cells[6]),
                "answer_correctness": float(cells[7]),
            }
        except ValueError:
            continue  # header row / non-numeric -> skip
        rows.append({"label": cells[1], "metrics": metrics})
    return rows


def _bootstrap_cli(path_a: str, path_b: str) -> None:
    """Shuffle-test the answer_correctness gain between two per-question dumps."""
    import json
    from eval_inspect import load_jsonl

    def by_q(path):
        return {r["question"]: r.get(TARGET) for r in load_jsonl(path)
                if isinstance(r.get(TARGET), (int, float))}
    a, b = by_q(path_a), by_q(path_b)
    common = [q for q in a if q in b]
    base = [a[q] for q in common]
    cand = [b[q] for q in common]
    r = bootstrap_delta(base, cand)
    print(f"paired on {len(common)} questions   A={path_a}  B={path_b}")
    print(f"mean Δcorrectness {r['mean_delta']:+.4f}   95% CI [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]"
          f"   P(gain>0)={r['frac_positive']:.3f}")
    if r["ci_low"] > 0:
        print("VERDICT: ADOPT — the gain's interval clears zero (real on this question set)")
    elif r["ci_high"] < 0:
        print("VERDICT: DECLINE — the interval is below zero")
    else:
        print("VERDICT: DECLINE — interval straddles zero; the gain is a coin-flip, don't bank it")


def main(argv: list) -> None:
    if argv and argv[0] == "bootstrap":
        if len(argv) < 3:
            print("usage: python decide.py bootstrap <baseline_perquestion.jsonl> <candidate_perquestion.jsonl>")
            sys.exit(1)
        _bootstrap_cli(argv[1], argv[2])
        return

    with open(RESULTS_PATH) as f:
        rows = parse_results_rows(f.read())
    if len(rows) < 2:
        print(f"need >= 2 metric rows in {RESULTS_PATH}"); sys.exit(1)
    base, candidates, cand_label = select_candidate_and_baseline(rows)
    if base is None:
        print("no incumbent baseline row (only experiment rows present)"); sys.exit(1)
    candidate = candidates[-1]   # deterministic pipeline -> re-runs identical; take the latest
    r = decide(base["metrics"], candidate)
    d = r["deltas"]
    print(f"baseline : {base['label']}")
    print(f"candidate: {cand_label}")
    print(f"Δcorrectness {d[TARGET]:+.4f} (target)   "
          f"Δrecall {d['context_recall']:+.4f}   Δprecision {d['context_precision']:+.4f}   "
          f"[directional: Δfaith {d['faithfulness']:+.4f}, Δrel {d['answer_relevancy']:+.4f}]")
    print(f"VERDICT: {r['verdict']} — {r['reason']}")


if __name__ == "__main__":
    main(sys.argv[1:])
