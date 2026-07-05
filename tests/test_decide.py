import pytest

import decide

BASE = {"faithfulness": 0.57, "answer_relevancy": 0.83, "context_precision": 0.655,
        "context_recall": 0.643, "answer_correctness": 0.573}


def _bump(**deltas):
    c = dict(BASE)
    for k, d in deltas.items():
        c[k] = BASE[k] + d
    return c


# --- decision: one target (answer_correctness) + guardrails, no composite, no re-runs ---

def test_adopt_when_correctness_clears_threshold_and_guardrails_hold():
    assert decide.decide(BASE, _bump(answer_correctness=0.03))["verdict"] == "ADOPT"


def test_decline_when_correctness_drops_even_if_retrieval_rises():
    # the top_k case: recall +0.04 and precision +0.02, but correctness DOWN -> DECLINE.
    # Retrieval gains must NOT buy back a correctness regression.
    cand = _bump(answer_correctness=-0.018, context_recall=0.040, context_precision=0.020)
    assert decide.decide(BASE, cand)["verdict"] == "DECLINE"


def test_huge_retrieval_gain_cannot_rescue_a_correctness_drop():
    cand = _bump(answer_correctness=-0.01, context_recall=0.20, context_precision=0.20)
    assert decide.decide(BASE, cand)["verdict"] == "DECLINE"


def test_reject_when_recall_guardrail_breached_despite_correctness_gain():
    r = decide.decide(BASE, _bump(answer_correctness=0.05, context_recall=-0.05))
    assert r["verdict"] == "REJECT" and "recall" in r["reason"]


def test_reject_when_precision_guardrail_breached():
    r = decide.decide(BASE, _bump(answer_correctness=0.05, context_precision=-0.05))
    assert r["verdict"] == "REJECT" and "precision" in r["reason"]


def test_faithfulness_is_directional_and_does_not_block_adoption():
    # faithfulness is the least-trustworthy metric (kappa 0.32) -> reported, not gated.
    r = decide.decide(BASE, _bump(answer_correctness=0.03, faithfulness=-0.10))
    assert r["verdict"] == "ADOPT"


def test_borderline_correctness_gain_asks_for_the_bootstrap():
    # 0 < d_correctness < threshold -> too small to call from the point estimate.
    r = decide.decide(BASE, _bump(answer_correctness=0.01))
    assert r["verdict"] == "BOOTSTRAP"


# --- bootstrap ("shuffle-test"): is a small gain real or a fluke of the 100 questions? ---

def test_bootstrap_all_positive_deltas_is_confident():
    base = [0.5] * 100
    cand = [0.6] * 100                       # every question improves by 0.1
    r = decide.bootstrap_delta(base, cand, n_resamples=2000, seed=0)
    assert r["mean_delta"] == pytest.approx(0.1)
    assert r["ci_low"] > 0
    assert r["frac_positive"] == 1.0


def test_bootstrap_mixed_deltas_is_uncertain():
    base = [0.5] * 100
    cand = [0.6] * 50 + [0.4] * 50           # half up 0.1, half down 0.1 -> mean ~0
    r = decide.bootstrap_delta(base, cand, n_resamples=2000, seed=0)
    assert abs(r["mean_delta"]) < 1e-9
    assert 0.3 < r["frac_positive"] < 0.7    # coin-flip
    assert r["ci_low"] < 0 < r["ci_high"]    # interval straddles zero


def test_bootstrap_is_deterministic_with_seed():
    base = [0.5] * 100
    cand = [0.55] * 30 + [0.5] * 70
    a = decide.bootstrap_delta(base, cand, n_resamples=1000, seed=42)
    b = decide.bootstrap_delta(base, cand, n_resamples=1000, seed=42)
    assert a == b


def test_bootstrap_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        decide.bootstrap_delta([0.5, 0.6], [0.5], n_resamples=10, seed=0)


# --- incumbent-aware baseline selection (unchanged) ---

def _row(corr):
    m = dict(BASE)
    m["answer_correctness"] = corr
    return m


def test_is_experiment_recognizes_exp_prefix():
    assert decide.is_experiment("exp: generator granite4.1-8b")
    assert decide.is_experiment("  EXP: whatever ")      # case/space-insensitive
    assert not decide.is_experiment("100-set baseline: kept config")
    assert not decide.is_experiment("validation: baseline + answer_correctness")


def test_baseline_skips_declined_experiment_rows():
    rows = [
        {"label": "100-set baseline: kept config", "metrics": _row(0.573)},
        {"label": "exp: generator gemini-flash (vs 3b)", "metrics": _row(0.630)},
        {"label": "exp: generator granite4.1-8b (vs 3b)", "metrics": _row(0.616)},
        {"label": "exp: generator granite4.1-8b (vs 3b)", "metrics": _row(0.616)},
    ]
    base, cands, label = decide.select_candidate_and_baseline(rows)
    assert label == "exp: generator granite4.1-8b (vs 3b)"
    assert len(cands) == 2
    assert base["label"] == "100-set baseline: kept config"


def test_baseline_is_none_when_no_incumbent_exists():
    rows = [
        {"label": "exp: only ever ran experiments", "metrics": _row(0.60)},
        {"label": "exp: only ever ran experiments", "metrics": _row(0.60)},
    ]
    base, cands, label = decide.select_candidate_and_baseline(rows)
    assert base is None and len(cands) == 2


def test_parse_results_rows_skips_header_and_notes():
    text = (
        "| date | label | judge | faithfulness | answer_relevancy | context_precision | context_recall | answer_correctness |\n"
        "|---|---|---|---|---|---|---|---|\n"
        "| 2026-07-02 | baseline | j | 0.5719 | 0.8316 | 0.6550 | 0.6433 | 0.5727 |\n"
        "> a prose note line\n"
        "| 2026-07-02 | candidate | j | 0.60 | 0.84 | 0.66 | 0.65 | 0.60 |\n"
    )
    rows = decide.parse_results_rows(text)
    assert len(rows) == 2
    assert rows[0]["label"] == "baseline"
    assert rows[1]["metrics"]["answer_correctness"] == 0.60
