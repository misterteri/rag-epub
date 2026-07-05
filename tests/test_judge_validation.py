import judge_validation as jv


# --- agreement() : how well judge (continuous 0-1) matches human (0/1) ---

def test_agreement_perfect():
    r = jv.agreement(human=[1, 1, 0, 0], judge=[0.9, 0.8, 0.2, 0.1])
    assert r["n"] == 4
    assert r["pct_agreement"] == 1.0
    assert r["kappa"] == 1.0


def test_agreement_thresholds_judge_at_0_5():
    # 0.6 -> 1, 0.4 -> 0, so both match the human labels
    r = jv.agreement(human=[1, 0], judge=[0.6, 0.4])
    assert r["pct_agreement"] == 1.0


def test_agreement_partial_and_kappa():
    # judge binarizes to [1,1,0,0]; human [1,1,1,0] -> 3/4 agree
    r = jv.agreement(human=[1, 1, 1, 0], judge=[0.9, 0.9, 0.1, 0.1])
    assert r["pct_agreement"] == 0.75
    assert abs(r["kappa"] - 0.5) < 1e-9


# --- parse_ratings() : read the human-filled sheet ---

SHEET = """
### [idx=12] type=quote-attribution
Q: whatever
faithful_rating: 1
correct_rating: 0

### [idx=34] type=multi-hop
Q: whatever
faithful_rating: 0
correct_rating: 1
"""


def test_parse_ratings_reads_filled_values():
    rows = jv.parse_ratings(SHEET)
    assert rows == [
        {"idx": 12, "faithful": 1, "correct": 0},
        {"idx": 34, "faithful": 0, "correct": 1},
    ]


def test_parse_ratings_leaves_blank_as_none():
    text = "### [idx=5] type=factual\nfaithful_rating:\ncorrect_rating: 1\n"
    assert jv.parse_ratings(text) == [{"idx": 5, "faithful": None, "correct": 1}]
