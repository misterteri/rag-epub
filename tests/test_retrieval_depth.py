import retrieval_depth


def test_final_ranks_maps_to_1based_candidate_position():
    cands = ["a", "b", "c", "d", "e"]
    assert retrieval_depth.final_ranks(cands, ["c", "a", "e"]) == [3, 1, 5]


def test_final_ranks_reflects_candidate_order_not_final_order():
    cands = ["x", "y", "z"]
    assert retrieval_depth.final_ranks(cands, ["z", "x"]) == [3, 1]


def test_final_ranks_skips_ids_absent_from_candidates():
    assert retrieval_depth.final_ranks(["a", "b"], ["b", "ghost", "a"]) == [2, 1]


def test_depth_summary_counts_finals_beyond_thresholds():
    # three questions' final-5 ranks; how many questions reach past 20 / past 40
    rank_lists = [[1, 3, 5, 8, 12], [2, 4, 22, 30, 41], [1, 2, 3, 4, 5]]
    s = retrieval_depth.depth_summary(rank_lists)
    assert s["questions"] == 3
    assert s["max_rank"] == 41
    assert s["q_with_final_beyond_20"] == 1   # only the middle one
    assert s["q_with_final_beyond_40"] == 1   # only the middle one (rank 41)
