from scripts.bounded_confirmation import complete_prefix, seed_for


def test_only_complete_contiguous_four_field_rounds_are_eligible():
    complete = {(1, f) for f in range(4)} | {(0, f) for f in range(3)}
    assert complete_prefix(complete) == 0
    complete.add((0, 3))
    assert complete_prefix(complete) == 2
    complete.update((3, f) for f in range(4))
    assert complete_prefix(complete) == 2  # Do not favor fields that finish faster.
    complete.update((2, f) for f in range(4))
    assert complete_prefix(complete) == 4


def test_all_planned_shard_seed_intervals_are_disjoint_and_fresh():
    intervals = sorted((seed_for(r, f, 2048), seed_for(r, f, 2048) + 2047)
                       for r in range(2048) for f in range(4))
    assert intervals[0][0] > 924016383  # After the preliminary fresh confirmation.
    assert all(left[1] < right[0] for left, right in zip(intervals, intervals[1:]))
    assert intervals[-1][1] < 3_000_000_000  # Before the training seed range.
