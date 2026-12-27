"""Verify guard behavior, fixed slots, missing values and tie resolution."""

from src.tail_vote import restore_library, tail_vote


def test_vote_protects_leader_and_uses_only_matching_slots() -> None:
    items = ["first", "a", "b", "c", "d"]
    formula = {"first": "x", "a": "x", "b": "y", "c": "x"}
    channels = [{"a": 1.0, "c": 2.0}] * 4 + [{}, {"c": float("nan")}]
    assert tail_vote(items, formula.get, channels, 0.8) == ["first", "c", "b", "a", "d"]
    assert tail_vote(items, formula.get, channels, 0.825) == items
    assert tail_vote(items, formula.get, channels, float("nan")) == items
    assert tail_vote(items, formula.get, [{}] + channels[1:], 0.0) == items


def test_equal_votes_preserve_order() -> None:
    items = ["first", "a", "b"]
    one = {"a": 1.0, "b": 2.0}
    two = {"a": 2.0, "b": 1.0}
    channels = [one, two, one, two, one, {}]
    assert tail_vote(items, lambda _: "same", channels, 0.0) == items


def test_known_isomers_keep_exact_slots_across_interleaved_formulas() -> None:
    original = ["first", "a", "b", "c", "d", "e"]
    voted = ["first", "e", "d", "a", "b", "c"]
    result = restore_library(
        original, voted, lambda s: "x" if s in "ace" else "y", str.upper, {"A", "D"}
    )
    assert result == ["first", "a", "b", "e", "d", "c"]
