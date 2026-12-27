"""Rerank within formulas while keeping the molecular leader fixed."""

from collections import defaultdict, deque
from collections.abc import Callable, Mapping, Sequence
from math import isfinite

import pandas as pd

ScoreMap = Mapping[str, float | None]


def restore_library(
    original: list[str],
    voted: list[str],
    formula: Callable[[str], str | None],
    identity: Callable[[str], str | None],
    known: set[str],
) -> list[str]:
    """Keep every library match in its original slot, including within isomers."""
    if sorted(original) != sorted(voted) or original[:1] != voted[:1]:
        raise ValueError("Tail vote changed leader or membership")
    moving = {s for s in original[1:] if identity(s) and identity(s) not in known}
    queues: dict[str, deque[str]] = defaultdict(deque)
    for s in voted[1:]:
        group = formula(s)
        if group and s in moving:
            queues[group].append(s)
    result = original.copy()
    for i, s in enumerate(original[1:], 1):
        group = formula(s)
        if group and s in moving:
            result[i] = queues[group].popleft()
    return result


def tail_vote(
    order: list[str],
    formula: Callable[[str], str | None],
    channels: Sequence[ScoreMap],
    library_max: float,
) -> list[str]:
    """Take four neural votes, up to two simulator votes and one order vote."""
    if not 1 <= len(order) <= 25 or len(channels) != 6:
        raise ValueError("Expected 1–25 candidates and six channel maps")
    result = order.copy()
    if library_max >= 0.825 or not isfinite(library_max) or len(order) < 3:
        return result
    groups: dict[str, list[int]] = defaultdict(list)
    for index, candidate in enumerate(order[1:], 1):
        value = formula(candidate)
        if value:
            groups[value].append(index)
    for indices in groups.values():
        if len(indices) < 2:
            continue
        group = [order[i] for i in indices]
        votes = {}
        for channel, scores in enumerate(channels):
            values = [scores.get(s) for s in group]
            if all(x is not None and isfinite(x) for x in values):
                votes[channel] = values
        if not all(channel in votes for channel in range(4)):
            continue
        ranks = pd.DataFrame(votes, dtype=float).rank(ascending=False, method="average")
        ranks["original"] = range(1, len(group) + 1)
        scores_rr = (1 / (1 + ranks)).sum(axis=1).round(12)
        permutation = scores_rr.sort_values(ascending=False, kind="stable").index
        for index, position in zip(indices, permutation, strict=True):
            result[index] = group[position]
    return result
