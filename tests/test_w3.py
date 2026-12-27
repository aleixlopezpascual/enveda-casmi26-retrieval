"""Regression tests for W3's same-formula promotion and stable tie policy."""

import pandas as pd

from scripts.validate_exp031 import w3_winner


def test_candidate_from_another_formula_cannot_win() -> None:
    frame = pd.DataFrame(
        {
            "formula": ["C3H8O", "C4H10O", "C3H8O"],
            "rank": [1, 2, 3],
            "scorer_key": ["A", "B", "C"],
            **{k: [0.2, 0.99, 0.5] for k in ("v10", "v9", "crossphys", "v11")},
        }
    )
    assert w3_winner(frame, []) == 3
    frame.loc[2, "scorer_key"] = "A"
    assert w3_winner(frame, []) == 1


def test_no_evidence_and_equal_scores_keep_the_leader() -> None:
    frame = pd.DataFrame(
        {
            "formula": ["C3H8O", "C3H8O"],
            "rank": [1, 2],
            "scorer_key": ["A", "B"],
            **{k: [0.5, 0.5] for k in ("v10", "v9", "crossphys", "v11")},
            "ice": [0.6, None],
            "gl": [None, 0.9],
        }
    )
    assert w3_winner(frame, ["ice", "gl"]) == 1
    frame.loc[1, "ice"] = 0.95
    frame.loc[0, "gl"] = 0.2
    assert w3_winner(frame, ["ice", "gl"]) == 2
