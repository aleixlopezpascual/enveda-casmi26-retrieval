import pandas as pd
import pytest

from scripts.compare_final_pairs import paired_scores


def test_best_complete_file_and_misses() -> None:
    ranks = pd.DataFrame(
        {
            "panel": ["identity-audited", "covered"],
            "exp003": [0, 0],
            "exp016": [1, 0],
            "exp027": [0, 1],
            "exp029": [2, 2],
        }
    )
    scores, differences = paired_scores(ranks)
    pair = scores.query("a == 'exp016' and b == 'exp027'").set_index("covered")
    assert pair.loc[0.5, "best_file"] == 0.5
    assert pair.loc[0, "best_file"] == pair.loc[1, "best_file"] == 1
    assert differences.query("a == 'exp016' and b == 'exp027'").only_b_top1.sum() == 1
    ranks.loc[1, "exp029"] = 26
    with pytest.raises(ValueError, match="Invalid replay"):
        paired_scores(ranks)
