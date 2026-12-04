import pandas as pd
import pytest

from src.metrics import MAX_RANK, mrr_at_25


def rows(**molecules: str) -> pd.DataFrame:
    return pd.DataFrame(molecules.items(), columns=["molecule_id", "smiles"])


def test_perfect_score_aligns_ids_and_ignores_stereochemistry() -> None:
    solution = rows(m1="C[C@H](N)C(=O)O", m2="CCO")
    submission = rows(m2="OCC", m1="CC(N)C(=O)O")
    assert mrr_at_25(solution, submission) == 1.0


def test_stereochemistry_is_removed_before_tautomer_selection() -> None:
    solution = rows(m1="C=C(C)C1CCC2CCC(=O)C=C2C1")
    submission = rows(m1="C=C(C)[C@@H]1CCC2CCC(=O)C=C2C1")
    assert mrr_at_25(solution, submission) == 1.0


def test_tautomers_match() -> None:
    assert mrr_at_25(rows(m1="O=c1cccc[nH]1"), rows(m1="Oc1ccccn1")) == 1.0


def test_all_misses_score_zero_including_malformed_smiles() -> None:
    solution = rows(m1="CCO", m2="c1ccccc1")
    submission = rows(m1="CCC;invalid", other="c1ccccc1")
    assert mrr_at_25(solution, submission) == 0.0


def test_macro_mean_first_match_and_missing_molecule() -> None:
    solution = rows(m1="CCO", m2="c1ccccc1", m3="CC(=O)O")
    submission = rows(m1="CCO", m2="invalid; c1ccccc1 ;c1ccccc1")
    assert mrr_at_25(solution, submission) == pytest.approx((1 + 1 / 2 + 0) / 3)


@pytest.mark.parametrize("rank", [1, 2, MAX_RANK])
def test_rank_bounds(rank: int) -> None:
    field = ";".join(["CCC"] * (rank - 1) + ["CCO"])
    result = mrr_at_25(rows(m1="CCO"), rows(m1=field))
    assert 0.0 <= result <= 1.0
    assert result == pytest.approx(1 / rank)


def test_empty_candidate_tokens_do_not_consume_ranks() -> None:
    assert mrr_at_25(rows(m1="CCO"), rows(m1=" ; CCC ;; CCO ;")) == 0.5


@pytest.mark.parametrize(
    "submission",
    [
        pd.DataFrame({"molecule_id": ["m1"]}),
        rows(),
        pd.DataFrame({"molecule_id": ["m1"], "smiles": [None]}),
        pd.DataFrame({"molecule_id": ["m1", "m1"], "smiles": ["CCO", "CCO"]}),
        rows(m1=" ; "),
        rows(m1=";".join(["CCO"] * (MAX_RANK + 1))),
    ],
)
def test_rejects_malformed_submission(submission: pd.DataFrame) -> None:
    with pytest.raises(ValueError):
        mrr_at_25(rows(m1="CCO"), submission)


def test_rejects_unparseable_solution() -> None:
    with pytest.raises(ValueError, match="no parseable answer"):
        mrr_at_25(rows(m1="not valid"), rows(m1="CCO"))
