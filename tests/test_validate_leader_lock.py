import pandas as pd

from src.validate_leader_lock import lock_leaders


def test_lock_moves_the_existing_scoring_identity_and_keeps_other_order() -> None:
    early = pd.DataFrame({"smiles": ["OCC;CCN", "CCO", "CC"]}, index=["moved", "missing", "same"])
    late = pd.DataFrame({"smiles": ["CCN;C(C)O;CCC", "CO;CCN", "CC;CCC"]}, index=early.index)

    predictions, audit = lock_leaders(early, late)

    assert predictions["smiles"].tolist() == ["C(C)O;CCN;CCC", "CO;CCN", "CC;CCC"]
    assert audit["early_leader_late_rank"].tolist() == [2, 0, 1]
    assert audit["lock_changed"].tolist() == [True, False, False]
    for original, revised in zip(late["smiles"], predictions["smiles"]):
        assert set(original.split(";")) == set(revised.split(";"))
