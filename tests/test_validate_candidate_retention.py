from src.leader_protection import promote_supported_leader
from src.metrics import canonicalize_smiles
from src.validate_candidate_retention import (
    e180x_order,
    raw_structure_key,
    retain_supported_leader,
    virtual_merge,
)


def test_e180x_moves_tier_a_leader_and_preserves_tier_b_leader() -> None:
    key_a, key_b = raw_structure_key("CCO"), raw_structure_key("CCC")
    assert key_a and key_b

    assert e180x_order(["CCO", "CCC", "CCN", "CCF"], {key_a}, {key_b}) == ["CCN", "CCF", "CCC", "CCO"]
    assert e180x_order(["CCC", "CCO", "CCN", "CCF"], {key_a}, {key_b}) == ["CCC", "CCN", "CCF", "CCO"]


def test_virtual_merge_keeps_tower_leads_ahead_of_fill_and_filters_same_keys() -> None:
    tower = [str(index) for index in range(1, 26)]
    channel = [("first", "new1", 2.0), ("duplicate", "2", 1.9), ("second", "new2", 1.8)]

    merged = virtual_merge(tower, tower, [0.0] * len(tower), channel)

    assert merged[:5] == ["first", "1", "2", "second", "3"]
    assert len(merged) == len(set(merged)) == 25
    assert "duplicate" not in merged


def test_retention_protects_first_24_and_recognizes_equivalent_smiles() -> None:
    key = canonicalize_smiles("CCO")
    assert key
    before = [(key, "CCO")]
    ranked = ["C" * index for index in range(1, 26)]

    assert retain_supported_leader(before, ranked, 0.94) == ranked
    assert retain_supported_leader(before, ranked, 0.95) == ranked[:24] + ["CCO"]
    assert retain_supported_leader(before, ["OCC", "CC"], 0.99) == ["OCC", "CC"]


def test_rank1_protection_reuses_the_existing_candidate_and_respects_the_gate() -> None:
    key = canonicalize_smiles("CCO")
    assert key
    before = [(key, "CCO")]
    ranked = ["CCN", "OCC", "CC"]

    assert promote_supported_leader(before, ranked, 0.949) == ranked
    assert promote_supported_leader(before, ranked, float("nan")) == ranked
    assert promote_supported_leader(before, ranked, 0.95) == ["OCC", "CCN", "CC"]
    assert promote_supported_leader(before, ["CCN", "CC"], 1.0) == ["CCN", "CC"]
    assert promote_supported_leader(before, ["OCC", "CCN"], 1.0) == ["OCC", "CCN"]
