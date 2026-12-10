from pathlib import Path

import pandas as pd
import pytest

from src.metrics import mrr_at_25
from src.validate_ranking import compare_rankings


def test_compare_rankings_pairs_ids_and_preserves_metric(tmp_path: Path) -> None:
    truth = tmp_path / "truth.csv"
    control = tmp_path / "control.csv"
    variant = tmp_path / "variant.csv"
    groups = tmp_path / "groups.csv"
    truth.write_text("molecule_id,smiles,fold\n002,C,0\n003,CC,0\n001,CCO,1\n")
    control.write_text("molecule_id,smiles\n001,C;OCC\n002,C\n003,CCC\n")
    variant.write_text("molecule_id,smiles\n003,CC\n001,CCO\n002,\n")
    groups.write_text("molecule_id,group\n001,weak\n002,other\n003,weak\n")

    summary, paired = compare_rankings(truth, control, {"variant": variant}, groups_path=groups)

    score = mrr_at_25(pd.read_csv(truth), pd.read_csv(variant).dropna())
    pooled = summary.loc[summary["slice"].eq("pooled")].iloc[0]
    assert pooled["variant_mrr"] == pytest.approx(score)
    assert pooled["delta_mrr"] == pytest.approx(1 / 6)
    assert pooled["top1_wins"] == 2
    assert pooled["top1_losses"] == 1
    assert pooled["recall25_gains"] == pooled["recall25_losses"] == 1
    assert set(summary["value"]) == {"all", "0", "1", "weak", "other"}
    assert paired["molecule_id"].tolist() == ["001", "002", "003"]


def test_compare_rankings_rejects_different_panel(tmp_path: Path) -> None:
    truth = tmp_path / "truth.csv"
    variant = tmp_path / "variant.csv"
    truth.write_text("molecule_id,smiles\n01,C\n")
    variant.write_text("molecule_id,smiles\n02,C\n")

    with pytest.raises(ValueError, match="1 missing and 1 extra"):
        compare_rankings(truth, truth, {"variant": variant})
