from pathlib import Path

import pandas as pd

from src.leader_protection import write_shadow_replay


def test_shadow_replay_uses_the_early_candidates_own_same_adduct_support(tmp_path: Path) -> None:
    ids = ["supported", "absent-from-stock", "wrong-candidate"]
    queries = pd.DataFrame({
        "molecule_id": ids,
        "adduct": "[M+H]+",
        "precursor_mz": 100.0,
        "ms2_mzs": [[20.0, 40.0, 60.0]] * len(ids),
        "ms2_normalized_intensities": [[1.0, 0.5, 0.3]] * len(ids),
    })
    queries.to_parquet(tmp_path / "test.parquet")
    pd.DataFrame({
        "adduct": ["[M+H]+", "[M+H]+", "[M-H]-"],
        "precursor_mz": 100.0,
        "ms2_mzs": [[20.001, 40.001, 60.001], [20.0, 40.0, 60.0], [20.001, 40.001, 60.001]],
        "ms2_normalized_intensities": [[1.0, 0.5, 0.3]] * 3,
        "normalized_smiles": ["CCO", "CCN", "CCN"],
        "ingest_lib": "mona",
    }).to_parquet(tmp_path / "train.parquet")
    early_path = tmp_path / "early.csv"
    stock_path = tmp_path / "stock.csv"
    pd.DataFrame({"molecule_id": ids, "smiles": ["CCO;CC", "CCO;CCC", "CCN;CCO"]}).to_csv(early_path, index=False)
    stock = ["CC;OCC", "CCC;CC", "CCO;CCN"]
    pd.DataFrame({"molecule_id": ids, "smiles": stock}).to_csv(stock_path, index=False)

    output = tmp_path / "paired"
    receipt = write_shadow_replay(tmp_path, early_path, stock_path, output)

    assert receipt == {"molecules": 3, "spectra": 3, "with_reference": 2, "strong_support": 2, "promotions": 1}
    assert pd.read_csv(output / "protected.csv").smiles.tolist() == ["OCC;CC", "CCC;CC", "CCO;CCN"]
    assert pd.read_csv(stock_path).smiles.tolist() == stock
