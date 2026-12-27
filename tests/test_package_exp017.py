from pathlib import Path

import pandas as pd

from scripts.package_exp017 import C2_EVIDENCE, ROOT


def test_covered_replay_exports_pre_swap_scores_and_guards(tmp_path: Path) -> None:
    scope = {
        "ROOT": tmp_path,
        "EXP013_OUTPUT": tmp_path / "exp013",
        "SAMPLE_IDS": ["a", "b"],
        "pd": pd,
        "_replay_prediction_rows": lambda _: {"a": "CCO;COC", "b": "CCN"},
        "_C2_NEURAL": ("_v10_out", "_v9_out", "_cp_out", "_v11_out"),
        "_C2_E160_STATE": {
            "_v10_out": {"a": {"CCO": 2.0, "COC": 3.0}},
            "_v9_out": {"a": {"CCO": 4.0}},
            "_cp_out": {"a": {"CCO": 5.0}},
            "_v11_out": {"a": {"CCO": 6.0}},
            "_ice_out": {"a": {"COC": None}},
            "_gl_out": {"a": {"CCO": 0.0}},
        },
        "_c2_libmax": lambda *_: {"b": 0.95},
        "_c2_chem": lambda: (lambda _: "formula", lambda smiles: f"c2-{smiles}"),
        "_c2_f": lambda value: float("nan") if value is None else float(value),
    }
    metrics_source = (ROOT / "src" / "metrics.py").read_text()
    exec(C2_EVIDENCE.replace("__METRIC_SOURCE__", repr(metrics_source)), scope)  # noqa: S102

    table = pd.read_parquet(tmp_path / "exp017" / "pre-c2-evidence.parquet")
    assert table[["molecule_id", "rank", "smiles"]].values.tolist() == [
        ["a", 1, "CCO"], ["a", 2, "COC"], ["b", 1, "CCN"],
    ]
    assert table.v10.iloc[:2].tolist() == [2.0, 3.0]
    assert table.v9.isna().tolist() == [False, True, True]
    assert table.scorer_key.iloc[0] == "LFQSCWFLJHTTHZ"
    assert table.c2_key.iloc[0] == "c2-CCO"
    assert table.library_max.tolist() == [0.0, 0.0, 0.95]
    assert table.all_neural_maps_present.tolist() == [True, True, False]
    assert table.iceberg_scored.tolist() == [False, False, False]
    assert table.glacier_scored.tolist() == [True, True, False]
