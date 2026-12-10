import json
import os
import shutil
import time
from pathlib import Path

import pandas as pd
import pytest

from scripts.package_exp013 import (
    ENGINE2_ABLATION_AUDIT,
    POSTFLIGHT,
    SNAPSHOT,
    TIMING_SETUP,
)


def test_exp013_export_captures_stock_and_written_swap(tmp_path: Path) -> None:
    ids = ["q1", "q2"]
    submission = tmp_path / "submission.csv"
    initial = "molecule_id,smiles\nq1,CCO;COC;CCN\nq2,CC;CCC\n"
    submission.write_text(initial)
    pd.DataFrame({"molecule_id": ids, "ionization_mode": ["negative", "positive"]}).to_parquet(
        tmp_path / "test.parquet"
    )
    for name, row in {
        "execution_receipt.json": {"mode": "casmi22_replay", "is_full_run": True, "processed_molecules": 2},
        "v43_execution_receipt.json": {"processed_ids": ids, "placeholder_rows": 0},
        "c2a_real_audit.json": {"rerun": True, "written": 1, "fired": [{"mid": "q1"}], "reason": None},
    }.items():
        (tmp_path / name).write_text(json.dumps(row))
    scope = {
        "ROOT": tmp_path, "COMP": tmp_path, "SAMPLE_IDS": ids, "NB_T0": time.time(),
        "FROZEN_SHA256": "fixture", "IS_RERUN": True, "C2_ARM": "a", "C2_CAP": 15, "C2_LIB_GUARD": 0.825,
        "_C2_E160_STATE": {"_ice_out": {"q2": {"CC": 0.5}}}, "_c2_libmax": lambda *_: {"q1": 0.2, "q2": 0.9},
        "pd": pd, "json": json, "shutil": shutil, "time": time,
    }

    exec(SNAPSHOT, scope)  # noqa: S102 - Exercise the locally generated snapshot cell.
    submission.write_text("molecule_id,smiles\nq1,COC;CCO;CCN\nq2,CC;CCC\n")
    exec(POSTFLIGHT, scope)  # noqa: S102 - Exercise the locally generated export cell.

    output = tmp_path / "exp013"
    assert (output / "stock.csv").read_text() == initial
    assert pd.read_csv(output / "swapped.csv").smiles.tolist() == ["COC;CCO;CCN", "CC;CCC"]
    assert pd.read_csv(output / "groups.csv").simulator_scored.tolist() == [False, True]
    assert json.loads((output / "run-receipt.json").read_text())["swaps"] == 1


def test_exp013_timing_uses_official_example_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pd.DataFrame({"molecule_id": [str(i % 400) for i in range(1213)],
                  "spectrum_id": [str(i) for i in range(1213)]}).to_parquet(tmp_path / "test.parquet")
    scope = {"os": os, "pd": pd, "COMP": tmp_path, "TEST_SIGNATURE": "654e030e4173780e945252b4a5adf70b"}
    monkeypatch.setenv("KAGGLE_IS_COMPETITION_RERUN", "true")
    with pytest.raises(RuntimeError, match="cannot be scored"):
        exec(TIMING_SETUP, scope)  # noqa: S102 - Exercise the locally generated setup cell.
    monkeypatch.delenv("KAGGLE_IS_COMPETITION_RERUN")
    monkeypatch.setenv("CASMI_FULL_EXAMPLE_DIAGNOSTIC", "0")
    exec(TIMING_SETUP, scope)  # noqa: S102 - Exercise the locally generated setup cell.

    assert scope["IS_RERUN"] is True
    assert os.environ["CASMI_FULL_EXAMPLE_DIAGNOSTIC"] == "1"


def test_engine2_ablation_audit_rejects_engine2_rank(tmp_path: Path) -> None:
    (tmp_path / "rank2_overlay.json").write_text(json.dumps({"status": "ok", "inserted": 0}))
    scope = {
        "ROOT": tmp_path, "EXP013_OUTPUT": tmp_path, "pd": pd, "json": json,
        "SAMPLE_IDS": ["q1", "q2"],
        "execution": {"source_adaptations": [4, 26, 28, 32, 48, 50]},
        "frozen_proof": {"engine2_lists": 0, "engine2_nonempty": 0},
    }
    candidates = pd.DataFrame({"molecule_id": ["q1", "q1", "q2"], "engine2_rank": [0, 0, 0]})
    evidence = tmp_path / "frozen_candidate_evidence.parquet"
    candidates.to_parquet(evidence)
    exec(ENGINE2_ABLATION_AUDIT, scope)  # noqa: S102 - Exercise the generated inference audit.
    receipt = json.loads((tmp_path / "engine2-audit.json").read_text())
    assert receipt == {
        "engine2_lists": 0, "engine2_rank2_insertions": 0,
        "candidate_rows_checked": 3, "molecules_checked": 2,
    }

    candidates.loc[1, "engine2_rank"] = 2
    candidates.to_parquet(evidence)
    with pytest.raises(AssertionError):
        exec(ENGINE2_ABLATION_AUDIT, scope)  # noqa: S102 - Verify that this audit fails closed.
