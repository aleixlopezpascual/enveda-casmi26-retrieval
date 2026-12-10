import base64
import hashlib
import json
import lzma
import os
import shutil
import sys
import time
from pathlib import Path

import pandas as pd
import pytest

from scripts.package_exp012 import FILES, POSTFLIGHT, ROOT, SETUP, compressed


def test_replay_template_has_one_row_per_molecule(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    replay = tmp_path / "replay"
    replay.mkdir()
    spectra = replay / "casmi22_replay.parquet"
    pd.DataFrame({"molecule_id": ["b", "a", "b"], "spectrum_id": ["s1", "s2", "s3"]}).to_parquet(spectra)
    train = tmp_path / "train.parquet"
    train.touch()
    monkeypatch.delenv("KAGGLE_IS_COMPETITION_RERUN", raising=False)
    monkeypatch.setenv("CASMI_REPLAY_DIR", "")
    source = SETUP.replace("__REPLAY_SHA__", repr(hashlib.sha256(spectra.read_bytes()).hexdigest()))
    source = source.replace("__N_SPECTRA__", "3").replace("__N_MOLECULES__", "2")
    scope = {"os": os, "hashlib": hashlib, "ROOT": tmp_path, "INPUT": replay, "COMP": tmp_path, "pd": pd}

    exec(source, scope)  # noqa: S102 - Exercise the locally generated notebook setup.

    template = pd.read_csv(tmp_path / "exp012-input" / "sample_submission.csv")
    assert template.molecule_id.tolist() == ["a", "b"]


def test_replay_postflight_exports_both_rankings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output = tmp_path / "exp012"
    output.mkdir()
    test = pd.DataFrame({
        "molecule_id": ["q1"], "adduct": ["[M+H]+"], "precursor_mz": [100.0],
        "ms2_mzs": [[20.0, 40.0, 60.0]], "ms2_normalized_intensities": [[1.0, 0.5, 0.3]],
    })
    test.to_parquet(tmp_path / "test.parquet")
    test.assign(normalized_smiles="CCO", ingest_lib="mona", ms2_mzs=[[20.001, 40.001, 60.001]]).to_parquet(
        tmp_path / "train.parquet"
    )
    (output / "pre-e180x.csv").write_text("molecule_id,smiles\nq1,CCO;CC\n")
    (tmp_path / "submission.csv").write_text("molecule_id,smiles\nq1,CC;OCC\n")
    for name, receipt in {
        "execution_receipt.json": {"mode": "casmi22_replay", "is_full_run": True, "processed_molecules": 1},
        "v43_execution_receipt.json": {"placeholder_rows": 0, "processed_ids": ["q1"]},
        "e180x_audit.json": {"status": "applied"},
    }.items():
        (tmp_path / name).write_text(json.dumps(receipt))
    monkeypatch.setattr(sys, "path", sys.path.copy())
    payloads = {name: compressed((ROOT / "src" / name).read_text()) for name in FILES}
    code = POSTFLIGHT.replace("__REPLAY_CODE__", repr(payloads)).replace("__N_MOLECULES__", "1")
    scope = {
        "ROOT": tmp_path, "COMP": tmp_path, "EXP012_OUTPUT": output, "SAMPLE_IDS": ["q1"],
        "FROZEN_SHA256": "fixture", "NB_T0": time.time(),
        "base64": base64, "json": json, "lzma": lzma, "shutil": shutil, "sys": sys, "time": time,
    }

    exec(code, scope)  # noqa: S102 - Exercise the locally generated notebook export.

    assert pd.read_csv(output / "stock.csv").smiles.tolist() == ["CC;OCC"]
    assert pd.read_csv(output / "protected.csv").smiles.tolist() == ["OCC;CC"]
    assert json.loads((output / "run-receipt.json").read_text())["promotions"] == 1
