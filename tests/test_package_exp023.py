"""Check final inference when the optional reranker is skipped or candidates alias."""

import hashlib
import json
import os
import time
from pathlib import Path

import pandas as pd
import pytest

from scripts.package_exp012 import ROOT
from scripts.package_exp023 import POSTFLIGHT
from scripts.validate_exp023 import check_rows


def _export(
    tmp_path: Path, fields: list[str], *, complete: bool = True, late: bool = False
) -> pd.DataFrame:
    ids = ["001", "m2"]
    pred = pd.DataFrame({"molecule_id": ids, "smiles": fields})
    pred.to_csv(tmp_path / "submission.csv", index=False)
    proof = {
        "placeholder_rows": 0,
        "processed_ids": ids if complete else ids[:1],
        "engine2_lists": 0,
        "engine2_nonempty": 0,
    }
    execution = {
        "mode": "submission",
        "is_full_run": True,
        "source_adaptations": [30, 32, 48, 50],
        "processed_molecules": len(ids),
    }
    (tmp_path / "execution_receipt.json").write_text(json.dumps(execution))
    (tmp_path / "v43_execution_receipt.json").write_text(json.dumps(proof))
    queries = pd.DataFrame({"molecule_id": ["m2", "001", "001"]})
    scope = {
        "pd": pd,
        "time": time,
        "json": json,
        "hashlib": hashlib,
        "os": os,
        "ROOT": tmp_path,
        "NB_T0": time.time(),
        "C2_ARM": "a",
        "C2_LIB_GUARD": 0.825,
        "C2_CAP": 15,
        "SAMPLE_IDS": ids,
        "_exp_ids": queries,
    }
    if late:
        for k in ("C2_ARM", "C2_CAP", "C2_LIB_GUARD"):
            del scope[k]
        scope["NB_T0"] = time.time() - 7.6 * 3600
    code = POSTFLIGHT.replace("__METRIC__", repr((ROOT / "src/metrics.py").read_text()))
    exec(compile(code.replace("__POLICY__", "'banany'"), "export", "exec"), scope)  # noqa: S102
    return pd.read_csv(tmp_path / "submission.csv", dtype=str)


def test_reduced_export(tmp_path: Path) -> None:
    frame = _export(tmp_path, ["CCO;OCC;CCN", "C[C@H](N)O;C[C@@H](N)O"])
    assert frame.molecule_id.to_list() == ["001", "m2"]
    assert frame.smiles.to_list() == ["CCO;CCN", "C[C@H](N)O"]
    proof = json.loads((tmp_path / "exp023-proof.json").read_text())
    assert proof["removed"] == 2 and proof["swaps"] is None
    assert (
        proof["sha256"]
        == hashlib.sha256((tmp_path / "submission.csv").read_bytes()).hexdigest()
    )


def test_reduced_export_requires_evidence(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Empty valid shortlist"):
        _export(tmp_path, ["", "CO"])
    with pytest.raises(AssertionError):
        _export(tmp_path, ["CN", "CO"], complete=False)


def test_export_after_skipping_entire_c2_cell(tmp_path: Path) -> None:
    frame = _export(tmp_path, ["CO;OC", "C"], late=True)
    assert frame.smiles.to_list() == ["CO", "C"]


def test_downloaded_example_uses_scorer_identities() -> None:
    frame = pd.DataFrame({"molecule_id": ["001"], "smiles": ["CCO;CCN"]})
    assert check_rows(frame, {"001"}) == [2]
    with pytest.raises(ValueError, match="coverage"):
        check_rows(frame, {"001", "002"})
    for field in ("CCO;OCC", "C[C@H](N)O;C[C@@H](N)O", "O;", "C1C", "C;" * 25 + "O"):
        with pytest.raises(ValueError, match="001"):
            check_rows(frame.assign(smiles=field), {"001"})
