import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.analog import Analog, analog_scores, retrieve_analogs
from src.metrics import canonicalize_smiles
from src.models import QuerySpectrum
from src.validate_analog_transfer import select_transfer_panel
from src.validate_analogs import _fold_hash, compare
from src.validate_retrieval import identity_fold


def test_shifted_neighbors_exclude_held_out_identities_sources_and_exact_copies(
    tmp_path: Path,
) -> None:
    def reference(
        smiles: str, precursor: float, peaks: list[float], *, source: str = "reference",
        adduct: str = "[M+H]+",
    ) -> dict:
        return {
            "normalized_smiles": smiles, "ingest_lib": source, "adduct": adduct,
            "precursor_mz": precursor, "ms2_mzs": peaks,
            "ms2_normalized_intensities": [1.0] * len(peaks),
        }

    held_out, neighbor = canonicalize_smiles("CCO"), canonicalize_smiles("CCCO")
    pq.write_table(pa.Table.from_pylist([
        reference("OCC", 110, [30, 50, 70]),
        reference("CCCO", 110, [30, 50, 70]),
        reference("CCN", 110, [30, 50, 70], source="query"),
        reference("CCCC", 100, [20, 40, 60]),
        reference("CCS", 110, [30, 50, 70], adduct="[M-H]-"),
        reference("CNC", 110, [30, 50]),
        reference("CCF", 160, [80, 100, 120]),
    ]), tmp_path / "train.parquet")
    query = QuerySpectrum.from_row("[M+H]+", 100, [20, 40, 60], [1.0, 1.0, 1.0])

    evidence, counts = retrieve_analogs(
        {held_out: [query]}, tmp_path, excluded_keys=frozenset({held_out}), excluded_library="query",
    )

    assert set(evidence[held_out]) == {neighbor}
    assert evidence[held_out][neighbor].similarity == pytest.approx(1)
    assert counts["held_out_identity_hits_excluded"] == counts["exact_copy_rows_excluded"] == 1


def test_analog_ranker_can_promote_past_the_original_top_25(tmp_path: Path) -> None:
    truth_key = canonicalize_smiles("CCO")
    analog_key = canonicalize_smiles("CCCO")
    truth = pd.DataFrame({"molecule_id": [truth_key], "smiles": ["CCO"], "fold": [2]})
    catalog, evidence, output = (tmp_path / folder for folder in ("catalog", "evidence", "ranked"))
    catalog.mkdir()
    evidence.mkdir()
    decoys = ["C" * size for size in range(1, 26)]
    candidates = [*decoys, "CCO"]
    pd.DataFrame({
        "molecule_id": truth_key, "candidate_key": [canonicalize_smiles(s) for s in candidates],
        "smiles": candidates, "mass_rank": range(1, 27),
    }).to_parquet(catalog / "catalog_shortlists.parquet", index=False)
    pd.DataFrame({"molecule_id": [truth_key], "smiles": [";".join(decoys)]}).to_csv(
        catalog / "catalog.csv", index=False,
    )
    truth.to_csv(catalog / "truth.csv", index=False)
    (catalog / "catalog_inputs.json").write_text(json.dumps({"train_sha256": "train"}))
    (evidence / "analog_inputs.json").write_text(json.dumps({
        "train_sha256": "train", "fold_sha256": _fold_hash(truth),
    }))
    pd.DataFrame({
        "molecule_id": [truth_key], "analog_key": [analog_key], "smiles": ["CCCO"], "similarity": [0.9],
    }).to_parquet(evidence / "analog_evidence.parquet", index=False)

    summary = compare(catalog, evidence, output)
    ranked = pd.read_parquet(output / "analog_shortlists.parquet")

    assert summary.iloc[0]["recall25_gains"] == 1
    assert ranked.loc[ranked["candidate_key"].eq(truth_key), "analog_rank"].item() <= 25
    assert set(ranked["mass_rank"]) == set(range(1, 27))
    assert analog_scores(candidates, []) == [0.0] * 26
    assert analog_scores(["CCO", "C"], [Analog(0.9, "CCCO")])[0] > 0


def test_transfer_panel_excludes_development_aliases_and_caps_spectra(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("src.validate_analog_transfer.PANEL_SIZE", 2)
    source = {
        "ingest_lib": "riken", "adduct": "[M+H]+", "precursor_mz": 301.0,
        "ms2_mzs": [30.0, 40.0, 50.0], "ms2_normalized_intensities": [1.0, 0.4, 0.5],
    }
    rows = [
        {**source, "normalized_smiles": "OCC"},
        {**source, "normalized_smiles": "CCN", "adduct": "unknown"},
        {**source, "normalized_smiles": "CCF", "ingest_lib": "gnps"},
        {**source, "normalized_smiles": "CCCS"},
    ]
    rows.extend({**source, "normalized_smiles": "CCCO", "ms2_mzs": [30.0, 40.0, 50.0 + i]} for i in range(7))
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "train.parquet")
    development = frozenset({canonicalize_smiles("CCO")})

    spectra, panel = select_transfer_panel(tmp_path, development)

    assert set(panel["smiles"]) == {"CCCS", "CCCO"}
    assert panel["smiles"].value_counts().to_dict() == {"CCCO": 5, "CCCS": 1}
    assert len(spectra) == 6
    assert (panel["fold"] == panel["molecule_id"].map(identity_fold)).all()
