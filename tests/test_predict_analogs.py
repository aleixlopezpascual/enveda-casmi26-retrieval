import csv
import gzip
import io
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcExactMolWt

from src.metrics import canonicalize_smiles
from src.models import QuerySpectrum
from src.predict_analogs import direct_promotions, predict, promote_direct, verify_submission
from src.validate_catalog import PROTON


@pytest.mark.parametrize("use_chebi", [False, True])
def test_offline_prediction_uses_mounted_ids_and_rescues_empty_catalog(
    tmp_path: Path, use_chebi: bool,
) -> None:
    ethanol = Chem.MolFromSmiles("CCO")
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["ExactMolecularWeight", "MolBlock"])
    writer.writerow([CalcExactMolWt(ethanol), Chem.MolToMolBlock(ethanol)])
    archive = tmp_path / "catalog.zip"
    with ZipFile(archive, "w") as bundle:
        bundle.writestr("export.csv", buffer.getvalue())
    spectrum = {
        "adduct": "[M+H]+", "ms2_mzs": [15.0, 20.0, 25.0],
        "ms2_normalized_intensities": [1.0, 0.5, 0.3],
    }
    rescue = {**spectrum, "precursor_mz": 100.0}
    pq.write_table(pa.Table.from_pylist([
        {**rescue, "normalized_smiles": "CCN", "ingest_lib": "reference"},
    ]), tmp_path / "train.parquet")
    queries = [
        {**rescue, "molecule_id": "002"},
        {**spectrum, "precursor_mz": CalcExactMolWt(ethanol) + PROTON, "molecule_id": "001"},
        {**spectrum, "precursor_mz": CalcExactMolWt(ethanol) + PROTON + 0.04, "molecule_id": "004"},
        {**spectrum, "precursor_mz": CalcExactMolWt(ethanol) + 0.02, "adduct": "unknown", "molecule_id": "005"},
    ]
    expected = [{"molecule_id": key, "smiles": value} for key, value in (
        ("001", "CCO"), ("002", "CCN"), ("004", "CCO"), ("005", "CCO"),
    )]
    chebi = None
    if use_chebi:
        propane = Chem.MolFromSmiles("CCC")
        chebi = tmp_path / "chebi.sdf.gz"
        with gzip.open(chebi, "wt") as sdf:
            sdf.write(Chem.MolToMolBlock(propane) + "$$$$\n")
        queries.append({**spectrum, "precursor_mz": CalcExactMolWt(propane) + PROTON, "molecule_id": "003"})
        expected.insert(2, {"molecule_id": "003", "smiles": "CCC"})
    pq.write_table(pa.Table.from_pylist(queries), tmp_path / "test.parquet")
    output = tmp_path / "submission.csv"

    profile = predict(tmp_path, archive, output, workers=2, chebi=chebi)

    assert profile["coconut_coverage"] == profile["direct_library_rescues"] == 1
    assert profile["approximate_catalog_rescues"] == 2
    assert profile["catalog_coverage"] == 1 + use_chebi
    assert profile["chebi_candidate_additions"] == int(use_chebi)
    assert ("chebi_sha256" in profile) is use_chebi
    assert pd.read_csv(output, dtype=str).to_dict("records") == expected
    assert output.with_suffix(".profile.json").is_file()
    with output.open("a") as handle:
        handle.write("006,CCO;OCC\n")
    with pytest.raises(ValueError, match="Invalid candidate list"):
        verify_submission(output, {row["molecule_id"] for row in expected} | {"006"})


def test_submission_validation_rejects_a_missing_mounted_id(tmp_path: Path) -> None:
    output = tmp_path / "submission.csv"
    output.write_text("molecule_id,smiles\n001,C\n")
    with pytest.raises(ValueError, match="do not match"):
        verify_submission(output, {"001", "002"})


def test_direct_promotion_requires_unique_noncopy_support(tmp_path: Path) -> None:
    peaks = [20.0, 30.0, 40.0, 50.0]
    intensity = [1.0, 0.8, 0.7, 0.6]
    query = QuerySpectrum.from_row("[M+H]+", 100.0, peaks, intensity)
    reference = {"adduct": query.adduct, "precursor_mz": query.precursor, "ms2_mzs": peaks,
                 "ms2_normalized_intensities": [1.0, 0.79, 0.7, 0.6], "ingest_lib": "reference"}
    rows = [
        {**reference, "normalized_smiles": "CCO"},
        {**reference, "normalized_smiles": "CCN", "ms2_normalized_intensities": intensity},
        {**reference, "normalized_smiles": "CCC", "ingest_lib": "enveda-180"},
        {**reference, "normalized_smiles": "CCCC", "ms2_mzs": peaks[:3],
         "ms2_normalized_intensities": reference["ms2_normalized_intensities"][:3]},
    ]
    train = tmp_path / "train.parquet"
    pq.write_table(pa.Table.from_pylist(rows), train)
    key = canonicalize_smiles("CCO")
    assert direct_promotions({"query": [query]}, tmp_path) == {"query": (key, "CCO")}
    assert promote_direct([("other", "CCN"), (key, "OCC")], (key, "CCO")) == [(key, "OCC"), ("other", "CCN")]

    rows.append({**reference, "normalized_smiles": "CCN"})
    pq.write_table(pa.Table.from_pylist(rows), train)
    assert direct_promotions({"query": [query]}, tmp_path) == {}
