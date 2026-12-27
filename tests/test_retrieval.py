from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.metrics import canonicalize_smiles
from src.models import QuerySpectrum, rank_candidates, retrieve
from src.predict_retrieval import predict


@pytest.mark.parametrize("precursor", [0.0, float("nan"), float("inf")])
def test_spectrum_rejects_bad_precursor(precursor: float) -> None:
    with pytest.raises(ValueError, match="positive and finite"):
        QuerySpectrum.from_row("[M+H]+", precursor, [30.0], [1.0])


def test_spectrum_rejects_misaligned_peaks() -> None:
    with pytest.raises(ValueError, match="aligned"):
        QuerySpectrum.from_row("[M+H]+", 100.0, [30.0, 40.0], [1.0])
    assert QuerySpectrum.from_row("[M+H]+", 100.0, [], []).fragments[0].size == 0


def test_retrieval_excludes_query_library_exact_copies_and_outside_mass(tmp_path: Path) -> None:
    rows = [
        ("query", "CCO", "[M+H]+", 100.0, [40.0, 30.0], [0.5, 1.0]),
        ("reference", "CCO", "[M+H]+", 100.0, [30.0, 40.0], [1.0, 0.5]),
        ("reference", "CCC", "[M+H]+", 100.0, [30.0, 50.0], [1.0, 0.5]),
        ("reference", "CCN", "[M+H]+", 100.1, [30.0, 50.0], [1.0, 0.5]),
        ("reference", "CCN", "[M-H]-", 100.0, [30.0, 50.0], [1.0, 0.5]),
    ]
    columns = [
        "ingest_lib", "normalized_smiles", "adduct", "precursor_mz",
        "ms2_mzs", "ms2_normalized_intensities",
    ]
    pq.write_table(pa.Table.from_pylist([dict(zip(columns, row)) for row in rows]), tmp_path / "train.parquet")

    query = QuerySpectrum.from_row("[M+H]+", 100.0, [30.0, 40.0], [1.0, 0.5])
    result = retrieve([query], tmp_path, excluded_library="query", drop_exact_query_spectra=True)
    key = canonicalize_smiles("CCC")
    assert set(result[0]) == {key}
    assert rank_candidates(result, "rrf") == [(key, "CCC")]
    assert rank_candidates(result, "rrf", excluded_keys=frozenset({key})) == []


def test_rank_fusion_counts_independent_spectra_and_deduplicates_structure() -> None:
    spectra = [
        {"a": (1.0, 1.0, "CCO"), "b": (0.8, 0.8, "CCC")},
        {"a": (0.0, 0.0, "OCC"), "b": (0.8, 0.8, "CCC")},
    ]
    assert [key for key, _ in rank_candidates(spectra, "max")] == ["a", "b"]
    assert [key for key, _ in rank_candidates(spectra, "dual_rrf")] == ["b", "a"]


def test_prediction_pools_runtime_ids_and_requires_coverage(tmp_path: Path) -> None:
    row = {
        "adduct": "[M+H]+", "precursor_mz": 100.0,
        "ms2_mzs": [30.0, 40.0], "ms2_normalized_intensities": [1.0, 0.5],
    }
    reference = {**row, "ingest_lib": "reference", "normalized_smiles": "CCO"}
    pq.write_table(pa.Table.from_pylist([reference]), tmp_path / "train.parquet")
    test = [{**row, "molecule_id": "m_runtime"}]
    pq.write_table(pa.Table.from_pylist(test * 2), tmp_path / "test.parquet")
    assert predict(tmp_path, "max").to_dict("records") == [
        {"molecule_id": "m_runtime", "smiles": "CCO"}
    ]

    test[0]["precursor_mz"] = 125.0
    pq.write_table(pa.Table.from_pylist(test), tmp_path / "test.parquet")
    with pytest.raises(ValueError, match="No library candidates"):
        predict(tmp_path, "max")
