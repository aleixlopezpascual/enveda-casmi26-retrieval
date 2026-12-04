from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.data import load_sample_submission, open_spectra


def test_open_spectra_reads_parquet_metadata_and_batches(tmp_path: Path) -> None:
    table = pa.table({"molecule_id": ["m_example"], "ms2_mzs": [[50.0, 51.0]]})
    pq.write_table(table, tmp_path / "test.parquet")

    with open_spectra("test", tmp_path) as spectra:
        assert spectra.metadata.num_rows == 1
        batch = next(spectra.iter_batches(columns=["ms2_mzs"], batch_size=1))
        assert batch.to_pydict() == {"ms2_mzs": [[50.0, 51.0]]}


def test_open_spectra_rejects_unknown_split(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unknown split"):
        open_spectra("validation", tmp_path)


def test_load_sample_submission_preserves_csv_text(tmp_path: Path) -> None:
    (tmp_path / "sample_submission.csv").write_text(
        "molecule_id,smiles\n0001,CCO;CCC\n", encoding="utf-8"
    )

    result = load_sample_submission(tmp_path)
    assert result.to_dict("records") == [{"molecule_id": "0001", "smiles": "CCO;CCC"}]
