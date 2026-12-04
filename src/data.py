"""Open the competition files for column projection and bounded reads."""

from pathlib import Path
from typing import Literal

import pandas as pd
from pyarrow.parquet import ParquetFile

from .utils import RAW_DIR


def open_spectra(
    split: Literal["train", "test"], directory: Path = RAW_DIR
) -> ParquetFile:
    """Open a spectrum table for metadata access and batch iteration."""
    if split not in ("train", "test"):
        raise ValueError(f"Unknown split: {split!r}")
    return ParquetFile(directory / f"{split}.parquet")


def load_sample_submission(directory: Path = RAW_DIR) -> pd.DataFrame:
    """Read the published submission template as text columns."""
    return pd.read_csv(
        directory / "sample_submission.csv",
        dtype={"molecule_id": str, "smiles": str},
        keep_default_na=False,
    )
