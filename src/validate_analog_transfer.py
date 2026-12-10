"""Evaluate the frozen analog ranker on an independent RIKEN identity panel."""

import argparse
import json
from collections import defaultdict
from functools import cache
from hashlib import blake2b
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
from pyarrow.parquet import ParquetFile

from .data import open_spectra
from .metrics import canonicalize_smiles
from .models import SPECTRUM_COLUMNS, QuerySpectrum
from .utils import RAW_DIR
from .validate_analogs import build_evidence, compare
from .validate_catalog import ADDUCT_SHIFT, benchmark
from .validate_retrieval import identity_fold, query_panel

TRANSFER_SOURCE = "riken"
PANEL_SIZE = 250
MAX_QUERY_SPECTRA = 5
NEUTRAL_MASS_BAND = (250.0, 450.0)


def _source_groups(file: ParquetFile, query_source: str) -> list[int]:
    groups = []
    for index in range(file.num_row_groups):
        stats = file.metadata.row_group(index).column(0).statistics
        if (file.schema_arrow.names[0] != "ingest_lib" or stats is None or not stats.has_min_max
                or stats.min <= query_source <= stats.max):
            groups.append(index)
    return groups


def _eligible(table: pa.Table, query_source: str) -> pa.Table:
    source = table.filter(pc.equal(table["ingest_lib"], query_source))
    precursor = source["precursor_mz"].to_numpy()
    adducts = source["adduct"].to_numpy()
    keep = np.zeros(len(source), dtype=bool)
    for adduct, shift in ADDUCT_SHIFT.items():
        low, high = NEUTRAL_MASS_BAND
        keep |= (adducts == adduct) & (precursor >= low + shift) & (precursor <= high + shift)
    return source.filter(pa.array(keep))


def select_transfer_panel(
    directory: Path, development_keys: frozenset[str], *, query_source: str = TRANSFER_SOURCE,
    panel_size: int | None = None,
) -> tuple[list[QuerySpectrum], pd.DataFrame]:
    """Take a seed-42 catalog-blind sample from the held-out source."""
    panel_size = PANEL_SIZE if panel_size is None else panel_size
    if panel_size < 1:
        raise ValueError("Panel size must be positive")
    selected: dict[str, str] = {}
    project = ["ingest_lib", "normalized_smiles", "adduct", "precursor_mz"]
    structure_key = cache(canonicalize_smiles)
    with open_spectra("train", directory) as file:
        groups = _source_groups(file, query_source)
        inputs = set()
        for group in groups:
            rows = _eligible(file.read_row_group(group, columns=project), query_source)
            inputs.update(smiles for smiles in rows["normalized_smiles"].unique().to_pylist() if smiles)
        choices = np.random.default_rng(42).permutation(sorted(inputs))
        observed_keys = set(development_keys)
        for smiles in choices:
            key = structure_key(smiles)
            if key is not None and key not in observed_keys:
                selected[smiles] = key
                observed_keys.add(key)
            if len(selected) == panel_size:
                break
        if len(selected) != panel_size:
            raise ValueError(f"Only {len(selected)} independent {query_source} structures available")

        spectra_by_smiles: dict[str, dict[bytes, QuerySpectrum]] = defaultdict(dict)
        projected = ["ingest_lib", "normalized_smiles", *SPECTRUM_COLUMNS]
        for group in groups:
            rows = file.read_row_group(group, columns=projected)
            rows = rows.filter(pc.is_in(rows["normalized_smiles"], value_set=pa.array(list(selected))))
            for row in _eligible(rows, query_source).to_pylist():
                spectrum = QuerySpectrum.from_row(*(row[col] for col in SPECTRUM_COLUMNS))
                spectra_by_smiles[row["normalized_smiles"]].setdefault(spectrum.fingerprint, spectrum)

    queries = []
    records = []
    for smiles, key in sorted(selected.items(), key=lambda item: item[1]):
        spectra = spectra_by_smiles[smiles]
        if not spectra:
            raise ValueError(f"Selected {query_source} identity {key} has no eligible spectra")
        order = sorted(spectra, key=lambda fingerprint: blake2b(b"42:" + fingerprint, digest_size=16).digest())
        for fingerprint in order[:MAX_QUERY_SPECTRA]:
            queries.append(spectra[fingerprint])
            records.append((key, smiles, identity_fold(key)))
    return queries, pd.DataFrame(records, columns=["molecule_id", "smiles", "fold"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("catalog", "evidence", "rank"))
    parser.add_argument("--data-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--catalog-workers", type=int, default=1)
    args = parser.parse_args()
    if args.stage == "rank":
        summary = compare(args.output / "catalog", args.output / "evidence", args.output / "ranked")
        print(summary.to_string(index=False))
        return
    if args.stage == "catalog" and args.archive is None:
        parser.error("catalog requires --archive")

    _, development = query_panel(args.data_dir)
    development_keys = frozenset(development["molecule_id"])
    query_data = select_transfer_panel(args.data_dir, development_keys)
    spectra, panel = query_data
    print(f"Selected {panel['molecule_id'].nunique()} independent {TRANSFER_SOURCE} identities / {len(spectra)} spectra.", flush=True)
    if args.stage == "catalog":
        output = args.output / "catalog"
        output.mkdir(parents=True, exist_ok=True)
        stats = {"source": TRANSFER_SOURCE, "spectra": len(spectra), "identities": int(panel["molecule_id"].nunique())}
        (output / "panel.json").write_text(json.dumps(stats, indent=2) + "\n")
        print(benchmark(args.archive, args.data_dir, output, query_data=query_data, workers=args.catalog_workers).to_string(index=False))
    else:
        build_evidence(args.data_dir, args.output / "evidence", query_data=query_data,
                       query_library=TRANSFER_SOURCE, extra_excluded_keys=development_keys)


if __name__ == "__main__":
    main()
