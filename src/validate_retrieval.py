"""Benchmark fixed retrieval variants on the Enveda natural-product query library."""

import argparse
from collections import defaultdict
from functools import cache
from hashlib import blake2b, sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc

from .data import open_spectra
from .metrics import canonicalize_smiles, mrr_at_25
from .models import SPECTRUM_COLUMNS, QuerySpectrum, rank_candidates, retrieve
from .utils import PROCESSED_DIR, RAW_DIR

QUERY_LIBRARY = "enveda-np-examples"
FOLD_VERSION = "blake2b-scorer-key-seed42-v1"
N_FOLDS = 5
METHODS = ("max", "rrf", "dual_rrf")


def identity_fold(key: str) -> int:
    """Map a scorer identity to its fixed seed-42 fold."""
    return int.from_bytes(blake2b(f"42:{key}".encode(), digest_size=8).digest(), "big") % N_FOLDS


def query_panel(directory: Path) -> tuple[list[QuerySpectrum], pd.DataFrame]:
    columns = ["ingest_lib", "normalized_smiles", *SPECTRUM_COLUMNS]
    queries = []
    records = []
    structure_key = cache(canonicalize_smiles)
    with open_spectra("train", directory) as file:
        for group_id in range(file.num_row_groups):
            stats = file.metadata.row_group(group_id).column(0).statistics
            if (file.schema_arrow.names[0] == "ingest_lib" and stats and stats.has_min_max
                    and not stats.min <= QUERY_LIBRARY <= stats.max):
                continue
            batch = file.read_row_group(group_id, columns=columns)
            panel = batch.filter(pc.equal(batch["ingest_lib"], QUERY_LIBRARY))
            for row in panel.to_pylist():
                smiles = row["normalized_smiles"]
                key = structure_key(smiles)
                if key is None:
                    raise ValueError("Validation panel contains an invalid structure")
                queries.append(QuerySpectrum.from_row(*(row[col] for col in SPECTRUM_COLUMNS)))
                records.append((key, smiles, identity_fold(key)))
    if not records:
        raise ValueError(f"Training Parquet contains no {QUERY_LIBRARY} spectra")
    return queries, pd.DataFrame(records, columns=["molecule_id", "smiles", "fold"])


def benchmark(directory: Path, output: Path) -> pd.DataFrame:
    queries, panel = query_panel(directory)
    solution = panel.drop_duplicates("molecule_id").reset_index(drop=True)
    fold_ids = {
        fold: frozenset(group["molecule_id"]) for fold, group in solution.groupby("fold")
    }
    print(f"Scoring {len(panel):,} spectra across {len(solution):,} molecules.", flush=True)

    evidence = retrieve(
        queries, directory, excluded_library=QUERY_LIBRARY, drop_exact_query_spectra=True
    )
    grouped = defaultdict(list)
    for molecule_id, retrievable in zip(panel["molecule_id"], evidence):
        grouped[molecule_id].append(retrievable)

    rows = []
    for molecule_id, smiles, fold in solution.itertuples(index=False, name=None):
        spectra = grouped[molecule_id]
        reachable = any(molecule_id in spectrum for spectrum in spectra)
        for regime, excluded in (("library", frozenset()), ("identity_holdout", fold_ids[fold])):
            for method in METHODS:
                ranked = rank_candidates(spectra, method, excluded_keys=excluded)
                rank = next((i for i, (key, _) in enumerate(ranked, 1) if key == molecule_id), 0)
                rows.append({
                    "molecule_id": molecule_id, "fold": fold, "regime": regime,
                    "method": method, "answer": smiles,
                    "smiles": ";".join(candidate for _, candidate in ranked),
                    "reference_reachable": reachable and regime == "library",
                    "first_rank": rank, "reciprocal_rank": 1 / rank if rank else 0.0,
                })

    results = pd.DataFrame(rows)
    summary = []
    for (regime, method), cohort in results.groupby(["regime", "method"], sort=False):
        submitted = cohort.loc[cohort["smiles"].ne(""), ["molecule_id", "smiles"]]
        official = mrr_at_25(solution, submitted) if len(submitted) else 0.0
        if not np.isclose(official, cohort["reciprocal_rank"].mean(), atol=1e-12, rtol=0):
            raise RuntimeError(f"Rank diagnostics disagree with the scorer for {regime}/{method}")
        summaries = {
            "pooled": cohort,
            "reference_reachable": cohort[cohort["reference_reachable"]],
        }
        summaries.update({f"fold_{fold}": part for fold, part in cohort.groupby("fold")})
        for slice_name, part in summaries.items():
            if part.empty:
                continue
            summary.append({
                "regime": regime, "method": method, "slice": slice_name,
                "n": len(part), "mrr_at_25": part["reciprocal_rank"].mean(),
                "top_1": part["first_rank"].eq(1).mean(),
                "recall_at_25": part["first_rank"].gt(0).mean(),
            })

    output.mkdir(parents=True, exist_ok=True)
    results.to_parquet(output / "predictions.parquet", index=False)
    fold_manifest = solution[["molecule_id", "fold"]].sort_values("molecule_id")
    fold_manifest.to_csv(output / "folds.csv", index=False)
    fingerprint = sha256(fold_manifest.to_csv(index=False, lineterminator="\n").encode())
    print(f"Folds {FOLD_VERSION}, SHA256 {fingerprint.hexdigest()}")
    metrics = pd.DataFrame(summary)
    metrics.to_csv(output / "metrics.csv", index=False)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--output", type=Path, default=PROCESSED_DIR / "EXP-001")
    args = parser.parse_args()
    results = benchmark(args.data_dir, args.output)
    print(results.loc[results["slice"].isin(["pooled", "reference_reachable"])].to_string(index=False))


if __name__ == "__main__":
    main()
