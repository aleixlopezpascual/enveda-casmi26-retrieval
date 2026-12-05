"""Build a submission from the mounted test spectra using the retrieval baseline."""

import argparse
from collections import defaultdict
from pathlib import Path

import pandas as pd

from .data import open_spectra
from .models import QuerySpectrum, Ranking, SPECTRUM_COLUMNS, rank_candidates, retrieve
from .utils import PROCESSED_DIR, RAW_DIR


def predict(directory: Path, method: Ranking) -> pd.DataFrame:
    with open_spectra("test", directory) as spectra:
        rows = spectra.read(columns=["molecule_id", *SPECTRUM_COLUMNS]).to_pylist()

    queries = [QuerySpectrum.from_row(*(row[col] for col in SPECTRUM_COLUMNS)) for row in rows]
    evidence = retrieve(queries, directory)
    by_molecule = defaultdict(list)
    for row, candidates in zip(rows, evidence):
        by_molecule[row["molecule_id"]].append(candidates)

    predictions = []
    missing = []
    for molecule_id, spectra in sorted(by_molecule.items()):
        ranked = rank_candidates(spectra, method)
        if ranked:
            predictions.append((molecule_id, ";".join(smiles for _, smiles in ranked)))
        else:
            missing.append(molecule_id)
    if missing:
        raise ValueError(
            f"No library candidates for {len(missing)} of {len(by_molecule)} molecules. "
            f"Add a catalog fallback before submission. Example missing IDs: {missing[:5]}"
        )
    if not predictions:
        raise ValueError("The mounted test file has no molecule IDs")
    return pd.DataFrame(predictions, columns=["molecule_id", "smiles"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--output", type=Path, default=PROCESSED_DIR / "submission.csv")
    parser.add_argument("--method", required=True, choices=("max", "rrf", "dual_rrf"))
    args = parser.parse_args()
    predictions = predict(args.data_dir, args.method)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output, index=False)
    print(f"Wrote {len(predictions):,} molecule predictions to {args.output}")


if __name__ == "__main__":
    main()
