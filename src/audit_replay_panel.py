"""Build a candidate replay panel and audit exact structure exposure in known corpora."""

import argparse
import csv
import json
import tarfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from hashlib import file_digest
from pathlib import Path

import numpy as np
import pandas as pd
from pyarrow.parquet import ParquetFile
from rdkit import rdBase

from .metrics import _heavy_atom_counts, canonicalize_smiles
from .validate_catalog import ADDUCT_SHIFT
from .validate_retrieval import identity_fold

Formula = tuple[tuple[str, int], ...]
REPLAY_LICENSES = {"CC0", "CC BY", "CC BY-SA", "CC BY-NC", "CC BY-NC-SA"}


def massbank_records(archive: Path) -> Iterator[dict[str, object]]:
    """Yield attributed, annotated natural-product LC–MS/MS records."""
    heavy_formula = cache(_heavy_atom_counts)
    scoring_key = cache(canonicalize_smiles)
    with tarfile.open(archive, "r|gz") as bundle:
        for entry in bundle:
            if not entry.isfile() or not entry.name.endswith(".txt"):
                continue
            stream = bundle.extractfile(entry)
            if stream is None:
                continue
            record = stream.read().decode("utf-8", errors="replace")
            if "AC$MASS_SPECTROMETRY: MS_TYPE MS2\n" not in record:
                continue
            notes, _, peak_table = record.partition("PK$PEAK:")
            lines = notes.splitlines()
            fields = dict(line.split(": ", 1) for line in lines if ": " in line)
            origin = fields.get("CH$COMPOUND_CLASS", "").partition(";")[0].strip().lower().replace("_", " ")
            if origin != "natural product":
                continue
            ions = dict(line.removeprefix("MS$FOCUSED_ION: ").partition(" ")[::2]
                        for line in lines if line.startswith("MS$FOCUSED_ION: "))
            adduct = ions.get("PRECURSOR_TYPE")
            if adduct not in {"[M+H]+", "[M-H]-"} or fields.get("LICENSE") not in REPLAY_LICENSES:
                continue
            if not fields.get("AC$INSTRUMENT_TYPE", "").startswith("LC-"):
                continue
            try:
                precursor = float(ions["PRECURSOR_M/Z"])
                neutral = precursor - ADDUCT_SHIFT[adduct]
                if not 157 <= neutral <= 1159:
                    continue
                peaks = np.asarray([line.split()[:2] for line in peak_table.splitlines()[1:] if line.startswith(" ")], dtype=float)
                if peaks.ndim != 2 or peaks.shape[0] < 3 or not np.isfinite(peaks).all() or peaks[:, 1].max() <= 0:
                    continue
                smiles = fields["CH$SMILES"]
                formula = heavy_formula(smiles)
                key = scoring_key(smiles)
            except (ValueError, KeyError):
                continue
            if not formula or not key:
                continue
            yield {"molecule_id": key, "smiles": smiles, "formula": formula, "adduct": adduct,
                   "precursor_mz": precursor, "ms2_mzs": peaks[:, 0].tolist(),
                   "ms2_normalized_intensities": (peaks[:, 1] / peaks[:, 1].max()).tolist(),
                   "spectrum_id": fields["ACCESSION"], "source": entry.name.split("/")[1],
                   "authors": fields.get("AUTHORS", ""), "license": fields["LICENSE"],
                   "instrument_type": fields["AC$INSTRUMENT_TYPE"], "record": entry.name}


def _scan_batch(job: tuple[list[str], set[Formula]]) -> tuple[set[str], int, int]:
    smiles, formulas = job
    keys = set()
    invalid = matching_formula = 0
    with rdBase.BlockLogs():
        for value in smiles:
            formula = _heavy_atom_counts(value)
            if not formula:
                invalid += 1
            elif formula in formulas:
                matching_formula += 1
                if key := canonicalize_smiles(value):
                    keys.add(key)
                else:
                    invalid += 1
    return keys, matching_formula, invalid


def exposure(smiles: Iterable[str], formulas: set[Formula], workers: int) -> tuple[set[str], dict[str, int]]:
    values = sorted(set(filter(None, smiles)))
    jobs = [(values[i:i + 512], formulas) for i in range(0, len(values), 512)]
    keys = set()
    eligible = invalid = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for found, matching, errors in pool.map(_scan_batch, jobs):
            keys.update(found)
            eligible += matching
            invalid += errors
    return keys, {"unique_smiles": len(values), "matching_formula": eligible, "invalid_in_scans": invalid}


def checksum(path: Path) -> str:
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def build_panel(massbank: Path, competition: Path, massspecgym: Path, output: Path, *, workers: int) -> dict[str, object]:
    with rdBase.BlockLogs():
        spectra = list(massbank_records(massbank))
    if not spectra:
        raise ValueError("No eligible MassBank spectra parsed")
    molecules = {row["molecule_id"]: row for row in spectra}
    formulas = {row["formula"] for row in molecules.values()}
    print(f"Auditing {len(molecules)} MassBank structures across {len(spectra)} spectra.", flush=True)
    with ParquetFile(competition) as train:
        train_smiles = train.read(columns=["normalized_smiles"])["normalized_smiles"].unique().to_pylist()
    comp_keys, comp_counts = exposure(train_smiles, formulas, workers)
    with massspecgym.open(newline="") as handle:
        gym_smiles = {row["smiles"] for row in csv.DictReader(handle, delimiter="\t")}
    gym_keys, gym_counts = exposure(gym_smiles, formulas, workers)
    eligible = sorted(set(molecules) - comp_keys - gym_keys)
    output.mkdir(parents=True, exist_ok=True)
    receipt = {"massbank_sha256": checksum(massbank), "competition_sha256": checksum(competition),
               "massspecgym_sha256": checksum(massspecgym), "massbank_eligible_keys_before_audit": len(molecules),
               "in_competition_train": len(set(molecules) & comp_keys), "in_massspecgym_v1": len(set(molecules) & gym_keys),
               "disjoint_from_both": len(eligible), "competition_scan": comp_counts, "massspecgym_scan": gym_counts,
               "full_EXP003_exposure": "Unresolved: historical engine ranker inputs and other pretrained corpora"}
    if not eligible:
        (output / "exposure.json").write_text(json.dumps(receipt, indent=2) + "\n")
        raise ValueError("No structures disjoint from both audited corpora")

    # Seeded selection uses identity and source only, before candidate generation.
    by_source: dict[str, list[str]] = defaultdict(list)
    for key in np.random.default_rng(42).permutation(eligible):
        by_source[molecules[key]["source"]].append(key)
    selected = []
    for index in range(max(map(len, by_source.values()))):
        selected.extend(keys[index] for _, keys in sorted(by_source.items()) if index < len(keys))
        if len(selected) >= 50:
            break
    selected = set(selected[:50])
    retained = pd.DataFrame([row for row in spectra if row["molecule_id"] in selected]).drop(columns="formula")
    retained = retained.sort_values("spectrum_id").groupby("molecule_id").head(5).sort_values(["molecule_id", "spectrum_id"])
    labels = retained[["molecule_id", "smiles"]].drop_duplicates("molecule_id").rename(columns={"molecule_id": "scorer_key"})
    labels["fold"] = labels["scorer_key"].map(identity_fold)
    opaque_ids = {key: f"mb_{i:04d}" for i, key in enumerate(sorted(selected), start=1)}
    labels["molecule_id"] = labels["scorer_key"].map(opaque_ids)
    retained["molecule_id"] = retained["molecule_id"].map(opaque_ids)
    query_columns = ["molecule_id", "spectrum_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
    retained[query_columns].to_parquet(output / "queries.parquet", index=False)
    retained[["molecule_id", "spectrum_id", "source", "authors", "license", "instrument_type", "record"]].to_csv(
        output / "attribution.csv", index=False,
    )
    labels.to_csv(output / "truth.csv", index=False)
    receipt.update(panel_keys=len(labels), panel_spectra=len(retained), source_spectra=dict(Counter(retained["source"])))
    (output / "exposure.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--massbank", required=True, type=Path)
    parser.add_argument("--competition", required=True, type=Path)
    parser.add_argument("--massspecgym", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", default=4, type=int)
    args = parser.parse_args()
    print(json.dumps(build_panel(args.massbank, args.competition, args.massspecgym, args.output, workers=args.workers), indent=2))


if __name__ == "__main__":
    main()
