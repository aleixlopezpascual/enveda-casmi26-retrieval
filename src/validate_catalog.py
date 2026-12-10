"""Measure mass-filtered COCONUT coverage on the fixed labeled query panel."""

import argparse
import csv
import gzip
import io
import json
from collections import Counter, defaultdict
from collections.abc import Iterator
from hashlib import file_digest
from multiprocessing import get_context
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem.rdMolDescriptors import CalcExactMolWt

from .metrics import MAX_RANK, canonicalize_smiles, first_correct_ranks
from .models import MATCH_PPM, QuerySpectrum
from .utils import RAW_DIR
from .validate_retrieval import query_panel

PROTON = 1.007276466621
WATER = 18.010564684
ADDUCT_SHIFT = {
    "[M+H]+": PROTON,
    "[M-H]-": -PROTON,
    "[M+CH2O2-H]-": 46.005479304 - PROTON,
    "[M+NH4]+": 17.026549101 + PROTON,
    "[M+Na]+": 22.989220702,
    "[M-H2O+H]+": PROTON - WATER,
    "[M+K]+": 38.963157906,
    "[M-2H2O+H]+": PROTON - 2 * WATER,
    "[M+Cl]-": 34.969401262,
    "[M-H2O-H]-": -WATER - PROTON,
}
RESCUE_PPM = 20_000.0


def neutral_masses_by_adduct(spectra: list[QuerySpectrum]) -> dict[str, float]:
    """Return the median neutral mass for each supported singly charged adduct."""
    masses_by_adduct: dict[str, list[float]] = defaultdict(list)
    for spectrum in spectra:
        shift = ADDUCT_SHIFT.get(spectrum.adduct)
        if shift is None or not np.isfinite(spectrum.precursor) or spectrum.precursor <= 0:
            continue
        masses_by_adduct[spectrum.adduct].append(spectrum.precursor - shift)
    return {adduct: float(np.median(masses)) for adduct, masses in masses_by_adduct.items()}


def neutral_mass(spectra: list[QuerySpectrum]) -> float:
    """Estimate neutral mass with equal weight per supported singly charged adduct."""
    medians = neutral_masses_by_adduct(spectra)
    if not medians:
        return float("nan")
    return float(np.median(list(medians.values())))


def catalog_candidates(
    archive: Path, query_masses: dict[str, float], *, workers: int = 1,
    ppm_overrides: dict[str, float] | None = None,
) -> tuple[dict[str, list[tuple[str, str]]], Counter[str]]:
    """Return scorer-keyed candidates ordered by mass error, with no truncation."""
    if workers < 1:
        raise ValueError("Catalog workers must be positive")
    targets = sorted((mass, key) for key, mass in query_masses.items() if np.isfinite(mass) and mass > 0)
    masses = np.array([mass for mass, _ in targets], dtype=np.float64)
    overrides = ppm_overrides or {}
    if overrides.keys() - query_masses.keys() or any(not 0 < ppm < 1_000_000 for ppm in overrides.values()):
        raise ValueError("Catalog tolerances must be positive, finite, and refer to existing mass targets")
    tolerance = np.array([overrides.get(key, MATCH_PPM) for _, key in targets]) / 1_000_000
    lo, hi = masses * (1 - tolerance), masses * (1 + tolerance)
    # A common outer tolerance keeps both boundary arrays sorted for binary search.
    outer = tolerance.max(initial=0)
    outer_lo, outer_hi = masses * (1 - outer), masses * (1 + outer)
    found: list[dict[str, tuple[float, str]]] = [{} for _ in targets]
    counts: Counter[str] = Counter()

    def matching_rows(rows: csv.DictReader) -> Iterator[tuple[int, int, str]]:
        for row in rows:
            counts["catalog_rows"] += 1
            try:
                listed_mass = float(row["ExactMolecularWeight"])
            except (ValueError, TypeError):
                counts["invalid_listed_mass"] += 1
                continue
            if not np.isfinite(listed_mass) or listed_mass <= 0:
                counts["invalid_listed_mass"] += 1
                continue
            # The export rounds masses to five decimals.
            start = np.searchsorted(outer_hi, listed_mass - 0.000006, side="left")
            stop = np.searchsorted(outer_lo, listed_mass + 0.000006, side="right")
            if start < stop:
                counts["listed_mass_window_rows"] += 1
                yield int(start), int(stop), row["MolBlock"] or ""

    def collect(rows: Iterator[tuple[int, int, float, str, str, str]]) -> None:
        for start, stop, exact_mass, key, smiles, error in rows:
            if error:
                counts[error] += 1
                continue
            for i in range(start, stop):
                if lo[i] <= exact_mass <= hi[i]:
                    evidence = (abs(masses[i] - exact_mass), smiles)
                    found[i][key] = min(evidence, found[i].get(key, evidence))

    with ZipFile(archive) as bundle:
        csv_names = [name for name in bundle.namelist() if name.endswith(".csv")]
        if len(csv_names) != 1:
            raise ValueError(f"{archive} must contain exactly one catalog CSV")
        with bundle.open(csv_names[0]) as stream:
            rows = csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig", newline=""))
            if not {"ExactMolecularWeight", "MolBlock"}.issubset(rows.fieldnames or []):
                raise ValueError(f"{archive} is missing ExactMolecularWeight or MolBlock")
            selected = matching_rows(rows)
            if workers == 1:
                collect(map(_decode_catalog_row, selected))
            else:
                with get_context("spawn").Pool(workers) as pool:
                    collect(pool.imap(_decode_catalog_row, selected, chunksize=32))

    ranked: dict[str, list[tuple[str, str]]] = {key: [] for key in query_masses}
    for (_, query), entries in zip(targets, found):
        order = sorted(entries, key=lambda key: (entries[key][0], key))
        ranked[query] = [(key, entries[key][1]) for key in order]
    return ranked, counts


def _decode_catalog_row(row: tuple[int, int, str]) -> tuple[int, int, float, str, str, str]:
    start, stop, mol_block = row
    with rdBase.BlockLogs():
        molecule = Chem.MolFromMolBlock(mol_block)
        if molecule is None or Chem.GetFormalCharge(molecule) or len(Chem.GetMolFrags(molecule)) != 1:
            return start, stop, 0.0, "", "", "invalid_or_nonneutral_window_rows"
        exact_mass = CalcExactMolWt(molecule)
        smiles = Chem.MolToSmiles(molecule)
        key = canonicalize_smiles(smiles)
    return start, stop, exact_mass, key or "", smiles, "" if key else "invalid_scoring_key"


def union_shortlists(*lists: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Append new identities in source order while retaining each first representative."""
    unique = {}
    for candidates in lists:
        for key, smiles in candidates:
            unique.setdefault(key, smiles)
    return list(unique.items())


def rescue_catalog_candidates(
    archive: Path, queries: dict[str, list[QuerySpectrum]], *, workers: int = 1,
) -> dict[str, list[tuple[str, str]]]:
    """Rank approximate-mass matches only for molecules with no primary candidates."""
    if not queries:
        return {}
    hypotheses: dict[str, list[tuple[str, float]]] = {}
    for key, spectra in queries.items():
        adduct_masses = [mass for mass in neutral_masses_by_adduct(spectra).values() if np.isfinite(mass) and mass > 0]
        if adduct_masses:
            masses = {*adduct_masses, float(np.median(adduct_masses))}
        else:
            # Use the observed precursor without guessing an adduct.
            precursors = [spectrum.precursor for spectrum in spectra
                          if np.isfinite(spectrum.precursor) and spectrum.precursor > 0]
            masses = {float(np.median(precursors))} if precursors else set()
        hypotheses[key] = [(f"{key}:{index}", mass) for index, mass in enumerate(sorted(masses))]
    targets = {label: mass for entries in hypotheses.values() for label, mass in entries}
    if not targets:
        return {key: [] for key in queries}
    candidates, _ = catalog_candidates(
        archive, targets, workers=workers, ppm_overrides=dict.fromkeys(targets, RESCUE_PPM),
    )
    output = {}
    for key, entries in hypotheses.items():
        ranked: dict[str, tuple[float, str]] = {}
        for label, mass in entries:
            # A structure ranked below 25 in every window cannot reach the merged top 25.
            for candidate, smiles in candidates[label][:MAX_RANK]:
                exact_mass = CalcExactMolWt(Chem.MolFromSmiles(smiles))
                score = (abs(exact_mass - mass) / mass, smiles)
                ranked[candidate] = min(ranked.get(candidate, score), score)
        best = sorted(ranked, key=lambda candidate: (ranked[candidate][0], candidate))[:MAX_RANK]
        output[key] = [(candidate, ranked[candidate][1]) for candidate in best]
    return output


def chebi_candidates(
    archive: Path, query_masses: dict[str, float],
) -> tuple[dict[str, list[tuple[str, str]]], Counter[str]]:
    """Match the ChEBI structure-only SDF against the original neutral-mass windows."""
    targets = sorted((mass, key) for key, mass in query_masses.items() if np.isfinite(mass) and mass > 0)
    masses = np.array([mass for mass, _ in targets], dtype=np.float64)
    lo, hi = masses * (1 - MATCH_PPM / 1e6), masses * (1 + MATCH_PPM / 1e6)
    selected: list[dict[str, tuple[float, str]]] = [{} for _ in targets]
    counts: Counter[str] = Counter()
    with gzip.open(archive, "rb") as source, rdBase.BlockLogs():
        for molecule in Chem.ForwardSDMolSupplier(source):
            counts["rows"] += 1
            if molecule is None or Chem.GetFormalCharge(molecule) or len(Chem.GetMolFrags(molecule)) != 1:
                counts["invalid_or_nonneutral_rows"] += 1
                continue
            mass = CalcExactMolWt(molecule)
            start = np.searchsorted(hi, mass, side="left")
            stop = np.searchsorted(lo, mass, side="right")
            if start >= stop:
                continue
            counts["window_rows"] += 1
            smiles = Chem.MolToSmiles(molecule)
            key = canonicalize_smiles(smiles)
            if key is None:
                counts["invalid_scoring_key"] += 1
                continue
            for i in range(start, stop):
                evidence = (abs(masses[i] - mass), smiles)
                selected[i][key] = min(evidence, selected[i].get(key, evidence))
    ranked: dict[str, list[tuple[str, str]]] = {key: [] for key in query_masses}
    for (_, query), entries in zip(targets, selected):
        order = sorted(entries, key=lambda key: (entries[key][0], key))
        ranked[query] = [(key, entries[key][1]) for key in order]
    return ranked, counts


def benchmark(
    archive: Path, data_dir: Path, output: Path, *,
    query_data: tuple[list[QuerySpectrum], pd.DataFrame] | None = None,
    workers: int = 1,
) -> pd.DataFrame:
    spectra, panel = query_panel(data_dir) if query_data is None else query_data
    queries: dict[str, list[QuerySpectrum]] = defaultdict(list)
    for key, spectrum in zip(panel["molecule_id"], spectra):
        queries[key].append(spectrum)
    masses = {key: neutral_mass(group) for key, group in queries.items()}
    candidates, counts = catalog_candidates(archive, masses, workers=workers)
    solution = panel.drop_duplicates("molecule_id").sort_values("molecule_id")
    rows = []
    for key, _, fold in solution.itertuples(index=False, name=None):
        matches = candidates[key]
        rank = next((i for i, (candidate, _) in enumerate(matches, 1) if candidate == key), 0)
        rows.append({
            "molecule_id": key, "fold": fold, "neutral_mass": masses[key],
            "pre_truncation_count": len(matches), "mass_rank": rank,
            "smiles": ";".join(smiles for _, smiles in matches[:MAX_RANK]),
        })
    results = pd.DataFrame(rows)
    output.mkdir(parents=True, exist_ok=True)
    solution.to_csv(output / "truth.csv", index=False)
    shortlists = pd.DataFrame.from_records(
        ((query, rank, candidate, smiles)
         for query, matches in candidates.items()
         for rank, (candidate, smiles) in enumerate(matches, 1)),
        columns=["molecule_id", "mass_rank", "candidate_key", "smiles"],
    )
    shortlists.to_parquet(output / "catalog_shortlists.parquet", index=False)
    inputs = {}
    for name, path in (("catalog", archive), ("train", data_dir / "train.parquet")):
        with path.open("rb") as source:
            inputs[f"{name}_sha256"] = file_digest(source, "sha256").hexdigest()
    (output / "catalog_inputs.json").write_text(json.dumps(inputs, indent=2) + "\n")
    submitted = results.loc[results["smiles"].ne(""), ["molecule_id", "smiles"]]
    scoring_ranks = first_correct_ranks(solution, submitted, allow_empty=True)
    results["scoring_rank"] = results["molecule_id"].map(scoring_ranks)
    pooled = {"pooled": results}
    pooled.update({f"fold_{fold}": fold_rows for fold, fold_rows in results.groupby("fold")})
    summaries = []
    for name, group in pooled.items():
        ranks = group["scoring_rank"]
        score = sum(1 / rank for rank in ranks if rank) / len(group)
        summaries.append({
            "slice": name, "n": len(group), "mrr_at_25": score,
            "top_1": ranks.eq(1).mean(), "recall_at_25": ranks.gt(0).mean(),
            "pre_truncation_recall": group["mass_rank"].gt(0).mean(),
            "empty_lists": group["pre_truncation_count"].eq(0).sum(),
            "median_candidates": group["pre_truncation_count"].median(),
        })
    summary = pd.DataFrame(summaries)
    results.to_parquet(output / "catalog_predictions.parquet", index=False)
    results[["molecule_id", "smiles"]].to_csv(output / "catalog.csv", index=False)
    summary.to_csv(output / "catalog_metrics.csv", index=False)
    print(f"Catalog SHA-256 {inputs['catalog_sha256']}")
    print(dict(counts), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--catalog-workers", type=int, default=1)
    args = parser.parse_args()
    print(benchmark(args.archive, args.data_dir, args.output, workers=args.catalog_workers).to_string(index=False))


if __name__ == "__main__":
    main()
