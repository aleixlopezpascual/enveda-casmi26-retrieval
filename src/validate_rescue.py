"""Audit last-resort catalog coverage on the existing MassBank and RIKEN panels."""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd

from .metrics import COLUMNS, first_correct_ranks
from .models import Evidence, QuerySpectrum, rank_candidates, retrieve
from .utils import PROCESSED_DIR, RAW_DIR
from .validate_analog_transfer import select_transfer_panel
from .validate_catalog import chebi_candidates, neutral_mass, rescue_catalog_candidates


def audit(source: str, data: Path, coconut: Path, chebi: Path, results: Path, *, workers: int) -> None:
    start = time.monotonic()
    riken = results / "EXP-006/transfer/catalog"
    massbank = results / "EXP-007/candidates"
    natural_products = pd.read_csv(results / "EXP-005/catalog/truth.csv", dtype=str)
    riken_truth = pd.read_csv(riken / "truth.csv", dtype=str)
    massbank_truth = pd.read_csv(massbank / "truth.csv", dtype=str)
    held_out = frozenset(pd.concat([natural_products, riken_truth, massbank_truth])["molecule_id"])
    previous = set(natural_products["molecule_id"])
    truth = riken_truth
    if source == "massbank":
        previous.update(riken_truth["molecule_id"])
        truth = massbank_truth
        saved = pd.read_parquet(massbank / "shortlists.parquet", columns=["molecule_id", "arm"])
        covered = set(saved.loc[saved["arm"].eq("chebi"), "molecule_id"])
    else:
        saved = pd.read_parquet(riken / "catalog_shortlists.parquet", columns=["molecule_id"])
        covered = set(saved["molecule_id"])
    spectra, panel = select_transfer_panel(data, frozenset(previous), query_source=source)
    if not panel.drop_duplicates("molecule_id").astype(str).reset_index(drop=True).equals(truth):
        raise ValueError(f"{source} panel differs from the saved truth manifest")

    catalog_missing: dict[str, list[QuerySpectrum]] = defaultdict(list)
    for key, spectrum in zip(panel["molecule_id"], spectra):
        if key not in covered:
            catalog_missing[key].append(spectrum)
    if source == "riken":
        supplemental, _ = chebi_candidates(chebi, {key: neutral_mass(group) for key, group in catalog_missing.items()})
        catalog_missing = {key: group for key, group in catalog_missing.items() if not supplemental[key]}
    flat = [(key, spectrum) for key, group in catalog_missing.items() for spectrum in group]
    by_key: dict[str, list[Evidence]] = defaultdict(list)
    if flat:
        evidence = retrieve([spectrum for _, spectrum in flat], data, excluded_library=source, drop_exact_query_spectra=True)
        for (key, _), entry in zip(flat, evidence):
            by_key[key].append(entry)
    direct = {key: rank_candidates(entries, "rrf") for key, entries in by_key.items()}
    strict = {key: rank_candidates(entries, "rrf", excluded_keys=held_out) for key, entries in by_key.items()}
    needed = {key: group for key, group in catalog_missing.items() if not strict[key]}
    rescue_start = time.monotonic()
    recovered = rescue_catalog_candidates(coconut, needed, workers=workers)
    rescue_seconds = round(time.monotonic() - rescue_start, 2)

    output = results / "EXP-008" / source
    output.mkdir(parents=True, exist_ok=True)
    rows = [(key, ";".join(smiles for _, smiles in entries)) for key, entries in recovered.items()]
    guesses = pd.DataFrame(rows, columns=COLUMNS)
    ranks = first_correct_ranks(truth, guesses.loc[guesses["smiles"].ne("")], allow_empty=True)
    guesses["rank"] = guesses["molecule_id"].map(ranks)
    guesses["source_holdout_also_empty"] = guesses["molecule_id"].map(lambda key: not direct[key])
    guesses.to_csv(output / "rescues.csv", index=False)
    summary = {
        "source": source, "panel_size": len(truth), "catalog_empty": len(catalog_missing),
        "library_empty_source_holdout": sum(not entries for entries in direct.values()),
        "library_empty_identity_holdout": len(needed),
        "rescued": sum(bool(entries) for entries in recovered.values()),
        "truth_in_rescue_top25": sum(bool(ranks[key]) for key in recovered),
        "paired_mrr_delta_identity_holdout_whole_panel": sum(1 / rank for rank in ranks.values() if rank) / len(truth),
        "rescue_seconds": rescue_seconds, "wall_seconds": round(time.monotonic() - start, 2),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("massbank", "riken"))
    parser.add_argument("--data-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--results", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--coconut", type=Path, required=True)
    parser.add_argument("--chebi", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    audit(args.source, args.data_dir, args.coconut, args.chebi, args.results, workers=args.workers)


if __name__ == "__main__":
    main()
