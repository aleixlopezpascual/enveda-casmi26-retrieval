"""Compare independent mass-search and ChEBI coverage changes on MassBank."""

import argparse
import json
import time
from collections import defaultdict
from hashlib import file_digest
from pathlib import Path

import pandas as pd

from .analog import ranked_analog_scores
from .metrics import MAX_RANK
from .models import QuerySpectrum
from .utils import PROCESSED_DIR, RAW_DIR
from .validate_analog_transfer import select_transfer_panel
from .validate_analogs import _fold_hash, build_evidence, group_reference_analogs
from .validate_catalog import (
    catalog_candidates,
    chebi_candidates,
    neutral_mass,
    neutral_masses_by_adduct,
    union_shortlists,
)
from .validate_ranking import compare_rankings

SOURCE = "massbank"
WIDE_PPM = 20.0
ARMS = ("baseline", "mass_recovery", "chebi")
PRIOR_PANELS = (PROCESSED_DIR / "EXP-005/catalog/truth.csv", PROCESSED_DIR / "EXP-006/transfer/catalog/truth.csv")
SHORTLIST_COLUMNS = ["arm", "molecule_id", "input_rank", "candidate_key", "smiles"]


def _checksum(path: Path) -> str:
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def _previous_keys(paths: tuple[Path, ...]) -> frozenset[str]:
    return frozenset(key for path in paths for key in pd.read_csv(path, usecols=["molecule_id"], dtype=str)["molecule_id"])


def build_candidates(
    coconut: Path, chebi: Path, data_dir: Path, output: Path,
    query_data: tuple[list[QuerySpectrum], pd.DataFrame], *, workers: int,
) -> None:
    start = time.monotonic()
    spectra, panel = query_data
    queries: dict[str, list[QuerySpectrum]] = defaultdict(list)
    for key, spectrum in zip(panel["molecule_id"], spectra):
        queries[key].append(spectrum)
    mass = {key: neutral_mass(group) for key, group in queries.items()}
    targets = mass.copy()
    overrides = {}
    widen = {}
    hypotheses: dict[str, list[str]] = defaultdict(list)
    for key, group in queries.items():
        widen[key] = f"{key}:wide"
        targets[widen[key]] = mass[key]
        overrides[widen[key]] = WIDE_PPM
        for adduct, value in sorted(neutral_masses_by_adduct(group).items()):
            if value != mass[key]:
                name = f"{key}:{adduct}"
                targets[name] = value
                hypotheses[key].append(name)
    print(f"Searching COCONUT for {len(queries)} molecules with {len(targets)} mass targets.", flush=True)
    primary, coconut_counts = catalog_candidates(coconut, targets, workers=workers, ppm_overrides=overrides)
    print("COCONUT scan complete. Searching the ChEBI archive.", flush=True)
    added, chebi_counts = chebi_candidates(chebi, mass)
    rows = []
    for key in sorted(queries):
        baseline = primary[key]
        expanded = union_shortlists(baseline, primary[widen[key]], *(primary[name] for name in hypotheses[key]))
        supplement = union_shortlists(baseline, added[key])
        for name, candidates in zip(ARMS, (baseline, expanded, supplement)):
            rows.extend((name, key, rank, candidate, smiles) for rank, (candidate, smiles) in enumerate(candidates, 1))
    output.mkdir(parents=True, exist_ok=True)
    truth = panel.drop_duplicates("molecule_id").sort_values("molecule_id")
    truth.to_csv(output / "truth.csv", index=False)
    pd.DataFrame(rows, columns=SHORTLIST_COLUMNS).to_parquet(output / "shortlists.parquet", index=False)
    receipt = {
        "coconut_sha256": _checksum(coconut), "chebi_sha256": _checksum(chebi),
        "train_sha256": _checksum(data_dir / "train.parquet"), "fold_sha256": _fold_hash(truth),
        "queries": len(truth), "spectra": len(spectra), "source": SOURCE,
        "coconut_counts": dict(coconut_counts), "chebi_counts": dict(chebi_counts),
        "wall_seconds": round(time.monotonic() - start, 2),
    }
    (output / "candidate_inputs.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2), flush=True)


def compare_coverage(output: Path, previous_keys: frozenset[str]) -> pd.DataFrame:
    truth_path = output / "candidates/truth.csv"
    truth = pd.read_csv(truth_path, dtype={"molecule_id": str})
    catalogs = pd.read_parquet(output / "candidates/shortlists.parquet")
    neighbors = pd.read_parquet(output / "evidence/analog_evidence.parquet")
    candidate_inputs = json.loads((output / "candidates/candidate_inputs.json").read_text())
    analog_inputs = json.loads((output / "evidence/analog_inputs.json").read_text())
    if any(candidate_inputs[field] != analog_inputs[field] for field in ("train_sha256", "fold_sha256")):
        raise ValueError("Candidate and analog snapshots disagree on the training file or panel")
    ids = set(truth["molecule_id"])
    if ids & previous_keys or (ids | previous_keys).intersection(neighbors["analog_key"]):
        raise ValueError("Held-out identity found in the wrong panel or the analog reference cache")
    if catalogs.duplicated(["arm", "molecule_id", "candidate_key"]).any():
        raise ValueError("Duplicate candidate identity in a coverage arm")
    if (set(catalogs["molecule_id"]) | set(neighbors["molecule_id"])) - ids:
        raise ValueError("Unexpected query ID in the candidate or analog cache")
    grouped = group_reference_analogs(neighbors)
    ranked_dir = output / "ranked"
    ranked_dir.mkdir(parents=True, exist_ok=True)
    predictions = {}
    coverage = []
    ranked_rows = []
    for arm in ARMS:
        ranked = dict.fromkeys(truth["molecule_id"], "")
        lists = catalogs.loc[catalogs["arm"].eq(arm)]
        for key, shortlist in lists.groupby("molecule_id"):
            ordered = shortlist.sort_values("input_rank")
            smiles = ordered["smiles"].tolist()
            keys = ordered["candidate_key"].tolist()
            scores = ranked_analog_scores(smiles, grouped.get(key, []))
            ranked[key] = ";".join(smiles[index] for index, _ in scores[:MAX_RANK])
            ranked_rows.extend((arm, key, rank, keys[index], smiles[index], value)
                               for rank, (index, value) in enumerate(scores, 1))
        path = ranked_dir / f"{arm}.csv"
        pd.DataFrame(ranked.items(), columns=["molecule_id", "smiles"]).to_csv(path, index=False)
        predictions[arm] = path
        sizes = lists.groupby("molecule_id").size().reindex(truth["molecule_id"], fill_value=0)
        coverage.append({
            "arm": arm, "candidate_pairs": len(lists), "median_candidates": sizes.median(),
            "empty_lists": int(sizes.eq(0).sum()),
            "reachable_truths": int(lists["candidate_key"].eq(lists["molecule_id"]).sum()),
        })
    pd.DataFrame(coverage).to_csv(ranked_dir / "coverage.csv", index=False)
    pd.DataFrame(ranked_rows, columns=[*SHORTLIST_COLUMNS[:2], "analog_rank", *SHORTLIST_COLUMNS[3:], "analog_score"]).to_parquet(
        ranked_dir / "shortlists.parquet", index=False,
    )
    summary, paired = compare_rankings(truth_path, predictions["baseline"], {arm: predictions[arm] for arm in ARMS[1:]})
    summary.to_csv(ranked_dir / "summary.csv", index=False)
    paired.to_parquet(ranked_dir / "paired.parquet", index=False)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("candidates", "evidence", "rank"))
    parser.add_argument("--data-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prior-panel", type=Path, action="append")
    parser.add_argument("--coconut", type=Path)
    parser.add_argument("--chebi", type=Path)
    parser.add_argument("--catalog-workers", type=int, default=1)
    args = parser.parse_args()
    excluded = _previous_keys(tuple(args.prior_panel or PRIOR_PANELS))
    if args.stage == "rank":
        print(compare_coverage(args.output, excluded).to_string(index=False))
        return
    if args.stage == "candidates" and (args.coconut is None or args.chebi is None):
        parser.error("candidates requires --coconut and --chebi")
    panel = select_transfer_panel(args.data_dir, excluded, query_source=SOURCE)
    if args.stage == "evidence":
        build_evidence(args.data_dir, args.output / "evidence", query_data=panel,
                       query_library=SOURCE, extra_excluded_keys=excluded)
    else:
        build_candidates(args.coconut, args.chebi, args.data_dir, args.output / "candidates",
                         panel, workers=args.catalog_workers)


if __name__ == "__main__":
    main()
