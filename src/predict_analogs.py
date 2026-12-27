"""Build and verify an offline structure-catalog and spectral-analog submission."""

import argparse
import json
import resource
import sys
import time
from collections import defaultdict
from functools import cache
from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
from rdkit import rdBase

from .analog import ranked_analog_scores, retrieve_analogs
from .data import open_spectra
from .metrics import COLUMNS, MAX_RANK, canonicalize_smiles
from .models import SPECTRUM_COLUMNS, Evidence, QuerySpectrum, rank_candidates, retrieve
from .utils import RAW_DIR
from .validate_catalog import (
    catalog_candidates,
    chebi_candidates,
    neutral_mass,
    rescue_catalog_candidates,
    union_shortlists,
)

DIRECT_MIN_COSINE = 0.95
DIRECT_MIN_FRAGMENTS = 4
DIRECT_REFERENCE_EXCLUSIONS = ("enveda-180", "enveda-np-examples")


def _mounted_queries(directory: Path) -> dict[str, list[QuerySpectrum]]:
    queries: dict[str, list[QuerySpectrum]] = defaultdict(list)
    with open_spectra("test", directory) as spectra:
        for row in spectra.read(columns=["molecule_id", *SPECTRUM_COLUMNS]).to_pylist():
            molecule_id = row["molecule_id"]
            if not isinstance(molecule_id, str) or not molecule_id:
                raise ValueError("The mounted test file contains an invalid molecule ID")
            try:
                query = QuerySpectrum.from_row(*(row[col] for col in SPECTRUM_COLUMNS))
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid spectrum for mounted molecule {molecule_id!r}") from error
            queries[molecule_id].append(query)
    if not queries:
        raise ValueError("The mounted test file contains no molecules")
    return queries


def _library_rescue(
    queries: dict[str, list[QuerySpectrum]], directory: Path,
) -> dict[str, list[tuple[str, str]]]:
    if not queries:
        return {}
    flat = [(key, spectrum) for key, spectra in queries.items() for spectrum in spectra]
    grouped: dict[str, list[Evidence]] = defaultdict(list)
    for (key, _), evidence in zip(flat, retrieve([spectrum for _, spectrum in flat], directory)):
        grouped[key].append(evidence)
    return {key: rank_candidates(entries, "rrf") for key, entries in grouped.items()}


def direct_promotions(
    queries: dict[str, list[QuerySpectrum]], directory: Path, *,
    excluded_library: str | None = None, excluded_keys: frozenset[str] = frozenset(),
) -> dict[str, tuple[str, str]]:
    """Find molecules with one scorer identity supported by a strong independent match."""
    flat = [(key, spectrum) for key, spectra in queries.items() for spectrum in spectra]
    excluded = DIRECT_REFERENCE_EXCLUSIONS + ((excluded_library,) if excluded_library else ())
    evidence = retrieve(
        [spectrum for _, spectrum in flat], directory, excluded_library=excluded,
        drop_exact_query_spectra=True, minimum_fragment_matches=DIRECT_MIN_FRAGMENTS,
    )
    strong: dict[str, dict[str, str]] = defaultdict(dict)
    for (molecule_id, _), candidates in zip(flat, evidence, strict=True):
        for key, (cosine, _, smiles) in candidates.items():
            if cosine >= DIRECT_MIN_COSINE and key not in excluded_keys:
                matches = strong[molecule_id]
                matches[key] = min(smiles, matches.get(key, smiles))
    return {molecule_id: next(iter(matches.items())) for molecule_id, matches in strong.items() if len(matches) == 1}


def promote_direct(candidates: list[tuple[str, str]], leader: tuple[str, str]) -> list[tuple[str, str]]:
    """Move or insert one canonical identity and retain the order of the remaining candidates."""
    leader_key, _ = leader
    by_key = dict(candidates)
    head = (leader_key, by_key.get(leader_key, leader[1]))
    return [head, *(entry for entry in candidates if entry[0] != leader_key)][:MAX_RANK]


def verify_submission(path: Path, expected_ids: set[str]) -> None:
    """Verify CSV coverage, candidate counts and canonical uniqueness after serialization."""
    submission = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(submission.columns) != COLUMNS or submission["molecule_id"].duplicated().any():
        raise ValueError("Submission must have the two expected columns and unique molecule IDs")
    if set(submission["molecule_id"]) != expected_ids:
        raise ValueError("Submission IDs do not match the mounted test molecules")
    scoring_key = cache(canonicalize_smiles)
    with rdBase.BlockLogs():
        for molecule_id, field in submission.itertuples(index=False, name=None):
            guesses = field.split(";")
            keys = [scoring_key(guess) for guess in guesses]
            if not 1 <= len(keys) <= MAX_RANK or None in keys or len(set(keys)) != len(keys):
                raise ValueError(f"Invalid candidate list for mounted molecule {molecule_id!r}")


def _memory_mib(scope: int) -> float:
    rss = resource.getrusage(scope).ru_maxrss
    byte_count = rss if sys.platform == "darwin" else rss * 1024
    return round(byte_count / (1024 ** 2), 2)


def predict(
    directory: Path, archive: Path, output: Path, *, workers: int = 1, chebi: Path | None = None,
    promote_direct_matches: bool = False,
) -> dict[str, object]:
    start = time.monotonic()
    queries = _mounted_queries(directory)
    masses = {key: neutral_mass(group) for key, group in queries.items()}
    print(f"Building catalog shortlists for {len(queries)} mounted test molecules.", flush=True)
    catalog, catalog_counts = catalog_candidates(archive, masses, workers=workers)
    coconut_coverage = sum(bool(shortlist) for shortlist in catalog.values())
    chebi_counts = {}
    chebi_additions = 0
    if chebi is not None:
        supplemental, chebi_counts = chebi_candidates(chebi, masses)
        for key, shortlist in catalog.items():
            merged = union_shortlists(shortlist, supplemental[key])
            chebi_additions += len(merged) - len(shortlist)
            catalog[key] = merged
    catalog_seconds = time.monotonic() - start
    catalog_queries = {key: group for key, group in queries.items() if catalog[key]}
    missing = {key: group for key, group in queries.items() if not catalog[key]}
    print(f"Catalog covered {len(catalog_queries)} molecules. Starting the reference scan.", flush=True)
    analogs, analog_counts = retrieve_analogs(
        catalog_queries, directory, excluded_keys=frozenset(), excluded_library=None,
    ) if catalog_queries else ({}, {})
    analog_seconds = time.monotonic() - start - catalog_seconds
    rescued = _library_rescue(missing, directory)
    needs_rescue = {key: group for key, group in missing.items() if not rescued[key]}
    rescue_start = time.monotonic()
    approximate = rescue_catalog_candidates(archive, needs_rescue, workers=workers)
    rescue_seconds = time.monotonic() - rescue_start
    uncovered = sorted(key for key, candidates in approximate.items() if not candidates)
    if uncovered:
        raise ValueError(f"No valid candidates after catalog and library rescue for {len(uncovered)} molecules: {uncovered[:5]}")

    direct_start = time.monotonic()
    promotions = direct_promotions(queries, directory) if promote_direct_matches else {}
    direct_seconds = time.monotonic() - direct_start
    n_promoted = 0
    n_inserted = 0
    rows = []
    for key in sorted(queries):
        if catalog[key]:
            smiles = [value for _, value in catalog[key]]
            evidence = [analog for _, analog in sorted(
                analogs[key].items(), key=lambda item: (-item[1].similarity, item[0]),
            )]
            order = ranked_analog_scores(smiles, evidence)
            ranked = [catalog[key][index] for index, _ in order[:MAX_RANK]]
        else:
            ranked = rescued[key] or approximate[key]
        if key in promotions:
            revised = promote_direct(ranked, promotions[key])
            n_promoted += int(revised != ranked)
            n_inserted += int(revised[0][0] not in {identity for identity, _ in ranked})
            ranked = revised
        rows.append((key, ";".join(smiles for _, smiles in ranked)))

    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".csv", delete=False) as temporary:
        pending = Path(temporary.name)
    try:
        pd.DataFrame(rows, columns=COLUMNS).to_csv(pending, index=False)
        verify_submission(pending, set(queries))
        pending.replace(output)
    finally:
        pending.unlink(missing_ok=True)

    inputs = {}
    for name, path in (("catalog", archive), ("train", directory / "train.parquet"),
                       ("test", directory / "test.parquet"), ("submission", output)):
        with path.open("rb") as source:
            inputs[f"{name}_sha256"] = file_digest(source, "sha256").hexdigest()
    if chebi is not None:
        with chebi.open("rb") as source:
            inputs["chebi_sha256"] = file_digest(source, "sha256").hexdigest()
    sizes = [len(field.split(";")) for _, field in rows]
    receipt = {
        **inputs,
        "molecules": len(rows),
        "spectra": sum(len(group) for group in queries.values()),
        "coconut_coverage": coconut_coverage,
        "catalog_coverage": len(catalog_queries),
        "catalog_with_analogs": sum(bool(evidence) for evidence in analogs.values()),
        "direct_library_rescues": sum(bool(candidates) for candidates in rescued.values()),
        "approximate_catalog_rescues": sum(bool(candidates) for candidates in approximate.values()),
        "approximate_catalog_seconds": round(rescue_seconds, 2),
        "min_candidates": min(sizes),
        "max_candidates": max(sizes),
        "catalog_rows": dict(catalog_counts),
        "chebi_rows": dict(chebi_counts),
        "chebi_candidate_additions": chebi_additions,
        "analogs": dict(analog_counts),
        "catalog_workers": workers,
        "catalog_seconds": round(catalog_seconds, 2),
        "analog_seconds": round(analog_seconds, 2),
        "direct_promotion_enabled": promote_direct_matches,
        "direct_promotion_eligible": len(promotions),
        "direct_promotion_changed": n_promoted,
        "direct_promotion_inserted": n_inserted,
        "direct_promotion_seconds": round(direct_seconds, 2),
        "wall_seconds": round(time.monotonic() - start, 2),
        "parent_peak_rss_mib": _memory_mib(resource.RUSAGE_SELF),
        "max_child_peak_rss_mib": _memory_mib(resource.RUSAGE_CHILDREN),
    }
    output.with_suffix(".profile.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--chebi", type=Path, help="Optional pinned ChEBI structure-only SDF gzip")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--catalog-workers", type=int, default=1)
    parser.add_argument("--promote-direct-matches", action="store_true")
    args = parser.parse_args()
    receipt = predict(
        args.data_dir, args.archive, args.output, workers=args.catalog_workers, chebi=args.chebi,
        promote_direct_matches=args.promote_direct_matches,
    )
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
