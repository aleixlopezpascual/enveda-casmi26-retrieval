"""Compare a fixed leader lock and a small ChEBI tail insertion on an audited panel."""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd

from .analog import ranked_analog_scores, retrieve_analogs
from .metrics import COLUMNS, MAX_RANK
from .models import SPECTRUM_COLUMNS, QuerySpectrum
from .utils import PROCESSED_DIR, RAW_DIR
from .validate_analog_transfer import select_transfer_panel
from .validate_catalog import (
    catalog_candidates,
    chebi_candidates,
    neutral_mass,
    union_shortlists,
)
from .validate_leader_lock import lock_leaders
from .validate_ranking import compare_rankings


def read_panel(panel: Path) -> dict[str, list[QuerySpectrum]]:
    queries: dict[str, list[QuerySpectrum]] = defaultdict(list)
    spectra = pd.read_parquet(panel / "queries.parquet", columns=["molecule_id", *SPECTRUM_COLUMNS])
    for key, *row in spectra.itertuples(index=False, name=None):
        queries[key].append(QuerySpectrum.from_row(*row))
    return queries


def source_holdout(source: str, data: Path, processed: Path, output: Path) -> dict[str, list[QuerySpectrum]]:
    earlier = ("EXP-005/catalog", "EXP-006/transfer/catalog", "EXP-007/candidates")
    excluded = frozenset(key for name in earlier
                         for key in pd.read_csv(processed / name / "truth.csv", dtype=str)["molecule_id"])
    spectra, panel = select_transfer_panel(data, excluded, query_source=source, panel_size=50)
    scorer_keys = sorted(panel["molecule_id"].unique())
    aliases = {key: f"panel_{index:03d}" for index, key in enumerate(scorer_keys, start=1)}
    label = panel.drop_duplicates("molecule_id").rename(columns={"molecule_id": "scorer_key"}).copy()
    label["molecule_id"] = label["scorer_key"].map(aliases)
    output.mkdir(parents=True, exist_ok=True)
    label.to_csv(output / "truth.csv", index=False)
    grouped: dict[str, list[QuerySpectrum]] = defaultdict(list)
    for key, spectrum in zip(panel["molecule_id"], spectra):
        grouped[aliases[key]].append(spectrum)
    return grouped


def validate_proxy(
    queries: dict[str, list[QuerySpectrum]], truth_path: Path, coconut: Path, chebi: Path, data: Path,
    output: Path, *, workers: int, excluded_library: str,
) -> None:
    start = time.monotonic()
    truth = pd.read_csv(truth_path, dtype=str)
    scorer_keys = dict(zip(truth["molecule_id"], truth["scorer_key"]))
    if set(queries) != scorer_keys.keys() or len(queries) != len(truth):
        raise ValueError("Query spectra and label manifest disagree on the panel")

    masses = {key: neutral_mass(spectra) for key, spectra in queries.items()}
    baseline_pool, coconut_counts = catalog_candidates(coconut, masses, workers=workers)
    additional, chebi_counts = chebi_candidates(chebi, masses)
    print(f"Catalogs complete for {len(queries)} molecules. Retrieving fold-safe analogs.", flush=True)
    analogs, analog_counts = retrieve_analogs(queries, data, excluded_keys=frozenset(scorer_keys.values()),
                                            excluded_library=excluded_library)
    rows: dict[str, list[tuple[str, str]]] = {name: [] for name in ("early", "baseline", "tail")}
    coverage = []
    for key, candidates in sorted(baseline_pool.items()):
        merged = union_shortlists(candidates, additional[key])
        original_keys = {candidate for candidate, _ in candidates}
        evidence = [item for _, item in sorted(analogs[key].items(), key=lambda entry: (-entry[1].similarity, entry[0]))]
        baseline = [candidates[index] for index, _ in ranked_analog_scores([value for _, value in candidates], evidence)[:MAX_RANK]]
        joint = ranked_analog_scores([value for _, value in merged], evidence)[:MAX_RANK]
        tail = [merged[index] for index, _ in joint if merged[index][0] not in original_keys][:2]
        for name, guesses in (("early", candidates[:MAX_RANK]), ("baseline", baseline),
                              ("tail", baseline[:MAX_RANK - len(tail)] + tail)):
            rows[name].append((key, ";".join(value for _, value in guesses)))
        coverage.append((key, scorer_keys[key] in original_keys,
                         any(candidate == scorer_keys[key] for candidate, _ in merged), len(tail)))

    frames = {name: pd.DataFrame(entries, columns=COLUMNS).set_index("molecule_id", drop=False)
              for name, entries in rows.items()}
    frames["lock"], lock_audit = lock_leaders(frames["early"], frames["baseline"])
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in frames.items():
        frame.to_csv(output / f"{name}.csv", index=False)
    details = pd.DataFrame(coverage, columns=["molecule_id", "truth_in_coconut", "truth_in_catalog_union", "tail_inserts"])
    details = details.merge(lock_audit, on="molecule_id", validate="one_to_one")
    summary, paired = compare_rankings(truth_path, output / "baseline.csv", {
        "mass_order": output / "early.csv", "leader_lock": output / "lock.csv", "chebi_tail": output / "tail.csv",
    })
    summary.to_csv(output / "summary.csv", index=False)
    paired.merge(details, on="molecule_id", validate="many_to_one").to_csv(output / "paired.csv", index=False)
    profile = {
        "molecules": len(queries), "spectra": sum(map(len, queries.values())), "excluded_library": excluded_library,
        "excluded_identities": len(scorer_keys), "coconut_coverage": int(details["truth_in_coconut"].sum()),
        "union_coverage": int(details["truth_in_catalog_union"].sum()), "lock_changes": int(details["lock_changed"].sum()),
        "tail_affected": int(details["tail_inserts"].gt(0).sum()), "coconut_rows": dict(coconut_counts),
        "chebi_rows": dict(chebi_counts), "analog_counts": dict(analog_counts),
        "wall_seconds": round(time.monotonic() - start, 2),
    }
    (output / "profile.json").write_text(json.dumps(profile, indent=2) + "\n")
    print(summary.loc[summary["slice"].eq("pooled")].to_string(index=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--panel", type=Path)
    inputs.add_argument("--source")
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--coconut", required=True, type=Path)
    parser.add_argument("--chebi", required=True, type=Path)
    parser.add_argument("--data-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", default=4, type=int)
    args = parser.parse_args()
    queries = read_panel(args.panel) if args.panel else source_holdout(args.source, args.data_dir, args.processed_dir, args.output)
    truth_path = (args.panel or args.output) / "truth.csv"
    validate_proxy(queries, truth_path, args.coconut, args.chebi, args.data_dir, args.output, workers=args.workers,
                   excluded_library=args.source or "massbank")


if __name__ == "__main__":
    main()
