"""Compare a training-library spectral analog ranker with fixed COCONUT mass ordering."""

import argparse
import json
import time
from collections import defaultdict
from hashlib import file_digest, sha256
from pathlib import Path

import pandas as pd

from .analog import Analog, ranked_analog_scores, retrieve_analogs
from .metrics import MAX_RANK
from .models import QuerySpectrum
from .utils import RAW_DIR
from .validate_ranking import compare_rankings
from .validate_retrieval import FOLD_VERSION, QUERY_LIBRARY, query_panel

NEIGHBOR_COLUMNS = ["molecule_id", "analog_key", "similarity", "smiles"]


def _fold_hash(truth: pd.DataFrame) -> str:
    manifest = truth[["molecule_id", "fold"]].sort_values("molecule_id")
    return sha256(manifest.to_csv(index=False, lineterminator="\n").encode()).hexdigest()


def build_evidence(
    data_dir: Path, output: Path, *,
    query_data: tuple[list[QuerySpectrum], pd.DataFrame] | None = None,
    query_library: str = QUERY_LIBRARY,
    extra_excluded_keys: frozenset[str] = frozenset(),
) -> None:
    """Cache spectral analog identities after excluding the entire labeled panel."""
    start = time.monotonic()
    spectra, panel = query_panel(data_dir) if query_data is None else query_data
    truth = panel.drop_duplicates("molecule_id").sort_values("molecule_id")
    grouped: dict[str, list[QuerySpectrum]] = defaultdict(list)
    for key, spectrum in zip(panel["molecule_id"], spectra):
        grouped[key].append(spectrum)
    print(f"Retrieving analogs for {len(grouped):,} molecules / {len(panel):,} spectra.", flush=True)
    forbidden = frozenset(grouped) | extra_excluded_keys
    neighbors, counts = retrieve_analogs(grouped, data_dir, excluded_keys=forbidden, excluded_library=query_library)
    if any(forbidden.intersection(entries) for entries in neighbors.values()):
        raise RuntimeError("Excluded identity retained in the analog reference index")
    rows = pd.DataFrame.from_records(
        ((query, key, analog.similarity, analog.smiles)
         for query, entries in sorted(neighbors.items())
         for key, analog in sorted(entries.items(), key=lambda item: (-item[1].similarity, item[0]))),
        columns=NEIGHBOR_COLUMNS,
    )
    with (data_dir / "train.parquet").open("rb") as source:
        train_sha = file_digest(source, "sha256").hexdigest()
    receipt = {
        "train_sha256": train_sha,
        "fold_version": FOLD_VERSION,
        "fold_sha256": _fold_hash(truth),
        "excluded_identities": len(forbidden),
        "excluded_library": query_library,
        "queries_with_analogs": int(rows["molecule_id"].nunique()),
        "counts": dict(counts),
        "wall_seconds": round(time.monotonic() - start, 2),
    }
    output.mkdir(parents=True, exist_ok=True)
    truth.to_csv(output / "truth.csv", index=False)
    rows.to_parquet(output / "analog_evidence.parquet", index=False)
    (output / "analog_inputs.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2), flush=True)


def group_reference_analogs(neighbors: pd.DataFrame) -> dict[str, list[Analog]]:
    """Load the recorded order of each query's reference analogs."""
    return {
        key: [Analog(score, smiles) for score, smiles in group[["similarity", "smiles"]].itertuples(
            index=False, name=None,
        )]
        for key, group in neighbors.groupby("molecule_id")
    }


def compare(catalog_dir: Path, evidence_dir: Path, output: Path) -> pd.DataFrame:
    """Rank the original full shortlist for each query and score the top 25."""
    truth_path = catalog_dir / "truth.csv"
    truth = pd.read_csv(truth_path, dtype={"molecule_id": str})
    catalog_inputs = json.loads((catalog_dir / "catalog_inputs.json").read_text())
    evidence_inputs = json.loads((evidence_dir / "analog_inputs.json").read_text())
    if (catalog_inputs["train_sha256"] != evidence_inputs["train_sha256"]
            or _fold_hash(truth) != evidence_inputs["fold_sha256"]):
        raise ValueError("Catalog shortlists and analog evidence have different data or folds")
    shortlists = pd.read_parquet(catalog_dir / "catalog_shortlists.parquet")
    neighbors = pd.read_parquet(evidence_dir / "analog_evidence.parquet")
    query_ids = set(truth["molecule_id"])
    if query_ids & set(neighbors["analog_key"]):
        raise ValueError("Held-out identity present in cached analog evidence")
    if shortlists.duplicated(["molecule_id", "candidate_key"]).any():
        raise ValueError("Duplicate candidate identity in a cached catalog shortlist")
    if (set(shortlists["molecule_id"]) | set(neighbors["molecule_id"])) - query_ids:
        raise ValueError("Cached candidate or analog evidence contains an unknown query")

    grouped = group_reference_analogs(neighbors)
    prediction = dict.fromkeys(truth["molecule_id"], "")
    mass_control = prediction.copy()
    ranked_lists = []
    for key, group in shortlists.groupby("molecule_id"):
        group = group.sort_values("mass_rank")
        if group["mass_rank"].tolist() != list(range(1, len(group) + 1)):
            raise ValueError(f"Noncontiguous mass ranks for query {key}")
        mass_control[key] = ";".join(group["smiles"].iloc[:MAX_RANK])
        analogs = grouped.get(key, [])
        scored = ranked_analog_scores(group["smiles"].tolist(), analogs)
        group = group.iloc[[index for index, _ in scored]].copy()
        group["analog_score"] = [score for _, score in scored]
        group["analog_rank"] = range(1, len(group) + 1)
        ranked_lists.append(group)
        prediction[key] = ";".join(group["smiles"].iloc[:MAX_RANK])

    control_path = catalog_dir / "catalog.csv"
    stored_control = pd.read_csv(control_path, dtype=str, keep_default_na=False)
    control = stored_control.set_index("molecule_id")["smiles"]
    if control.index.has_duplicates or control.to_dict() != mass_control:
        raise ValueError("Mass control differs from the first 25 ranks of the fixed shortlists")
    output.mkdir(parents=True, exist_ok=True)
    prediction_path = output / "analog.csv"
    pd.DataFrame(prediction.items(), columns=["molecule_id", "smiles"]).to_csv(prediction_path, index=False)
    ranks_path = output / "analog_shortlists.parquet"
    ranked = pd.concat(ranked_lists, ignore_index=True) if ranked_lists else shortlists.assign(
        analog_score=pd.Series(dtype=float), analog_rank=pd.Series(dtype=int),
    )
    ranked.to_parquet(ranks_path, index=False)
    groups_path = output / "analog_groups.csv"
    pd.DataFrame({
        "molecule_id": truth["molecule_id"],
        "group": truth["molecule_id"].map(lambda key: "has_analogs" if key in grouped else "no_analogs"),
    }).to_csv(groups_path, index=False)
    summary, details = compare_rankings(
        truth_path, control_path, {"spectral_analog": prediction_path}, groups_path=groups_path,
    )
    summary.to_csv(output / "summary.csv", index=False)
    details.to_parquet(output / "paired.parquet", index=False)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    evidence = commands.add_parser("evidence", help="Scan the training library and save analog neighbors")
    evidence.add_argument("--data-dir", type=Path, default=RAW_DIR)
    evidence.add_argument("--output", type=Path, required=True)
    rank = commands.add_parser("rank", help="Rerank and compare the cached catalog shortlists")
    rank.add_argument("--catalog", type=Path, required=True)
    rank.add_argument("--evidence", type=Path, required=True)
    rank.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "evidence":
        build_evidence(args.data_dir, args.output)
    else:
        print(compare(args.catalog, args.evidence, args.output).to_string(index=False))


if __name__ == "__main__":
    main()
