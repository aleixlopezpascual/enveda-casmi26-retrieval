"""Replay fixed candidate-retention decisions with published merge rules and held-out scores."""

import argparse
import json
import time
from collections import defaultdict
from functools import cache
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase

from .analog import analog_scores, ranked_analog_scores, retrieve_analogs
from .leader_protection import STRONG_COSINE, promote_supported_leader
from .metrics import MAX_RANK, canonicalize_smiles
from .models import Evidence, QuerySpectrum, rank_candidates, retrieve
from .utils import PROCESSED_DIR, RAW_DIR
from .validate_analog_transfer import select_transfer_panel
from .validate_catalog import (
    catalog_candidates,
    chebi_candidates,
    neutral_mass,
    union_shortlists,
)
from .validate_ranking import compare_rankings

Candidate = tuple[str, str]
SOURCES = ("gnps", "msdial")
PROTECTION_SOURCES = ("pluskal_ms2", "mona")
REGIMES = ("library_covered", "identity_holdout")


@cache
def raw_structure_key(smiles: str) -> str | None:
    """Match E180X's source-key convention, distinct from scorer canonicalization."""
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    return Chem.MolToInchiKey(molecule)[:14] or None


def e180x_order(candidates: list[str], tier_a: set[str], tier_b: set[str]) -> list[str]:
    """Replicate the published stable tier demotion with the Tier B leader exempt."""
    if not candidates:
        return []
    keys = [raw_structure_key(smiles) for smiles in candidates]
    head = [] if keys[0] in tier_a else [0]
    rest = range(len(head), len(candidates))
    ordered = head + [i for i in rest if keys[i] not in tier_a and keys[i] not in tier_b]
    ordered.extend(i for i in rest if keys[i] in tier_b and keys[i] not in tier_a)
    ordered.extend(i for i in rest if keys[i] in tier_a)
    return [candidates[i] for i in ordered]


def e180x_tiers(train: pd.DataFrame, natural: set[str]) -> tuple[set[str], set[str]]:
    e180 = set(train.loc[train["ingest_lib"].eq("enveda-180"), "inchikey14"].dropna())
    other = set(train.loc[~train["ingest_lib"].isin(("enveda-180", "enveda-np-examples")), "inchikey14"].dropna())
    return e180 - natural, other - e180 - natural


def virtual_merge(
    tower: list[str], tower_keys: list[str], tower_z: list[float], channel: list[tuple[str, str, float]],
) -> list[str]:
    """Replicate the active score merge and 3–8 fill block, given fixed normalized evidence."""
    known = set(tower_keys)
    new = [(smiles, score) for smiles, key, score in channel if key not in known]
    if not new or len(tower_keys) != len(tower):
        return tower[:MAX_RANK]
    if len(tower_z) != len(tower):
        raise ValueError("Virtual merge needs one score per tower candidate")
    output = []
    inserted = False
    for smiles, score in zip(tower, tower_z):
        margin = 1.0 if output else 1.5
        if not inserted and new[0][1] > score + margin:
            output.append(new[0][0])
            inserted = True
        output.append(smiles)
        if len(output) >= MAX_RANK:
            break
    if len(output) < MAX_RANK and not inserted:
        output.append(new[0][0])
    output = output[:MAX_RANK]
    cut = max([2, *(output.index(s) + 1 for s in tower[:2] if s in output)])
    head = output[:cut]
    block = [smiles for smiles, _ in new[:8] if smiles not in head]
    return list(dict.fromkeys(head + block + output[cut:] + tower))[:MAX_RANK]


def retain_supported_leader(before: list[Candidate], after: list[str], support: float) -> list[str]:
    """Use one tail slot for a missing same-adduct library leader with strong direct evidence."""
    if not before or not np.isfinite(support) or support < STRONG_COSINE:
        return after
    key, smiles = before[0]
    if key in {canonicalize_smiles(value) for value in after}:
        return after
    return after[:MAX_RANK - 1] + [smiles]


def build_panels(
    data: Path, processed: Path, output: Path, *, sources: tuple[str, ...] = SOURCES,
) -> dict[str, dict[str, list[QuerySpectrum]]]:
    prior = ("EXP-005/catalog", "EXP-006/transfer/catalog", "EXP-007/candidates", "EXP-009/masaryk")
    if sources == PROTECTION_SOURCES:
        prior += ("EXP-010/gnps-run/gnps", "EXP-010/msdial-run/msdial")
    excluded = set()
    for path in prior:
        truth = pd.read_csv(processed / path / "truth.csv", dtype=str)
        excluded.update(truth["scorer_key"] if "scorer_key" in truth else truth["molecule_id"])
    panels = {}
    for source in sources:
        spectra, labels = select_transfer_panel(data, frozenset(excluded), query_source=source, panel_size=100)
        keys = sorted(labels["molecule_id"].unique())
        ids = {key: f"{source}_{i:03d}" for i, key in enumerate(keys, 1)}
        truth = labels.drop_duplicates("molecule_id").rename(columns={"molecule_id": "scorer_key"})
        truth["molecule_id"] = truth["scorer_key"].map(ids)
        target = output / source
        target.mkdir(parents=True, exist_ok=True)
        truth.to_csv(target / "truth.csv", index=False)
        grouped: dict[str, list[QuerySpectrum]] = defaultdict(list)
        for key, spectrum in zip(labels["molecule_id"], spectra):
            grouped[ids[key]].append(spectrum)
        panels[source] = grouped
        excluded.update(keys)
    return panels


def direct_evidence(queries: dict[str, list[QuerySpectrum]], data: Path, source: str) -> dict[str, list[Evidence]]:
    flat = [(key, query) for key, spectra in queries.items() for query in spectra]
    entries = retrieve([query for _, query in flat], data, excluded_library=source, drop_exact_query_spectra=True)
    grouped: dict[str, list[Evidence]] = defaultdict(list)
    for (key, _), evidence in zip(flat, entries):
        grouped[key].append(evidence)
    return grouped


def score_panel(
    queries: dict[str, list[QuerySpectrum]], source: str, data: Path, coconut: Path, chebi: Path,
    npatlas: Path, output: Path, excluded: frozenset[str], *, workers: int, protect_rank1: bool = False,
) -> None:
    started = time.monotonic()
    truth = pd.read_csv(output / "truth.csv", dtype=str)
    revise = promote_supported_leader if protect_rank1 else retain_supported_leader
    arm = "protected" if protect_rank1 else "retained"
    variant = "rank1_protection" if protect_rank1 else "retention"
    masses = {key: neutral_mass(spectra) for key, spectra in queries.items()}
    original, _ = catalog_candidates(coconut, masses, workers=workers)
    supplement, _ = chebi_candidates(chebi, masses)
    print(f"{source}: built catalog windows for {len(queries)} molecules. Starting held-out retrieval.", flush=True)
    analogs, scan = retrieve_analogs(queries, data, excluded_keys=excluded, excluded_library=source)
    direct = direct_evidence(queries, data, source)
    # Pin natural membership to the independent catalogs already used in our CPU work.
    np_atlas = pd.read_csv(npatlas, sep="\t", usecols=["compound_inchikey"], dtype=str)
    with rdBase.BlockLogs():
        natural = set(np_atlas["compound_inchikey"].dropna().str[:14])
        natural.update(raw for candidates in original.values() for _, smiles in candidates if (raw := raw_structure_key(smiles)))
    membership = pd.read_parquet(data / "train.parquet", columns=["ingest_lib", "inchikey14", "normalized_smiles"])
    membership = membership.loc[membership["ingest_lib"].ne(source)].drop_duplicates()
    tier_inputs = {}
    ranking_cache = {}
    with rdBase.BlockLogs():
        for key, base in original.items():
            pool = union_shortlists(base, supplement[key])
            neighbors = [item for _, item in sorted(analogs[key].items(), key=lambda pair: (-pair[1].similarity, pair[0]))]
            scored = ranked_analog_scores([smiles for _, smiles in pool], neighbors)
            ranking_cache[key] = (pool, scored, neighbors)
        for regime in REGIMES:
            strict = excluded if regime == "identity_holdout" else frozenset()
            candidates_by_key = {}
            raw_needed = set()
            for key, (pool, scored, _) in ranking_cache.items():
                base_keys = {identity for identity, _ in original[key]}
                base = [pool[index] for index, _ in scored if pool[index][0] in base_keys][:MAX_RANK]
                reference = rank_candidates(direct[key], "rrf", excluded_keys=strict)
                support = {identity: max((rows.get(identity, (0.0, 0.0, ""))[0] for rows in direct[key]), default=0)
                           for identity, _ in reference}
                supported = [entry for entry in reference if support[entry[0]] >= 0.80]
                early = union_shortlists(supported, base)[:MAX_RANK]
                raw_needed.update(raw for _, smiles in early if (raw := raw_structure_key(smiles)))
                candidates_by_key[key] = (early, support)
            tables = membership.loc[membership["inchikey14"].isin(raw_needed)]
            if strict:
                keyer = cache(canonicalize_smiles)
                tables = tables.loc[~tables["normalized_smiles"].map(keyer).isin(strict)]
            tier_inputs[regime] = (*e180x_tiers(tables, natural), candidates_by_key)

        for regime, (tier_a, tier_b, candidates_by_key) in tier_inputs.items():
            results = []
            for key, (early, support) in sorted(candidates_by_key.items()):
                pool, scored, neighbors = ranking_cache[key]
                late = e180x_order([smiles for _, smiles in early], tier_a, tier_b)
                early_keys = {smiles: identity for identity, smiles in early}
                late_keys = [early_keys[smiles] for smiles in late]
                count = len(scored)
                scores = np.array([score for _, score in scored], dtype=float)
                center, spread = (scores.mean(), scores.std() or 1.0) if count else (0.0, 1.0)
                z = (scores - center) / spread
                lookup = {pool[index][0]: value for (index, _), value in zip(scored, z)}
                missing = [(identity, smiles) for identity, smiles in early if identity not in lookup]
                missing_scores = analog_scores([smiles for _, smiles in missing], neighbors)
                lookup.update((identity, (score - center) / spread) for (identity, _), score in zip(missing, missing_scores))
                side = [(pool[index][1], pool[index][0], value) for (index, _), value in zip(scored, z)]
                weak_positive = max(support.values(), default=0.0) < 0.825 and all(q.adduct.endswith("+") for q in queries[key])
                stock = late if weak_positive else virtual_merge(late, late_keys, [lookup[k] for k in late_keys], side)
                strength = support.get(early[0][0], 0.0) if early else 0.0
                revised = revise(early, stock, strength)
                results.append((key, ";".join(smiles for _, smiles in early), ";".join(late), ";".join(stock),
                                ";".join(revised), strength, not weak_positive, stock != revised))
            columns = ["molecule_id", "early", "post_e180x", "stock", arm, "cosine", "virtual_enabled", "changed"]
            frame = pd.DataFrame(results, columns=columns)
            path = output / regime
            path.mkdir(exist_ok=True)
            for name in columns[1:5]:
                frame[["molecule_id", name]].rename(columns={name: "smiles"}).to_csv(path / f"{name}.csv", index=False)
            summary, paired = compare_rankings(output / "truth.csv", path / "stock.csv", {
                "early": path / "early.csv", "post_e180x": path / "post_e180x.csv", variant: path / f"{arm}.csv",
            })
            summary.to_csv(path / "summary.csv", index=False)
            paired.merge(frame[["molecule_id", "cosine", "virtual_enabled", "changed"]],
                         on="molecule_id", validate="many_to_one").to_csv(path / "paired.csv", index=False)
            print(source, regime, summary.loc[summary["slice"].eq("pooled")].to_string(index=False), flush=True)
    folds = truth.sort_values("scorer_key")[["scorer_key", "fold"]].to_csv(index=False, header=False)
    profile = {"source": source, "molecules": len(truth), "spectra": sum(map(len, queries.values())),
               "fold_fingerprint": sha256(folds.encode()).hexdigest(), "analog_scan": dict(scan),
               "variant": variant, "support_threshold": STRONG_COSINE,
               "all_panel_identities_excluded_from_analogs": len(excluded), "wall_seconds": round(time.monotonic() - started, 2)}
    (output / "profile.json").write_text(json.dumps(profile, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--coconut", required=True, type=Path)
    parser.add_argument("--chebi", required=True, type=Path)
    parser.add_argument("--npatlas", required=True, type=Path)
    parser.add_argument("--source", choices=SOURCES + PROTECTION_SOURCES, required=True)
    parser.add_argument("--protect-rank1", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    sources = PROTECTION_SOURCES if args.protect_rank1 else SOURCES
    if args.source not in sources:
        parser.error(f"Select a source for this test from {', '.join(sources)}")
    panels = build_panels(args.data_dir, args.processed_dir, args.output, sources=sources)
    keys = frozenset(key for source in sources
                     for key in pd.read_csv(args.output / source / "truth.csv", dtype=str)["scorer_key"])
    score_panel(panels[args.source], args.source, args.data_dir, args.coconut, args.chebi, args.npatlas,
                args.output / args.source, keys, workers=args.workers, protect_rank1=args.protect_rank1)


if __name__ == "__main__":
    main()
