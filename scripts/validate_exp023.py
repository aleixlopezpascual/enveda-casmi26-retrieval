"""Verify a downloaded full-example commit against the package and local inputs."""

import argparse
import hashlib
import json
from functools import cache
from pathlib import Path

import pandas as pd
from rdkit import RDLogger

from scripts.package_exp012 import ROOT
from scripts.package_exp022 import verify
from src.metrics import COLUMNS, MAX_RANK, RDKIT_VERSION, canonicalize_smiles


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def check_rows(frame: pd.DataFrame, expected: set[str]) -> list[int]:
    if (
        list(frame.columns) != COLUMNS
        or not expected
        or not frame.molecule_id.is_unique
        or set(frame.molecule_id) != expected
    ):
        raise ValueError("Submission schema or molecule coverage mismatch")
    key = cache(canonicalize_smiles)
    counts = []
    for mid, field in frame.itertuples(index=False, name=None):
        values = field.split(";")
        if not 1 <= len(values) <= MAX_RANK or not all(x.strip() for x in values):
            raise ValueError(f"Malformed list for {mid}")
        keys = {key(x.strip()) for x in values}
        if None in keys or len(keys) != len(values):
            raise ValueError(f"Invalid or repeated scorer identity for {mid}")
        counts.append(len(values))
    return counts


def validate(folder: Path) -> dict:
    verify(folder / "ready", folder / "readback")
    package = json.loads((folder / "package-receipt.json").read_text())
    rebuilt = bool(package.get("rebuilt"))
    output = folder / "output"

    def read(name: str) -> dict:
        return json.loads((output / f"{name}.json").read_text())

    proof = read("exp023-proof")
    base = read("v43_execution_receipt")
    receipt = read("execution_receipt")
    audit = read("c2a_real_audit")
    path = output / "submission.csv"
    raw = ROOT / "data/raw"
    ids = pd.read_parquet(raw / "test.parquet", columns=["molecule_id", "spectrum_id"])
    expected = set(ids.molecule_id.astype(str))
    if (
        (len(ids), len(expected)) != (1213, 400)
        or not ids.spectrum_id.is_unique
        or ids.isna().any().any()
        or base["rdkit"] != RDKIT_VERSION
        or receipt["source_sha256"] != package["frozen_sha"]
        or sha256(ROOT / "src/metrics.py") != package["metrics_sha"]
        or any(
            base[k]["sha256"] != sha256(raw / f"{k}.parquet") for k in ("train", "test")
        )
    ):
        raise ValueError("Unexpected package, scoring environment or official inputs")
    if (
        proof["sha256"] != sha256(path)
        or proof["policy"] != package["policy"]
        or proof["molecules"] != len(expected)
        or proof["spectra"] != len(ids)
        or not proof["vt"]
        or not 0 < proof["seconds"] < 7.5 * 3600
        or receipt["mode"] != "submission"
        or not receipt["is_full_run"]
        or set(base["processed_ids"]) != expected
        or any(base[k] for k in ("main_errors", "placeholder_rows"))
        or base["engine2_lists"] != (len(expected) if rebuilt else 0)
        or bool(base["engine2_nonempty"]) != rebuilt
        or proof["engine2_lists"] != base["engine2_lists"]
    ):
        raise ValueError("Incomplete, slow or mismatched example run")
    evidence = pd.read_parquet(
        output / "frozen_candidate_evidence.parquet",
        columns=["molecule_id", "library_max", "engine2_rank"],
    )
    if (
        set(evidence.molecule_id) != expected
        or evidence.engine2_rank.isna().any()
        or bool(evidence.engine2_rank.gt(0).any()) != rebuilt
    ):
        raise ValueError("Unexpected early candidate provenance")
    if package["policy"] == "w3-sanpier":
        w3 = read("exp032-w3")
        if (
            not rebuilt
            or w3["reason"] is not None
            or not all(
                w3["channels"].get(k)
                for k in ("ice", "gl", "v10", "v9", "crossphys", "v11")
            )
            or not 0 <= w3["changed"] <= len(expected) - w3["protected"]
        ):
            raise ValueError("W3 fusion did not run")
        proof["w3"] = w3
    elif "vote_sha" in package or rebuilt:
        vote = read("exp027-vote")
        if vote["reason"] is not None or not vote["keys"] or not vote["formulas"]:
            raise ValueError("Library-protected vote did not run")
        proof["vote"] = vote
    # With BASE_ICE off and Engine 2 absent, the first pass has only PubChem
    # candidates below LIB_TAU. The late pass scores final lists separately.
    guarded = (
        not rebuilt
        and evidence.library_max.ge(0.9).all()
        and base["merge"]["untouched"] == len(expected)
    )
    for name in ("ice", "gl"):
        early = base["stages"][name]
        if (
            early["status"] != "ok"
            or early.get("errors")
            or early.get("n_pred_fail", 0)
            or early.get("n_feat_fail", 0)
            or (not early["n_mols_scored"] and not (guarded and early["n_mols"] == 0))
        ):
            raise ValueError(f"Check initial simulator results for {name}")
        stage = read(f"{name}_work/{name}_out.json.meta")
        if (
            stage["status"] != "ok"
            or not stage["device"].startswith("cuda")
            or stage["n_mols_scored"] == 0
            or stage["n_mols_scored"] != audit["e160"][f"n_{name}_scored"]
            or stage.get("errors")
            or stage.get("n_pred_fail", 0)
            or stage.get("n_feat_fail", 0)
        ):
            raise ValueError(f"Check simulator results for {name}")
    if (
        proof["neural"] != audit["e160"]
        or audit["e160"]["status"] != "applied"
        or any(
            audit["e160"][f"n_{k}_scored"] != len(expected)
            for k in ("v10", "v9", "cp", "v11")
        )
        or audit["arm"] != "a"
        or audit["cap"] != 15
        or audit["lib_guard"] != 0.825
        or audit["reason"] not in (None, "arm a: no molecule fired")
        or audit["written"] != len(audit["fired"])
        or audit["written"] != proof["swaps"]
    ):
        raise ValueError("Neural fusion or C2 audit failed")
    counts = check_rows(pd.read_csv(path, dtype=str, keep_default_na=False), expected)
    if (min(counts), max(counts)) != (proof["minimum"], proof["maximum"]):
        raise ValueError("Exported list lengths differ from receipt")
    return {**proof, "total_candidates": sum(counts), "code": package["code_sha256"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.*")
    result = validate(args.folder)
    (args.folder / "verified.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)
