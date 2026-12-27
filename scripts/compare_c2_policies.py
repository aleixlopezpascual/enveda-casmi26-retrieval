"""Compare the archived Sanpier and Banany v31 policies on one labeled replay."""

import argparse
import ast
import collections
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from scripts.package_exp012 import digest
from src.validate_ranking import compare_rankings


SANPIER_SHA = "d89dd2323e1c1b3efe2259c8df3b8b3a8a49fb753655a872983976f652afb6b6"
BANANY_SHA = "973b7a3b904ec4e6f608919dc92787d021b435a6c9b787f18e9ab13f82e1db85"
CHANNELS = {"_v10_out": "v10", "_v9_out": "v9", "_cp_out": "crossphys", "_v11_out": "v11"}
SIMULATORS = {"_ice_out": "iceberg_scored", "_gl_out": "glacier_scored"}
GUARD = 0.825
CAP = 15


def load_rule(path: Path, pin: str):
    source = path.read_bytes()
    if digest(source) != pin:
        raise ValueError(f"Unexpected C2 source checksum for {path}")
    functions = {"_c2_neural", "_c2_f", "_c2_z"}
    constants = {"_C2_LAMS_A", "_C2_LAMS_6", "_C2_LAMS_5", "_C2_BAD", "_C2_NEURAL", "C2_A_BY_FUSED"}
    definitions = [
        node for node in ast.parse(source).body
        if (isinstance(node, ast.FunctionDef) and node.name in functions)
        or (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in constants)
    ]
    scope = dict(_c2c=collections, _c2m=math, _c2np=np, _c2t=SimpleNamespace(time=lambda: 0))
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), "exec"), scope)  # noqa: S102
    return scope["_c2_neural"]


def compare(replay: Path, truth: Path, sanpier_path: Path, banany_path: Path, output: Path) -> dict:
    base = replay / "exp013"
    evidence = pd.read_parquet(replay / "exp017" / "pre-c2-evidence.parquet")
    stock = pd.read_csv(base / "stock.csv", dtype=str, keep_default_na=False).set_index("molecule_id").smiles
    swapped = pd.read_csv(base / "swapped.csv", dtype=str, keep_default_na=False).set_index("molecule_id").smiles
    lists = stock.str.split(";").to_dict()
    if not stock.index.is_unique or set(evidence.molecule_id) != set(lists):
        raise ValueError("Evidence IDs must match the archived pre-swap rankings")

    state: dict[str, dict[str, dict[str, float]]] = {name: {} for name in CHANNELS | SIMULATORS}
    library: dict[str, float] = {}
    formula: dict[str, str | None] = {}
    keys: dict[str, str | None] = {}
    flags = ["library_max", "all_neural_maps_present", *SIMULATORS.values()]
    for mid, rows in evidence.sort_values("rank").groupby("molecule_id"):
        if rows.smiles.to_list() != lists[mid] or rows[flags].nunique().ne(1).any():
            raise ValueError(f"Inconsistent pre-swap evidence for {mid}")
        if rows.all_neural_maps_present.iloc[0]:
            for channel, column in CHANNELS.items():
                state[channel][mid] = dict(zip(rows.smiles, rows[column]))
        for channel, column in SIMULATORS.items():
            if rows[column].iloc[0]:
                state[channel][mid] = {"present": 0.0}
        library[mid] = float(rows.library_max.iloc[0])
        for smiles, value, key in rows[["smiles", "formula", "c2_key"]].itertuples(index=False, name=None):
            formula[smiles] = value if pd.notna(value) else None
            keys[smiles] = key if pd.notna(key) else None

    def proposals(path: Path, pin: str) -> list[dict]:
        rule = load_rule(path, pin)
        return rule("a", lists, state, library, GUARD, formula.get, keys.get, 10)[0]

    def rankings(rows: list[dict]) -> pd.Series:
        ranked = stock.copy()
        for row in rows[:CAP]:
            mid, lead, challenger = row["mid"], row["lead"], row["chal"]
            moved = [challenger, lead] + [smiles for smiles in lists[mid][1:] if smiles != challenger]
            if collections.Counter(moved) != collections.Counter(lists[mid]):
                raise ValueError(f"Candidate membership changed for {mid}")
            ranked.loc[mid] = ";".join(moved)
        return ranked

    sanpier = proposals(sanpier_path, SANPIER_SHA)
    audit = json.loads((base / "c2-audit.json").read_text())
    fields = ("mid", "lead", "chal", "rank", "metric", "second", "n_agree")
    observed = [{name: row[name] for name in fields} for row in sanpier[:CAP]]
    logged = [{name: row[name] for name in fields} for row in audit["fired"]]
    if observed != logged or not rankings(sanpier).equals(swapped):
        raise ValueError("Reconstructed Sanpier policy differs from the archived run")
    banany = proposals(banany_path, BANANY_SHA)
    variant = rankings(banany)
    output.mkdir(parents=True, exist_ok=True)
    variant_path = output / "banany.csv"
    variant.to_csv(variant_path)
    summary, pairs = compare_rankings(
        truth, base / "stock.csv", {"sanpier": base / "swapped.csv", "banany": variant_path},
        groups_path=base / "groups.csv",
    )
    summary.to_csv(output / "summary.csv", index=False)
    pairs.to_parquet(output / "paired.parquet", index=False)
    deltas = pairs.pivot(index="molecule_id", columns="variant", values="delta_rr")
    deltas["banany_minus_sanpier"] = deltas.banany - deltas.sanpier
    receipt = {
        "molecules": len(stock), "library_guard": GUARD, "cap": CAP, "sanpier_archive_parity": True,
        "sanpier_eligible": len(sanpier), "banany_eligible": len(banany),
        "different_rankings": int(variant.ne(swapped).sum()),
        "sanpier_proposals": sanpier, "banany_proposals": banany,
        "mean_deltas_after_removing_three_largest_gains": {
            column: float(deltas[column].sort_values(ascending=False).iloc[3:].mean()) for column in deltas
        },
    }
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(summary.loc[summary["slice"].eq("pooled")].to_string(index=False))
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("replay", "truth", "sanpier", "banany", "output"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    args = parser.parse_args()
    compare(args.replay, args.truth, args.sanpier, args.banany, args.output)
