"""Replay one joint C2 decision, then report each cohort from its own truth table."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import RDLogger

from scripts.compare_c2_policies import compare
from scripts.package_exp022 import HERE
from scripts.package_exp023 import BANANY
from src.validate_ranking import _delta_interval

PANELS = {
    "identity-audited": HERE / "EXP-011/casmi2022/replay/truth.csv",
    "covered": HERE / "EXP-012/casmi-library/covered/truth.csv",
}


def report(data: pd.DataFrame) -> dict:
    a, b = data.sanpier, data.banany
    before = 1 / a.replace(0, np.inf)
    after = 1 / b.replace(0, np.inf)
    delta = after - before
    lo, hi = _delta_interval(delta.to_numpy(dtype=np.float64))
    return {
        "n": len(a),
        "sanpier": before.mean(),
        "banany": after.mean(),
        "delta": delta.mean(),
        "lo": lo,
        "hi": hi,
        "without_three": delta.sort_values().iloc[:-3].mean(),
        "top1_before": a.eq(1).sum(),
        "top1_after": b.eq(1).sum(),
        "wins": (a.ne(1) & b.eq(1)).sum(),
        "losses": (b.ne(1) & a.eq(1)).sum(),
        "recall_before": a.gt(0).sum(),
        "recall_after": b.gt(0).sum(),
        "better": delta.gt(0).sum(),
        "worse": delta.lt(0).sum(),
    }


def validate(replay: Path, output: Path) -> None:
    panels = [
        pd.read_csv(path, dtype=str).assign(panel=name) for name, path in PANELS.items()
    ]
    truth = pd.concat(panels, ignore_index=True)
    if (
        len(truth) != 268
        or not truth.scorer_key.is_unique
        or not truth.molecule_id.is_unique
    ):
        raise ValueError("Expected 268 disjoint scoring identities")
    evidence = pd.read_parquet(replay / "exp017/pre-c2-evidence.parquet")
    if (
        evidence.scorer_key.isna().any()
        or evidence.duplicated(["molecule_id", "scorer_key"]).any()
    ):
        raise ValueError("Invalid or duplicate scorer identities in the evidence")
    # C2 tests key equality only. Stereo removal can change the key text,
    # so require that both conventions distinguish all candidates on each list.
    if (
        evidence.c2_key.isna().any()
        or evidence.duplicated(["molecule_id", "c2_key"]).any()
    ):
        raise ValueError("Check C2 proposal parity under scorer keys before promotion")
    audit = json.loads((replay / "exp013/c2-audit.json").read_text())
    if (
        audit["e160"]["status"] != "applied"
        or audit["cap"] != 15
        or audit["lib_guard"] != 0.825
    ):
        raise ValueError("C2 preconditions failed")
    output.mkdir(parents=True, exist_ok=True)
    truth.to_csv(output / "truth.csv", index=False)
    receipt = compare(
        replay,
        output / "truth.csv",
        HERE / "EXP-013/decoded-audit/outer_59.py",
        BANANY,
        output,
    )
    pairs = pd.read_parquet(output / "paired.parquet")
    scores = pairs.pivot(index="molecule_id", columns="variant", values="variant_rank")
    scores = scores.join(
        truth.set_index("molecule_id")[["panel", "fold"]], validate="1:1"
    )
    for name in ["sanpier", "banany"]:
        scores[name + "_fire"] = scores.index.isin(
            [r["mid"] for r in receipt[name + "_proposals"][:15]]
        )
    scores.to_csv(output / "ranks.csv")
    rows = []
    for panel, cohort in scores.groupby("panel"):
        for fold, subset in [("all", cohort), *cohort.groupby("fold")]:
            rows.append(
                {
                    "panel": panel,
                    "fold": fold,
                    "sanpier_swaps": subset.sanpier_fire.sum(),
                    "banany_swaps": subset.banany_fire.sum(),
                    **report(subset),
                }
            )
    summary = pd.DataFrame(rows)
    summary.to_csv(output / "cohorts.csv", index=False)
    print(summary[summary.fold.eq("all")].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.*")
    validate(args.replay, args.output)
