"""Compare saved ranking stages on one labeled molecule panel."""

import argparse
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .metrics import COLUMNS, first_correct_ranks


def _read(path: Path, columns: list[str]) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={column: str for column in columns}, keep_default_na=False)
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns {sorted(missing)}")
    if frame.empty or frame["molecule_id"].eq("").any() or frame["molecule_id"].duplicated().any():
        raise ValueError(f"{path} requires nonempty, unique molecule IDs")
    return frame.set_index("molecule_id", drop=False)


def _align(frame: pd.DataFrame, solution: pd.DataFrame, path: Path) -> pd.DataFrame:
    missing = solution.index.difference(frame.index)
    extra = frame.index.difference(solution.index)
    if len(missing) or len(extra):
        raise ValueError(f"{path} has {len(missing)} missing and {len(extra)} extra molecule IDs")
    return frame.loc[solution.index]


def _ranks(solution: pd.DataFrame, predictions: pd.DataFrame) -> pd.Series:
    submitted = predictions[predictions["smiles"].str.strip().ne("")]
    ranks = first_correct_ranks(solution, submitted, allow_empty=True)
    return pd.Series(ranks, index=solution.index, dtype="int64")


def _delta_interval(delta: NDArray[np.float64]) -> tuple[float, float]:
    rng = np.random.default_rng(42)
    draws = np.concatenate([
        rng.choice(delta, size=(100, len(delta)), replace=True).mean(axis=1)
        for _ in range(100)
    ])
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return float(lo), float(hi)


def compare_rankings(
    truth_path: Path,
    control_path: Path,
    variant_paths: Mapping[str, Path],
    *,
    groups_path: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return paired metrics and molecule-level ranks, preserving the labeled universe."""
    if not variant_paths:
        raise ValueError("Provide at least one variant")
    solution = _read(truth_path, COLUMNS).sort_index()
    control = _align(_read(control_path, COLUMNS), solution, control_path)
    panels = solution[["molecule_id"]].copy()
    if "fold" in solution:
        panels["fold"] = solution["fold"]
    if groups_path is not None:
        groups = _align(_read(groups_path, ["molecule_id", "group"]), solution, groups_path)
        if groups["group"].str.strip().eq("").any():
            raise ValueError(f"{groups_path} requires a nonempty group for each molecule")
        panels["group"] = groups["group"]
    panels["control_rank"] = _ranks(solution, control)

    summaries = []
    details = []
    for name, path in variant_paths.items():
        predictions = _align(_read(path, COLUMNS), solution, path)
        paired = panels.assign(variant=name, variant_rank=_ranks(solution, predictions))
        paired["control_rr"] = 1.0 / paired["control_rank"].replace(0, np.nan).fillna(np.inf)
        paired["variant_rr"] = 1.0 / paired["variant_rank"].replace(0, np.nan).fillna(np.inf)
        paired["delta_rr"] = paired["variant_rr"] - paired["control_rr"]
        details.append(paired)
        slices = [("pooled", "all", paired)]
        for column in ("fold", "group"):
            if column in paired:
                slices.extend((column, str(value), group) for value, group in paired.groupby(column))
        for dimension, value, group in slices:
            before = group["control_rank"]
            after = group["variant_rank"]
            lo, hi = _delta_interval(group["delta_rr"].to_numpy(dtype=np.float64))
            summaries.append({
                "variant": name, "slice": dimension, "value": value, "n": len(group),
                "control_mrr": group["control_rr"].mean(), "variant_mrr": group["variant_rr"].mean(),
                "delta_mrr": group["delta_rr"].mean(), "delta_p025": lo, "delta_p975": hi,
                "control_top1": before.eq(1).mean(), "variant_top1": after.eq(1).mean(),
                "control_recall25": before.gt(0).mean(), "variant_recall25": after.gt(0).mean(),
                "top1_wins": (before.ne(1) & after.eq(1)).sum(),
                "top1_losses": (before.eq(1) & after.ne(1)).sum(),
                "recall25_gains": (before.eq(0) & after.gt(0)).sum(),
                "recall25_losses": (before.gt(0) & after.eq(0)).sum(),
                "both_miss": (before.eq(0) & after.eq(0)).sum(),
            })
    return pd.DataFrame(summaries), pd.concat(details, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--truth", required=True, type=Path)
    parser.add_argument("--control", required=True, type=Path)
    parser.add_argument("--variant", nargs=2, action="append", required=True, metavar=("NAME", "CSV"))
    parser.add_argument("--groups", type=Path, help="Optional CSV with molecule_id and group columns")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    variants = {name: Path(path) for name, path in args.variant}
    if len(variants) != len(args.variant):
        parser.error("Variant names must be unique")
    summary, paired = compare_rankings(args.truth, args.control, variants, groups_path=args.groups)
    args.output.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output / "summary.csv", index=False)
    paired.to_parquet(args.output / "paired.parquet", index=False)
    print(summary.loc[summary["slice"].eq("pooled")].to_string(index=False))


if __name__ == "__main__":
    main()
