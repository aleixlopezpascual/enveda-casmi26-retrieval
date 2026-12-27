"""Stress-test pairs of complete files using saved official CASMI replay ranks."""

import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.package_exp022 import HERE

PANELS = {"identity-audited": 204, "covered": 64}
METHODS = ["exp003", "exp016", "exp027", "exp029"]


def paired_scores(ranks: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score each file separately under a range of assumed covered proportions."""
    values = ranks[METHODS].to_numpy(dtype=np.float64)
    if (
        not ranks.index.is_unique
        or ranks.panel.isna().any()
        or set(ranks.panel) != set(PANELS)
        or not np.isfinite(values).all()
        or (values < 0).any()
        or (values > 25).any()
        or (values != np.floor(values)).any()
    ):
        raise ValueError("Invalid replay ranks or panel membership")
    rr = 1.0 / ranks[METHODS].replace(0, np.inf)
    summaries = rr.groupby(ranks.panel).mean()
    scenarios = []
    differences = []
    for a, b in combinations(METHODS, 2):
        for panel, group in ranks.groupby("panel"):
            delta = rr.loc[group.index, b] - rr.loc[group.index, a]
            differences.append(
                {
                    "a": a,
                    "b": b,
                    "panel": panel,
                    "n": len(group),
                    "delta_b_a": delta.mean(),
                    "better": (delta > 0).sum(),
                    "worse": (delta < 0).sum(),
                    "only_a_top1": (group[a].eq(1) & group[b].ne(1)).sum(),
                    "only_b_top1": (group[b].eq(1) & group[a].ne(1)).sum(),
                    "both_miss": (group[a].eq(0) & group[b].eq(0)).sum(),
                }
            )
        for covered in np.linspace(0, 1, 21):
            scores = (1 - covered) * summaries.loc[
                "identity-audited"
            ] + covered * summaries.loc["covered"]
            best = max(scores[a], scores[b])
            scenarios.append(
                {
                    "a": a,
                    "b": b,
                    "covered": covered,
                    "score_a": scores[a],
                    "score_b": scores[b],
                    "best_file": best,
                    "gap_to_best_file": scores.max() - best,
                }
            )
    return pd.DataFrame(scenarios), pd.DataFrame(differences)


def compare(root: Path) -> None:
    output = root / "EXP-028"
    files = [root / "EXP-021" / f"{panel}.csv" for panel in PANELS]
    prior = pd.concat(
        pd.read_csv(path).assign(panel=path.stem) for path in files
    ).rename(columns={"sanpier": "exp016"})
    files.append(output / "paired-ranks.csv")
    current = pd.read_csv(files[-1]).rename(
        columns={"guarded": "exp027", "rebuilt": "exp029"}
    )
    keys = ["molecule_id", "panel", "fold"]
    merged = prior[keys + METHODS[:2]].merge(
        current[keys + METHODS[2:]], on=keys, how="outer", validate="1:1"
    )
    if merged.panel.value_counts().to_dict() != PANELS or merged.isna().any().any():
        raise ValueError("Replay ID, fold or panel mismatch")
    scores, changes = paired_scores(merged.set_index("molecule_id"))
    scores.to_csv(output / "pair-mixes.csv", index=False)
    changes.to_csv(output / "pair-differences.csv", index=False)
    hashes = {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in files
    }
    (output / "pair-hashes.json").write_text(json.dumps(hashes, indent=2))
    print(changes.to_string(index=False))
    print(scores.groupby(["a", "b"]).gap_to_best_file.max())


if __name__ == "__main__":
    compare(HERE)
