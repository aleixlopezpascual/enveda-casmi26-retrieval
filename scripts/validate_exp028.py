"""Compare the rebuilt Engine 2 with the reduced stack on the same two panels."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import RDLogger

from scripts.package_exp022 import HERE
from scripts.validate_exp022 import PANELS
from scripts.validate_exp023 import check_rows, sha256
from src.metrics import first_correct_ranks, mrr_at_25
from src.validate_ranking import _delta_interval


def compare(folder: Path) -> None:
    output = folder / "output"
    truth = pd.concat(
        [pd.read_csv(p, dtype=str).assign(panel=panel) for panel, p in PANELS.items()],
        ignore_index=True,
    )
    control = pd.read_csv(
        HERE / "EXP-027/fixed/ranks.csv", dtype={"fold": str}
    ).set_index("molecule_id")
    ids = set(truth.molecule_id)
    if len(ids) != 268 or not truth.scorer_key.is_unique or set(control.index) != ids:
        raise ValueError("Incorrect CASMI panel")
    package = json.loads((folder / "package-receipt.json").read_text())
    receipt = json.loads((output / "execution_receipt.json").read_text())
    audit = json.loads((output / "v43_execution_receipt.json").read_text())
    if (
        not package["replay"]
        or receipt["source_sha256"] != package["frozen_sha"]
        or set(audit["processed_ids"]) != ids
        or audit["main_errors"]
        or not audit["engine2_nonempty"]
    ):
        raise ValueError("Unverified rebuild")
    final = pd.read_csv(output / "submission.csv", dtype=str, keep_default_na=False)
    before = pd.read_csv(output / "exp028-post.csv", dtype=str).set_index("molecule_id")
    check_rows(final, ids)
    for mid, field in final.itertuples(index=False, name=None):
        earlier = before.at[mid, "smiles"].split(";")
        later = field.split(";")
        if earlier[0] != later[0] or sorted(earlier) != sorted(later):
            raise ValueError(f"Vote changed leader or candidates for {mid}")
    ranks = first_correct_ranks(truth, final)
    control["rebuilt"] = pd.Series(ranks)
    if not np.isclose(
        (1 / control.rebuilt.replace(0, np.inf)).mean(), mrr_at_25(truth, final)
    ):
        raise ValueError("Official score mismatch")
    control.to_csv(folder / "paired-ranks.csv")
    rows = []
    for name, group in control.groupby("panel"):
        for fold, f in [("all", group), *group.groupby("fold")]:
            a, b = f.guarded, f.rebuilt
            u, v = 1 / a.replace(0, np.inf), 1 / b.replace(0, np.inf)
            delta = v - u
            lo, hi = _delta_interval(delta.to_numpy(dtype=float))
            rows.append(
                {
                    "panel": name,
                    "fold": fold,
                    "n": len(f),
                    "control": u.mean(),
                    "mrr": v.mean(),
                    "delta": delta.mean(),
                    "lo": lo,
                    "hi": hi,
                    "without_three": delta.sort_values().iloc[:-3].mean(),
                    "wins": (a.ne(1) & b.eq(1)).sum(),
                    "losses": (a.eq(1) & b.ne(1)).sum(),
                    "top1": b.eq(1).sum(),
                    "recall": b.gt(0).sum(),
                    "gained": (a.eq(0) & b.gt(0)).sum(),
                    "lost": (b.eq(0) & a.gt(0)).sum(),
                }
            )
    stats = pd.DataFrame(rows)
    print(stats[stats.fold.eq("all")].to_string(index=False))
    stats.to_csv(folder / "comparison.csv", index=False)
    paths = [
        output / "submission.csv",
        output / "exp028-post.csv",
        HERE / "EXP-027/fixed/ranks.csv",
        *PANELS.values(),
    ]
    (folder / "hashes.json").write_text(
        json.dumps({str(p): sha256(p) for p in paths}, indent=2)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    RDLogger.DisableLog("rdApp.*")
    compare(parser.parse_args().folder)
