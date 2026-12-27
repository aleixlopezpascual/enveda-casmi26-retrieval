"""Verify regenerated paired feature tables before the Engine 2 comparison."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.package_exp022 import HERE
from scripts.validate_exp022 import PANELS
from scripts.validate_exp023 import sha256
from src.validate_retrieval import identity_fold


def validate(directory: Path) -> dict:
    d = directory / "output"
    receipt = json.loads((d / "exp026-receipt.json").read_text())
    groups = pd.read_csv(d / "exp026-groups.csv")
    if (
        not groups.key.is_unique
        or not groups.key.map(identity_fold).eq(groups.fold).all()
    ):
        raise ValueError("Fold assignment or duplicate identity error")
    if (
        not set(groups.ingest_lib) <= {"massbank", "msdial"}
        or len(groups) != receipt["groups"]
    ):
        raise ValueError("Unexpected training groups")
    arrays = {}
    for k, width in (("a", 31), ("b", 51)):
        p = d / f"exp026-{k}.npz"
        if sha256(p) != receipt["sha_" + k]:
            raise ValueError(f"Ranker {k} checksum mismatch")
        with np.load(p, allow_pickle=False) as z:
            arrays[k] = dict(z)
        x = arrays[k]["X"]
        if x.shape != (receipt["rows"], width) or not np.isfinite(x).all():
            raise ValueError(f"Invalid Ranker {k} features")
    a, b = arrays["a"], arrays["b"]
    cols = [*range(15, 21), *range(25, 31)]
    rest = sorted(set(range(31)) - set(cols))
    if (
        not np.any(a["X"][:, cols])
        or np.any(b["X"][:, cols])
        or not np.array_equal(a["X"][:, rest], b["X"][:, rest])
        or list(b["blocks"]) != ["base", "libx", "anapol", "fragx"]
        or not np.array_equal(a["group"], b["group"])
        or not np.array_equal(a["Y"], b["Y"])
        or not np.array_equal(a["M"], b["S"])
    ):
        raise ValueError("Rankers disagree on their shared features or row order")
    pos = 0
    for idx, row in groups.iterrows():
        for mode in [0, 1]:
            sl = slice(pos, pos + row.n)
            y = a["Y"][sl]
            if (
                len(y) != row.n
                or not np.all(a["group"][sl] == idx)
                or not np.all(a["M"][sl] == mode)
                or y.sum() != 1
                or y[row.position] != 1
            ):
                raise ValueError(f"Failed query alignment at group {idx}, mask {mode}")
            pos += row.n
    if pos != receipt["rows"]:
        raise ValueError("Unexpected trailing rows")
    overlaps = {}
    excluded = set()
    for name, path in PANELS.items():
        indices = groups.index[groups.key.isin(pd.read_csv(path).scorer_key)].tolist()
        overlaps[name] = indices
        excluded.update(indices)
    if overlaps["identity-audited"]:
        raise ValueError("Train identity leakage into 204 cohort")
    if len(groups) - len(excluded) < 150:
        raise ValueError("Not enough paired training identities")
    package = json.loads((directory / "package-receipt.json").read_text())
    return {
        "receipt": receipt,
        "overlaps": overlaps,
        "excluded": sorted(excluded),
        "trainer": package["meta"]["id"],
        "manifest": sha256(d / "exp026-groups.csv"),
        "fold_counts": groups.fold.value_counts().sort_index().to_dict(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=HERE / "EXP-026")
    args = parser.parse_args()
    result = validate(args.directory)
    (args.directory / "verified.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)
