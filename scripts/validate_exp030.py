"""Check rank-2 simulator agreement on two fixed, library-protected replays."""

import json
import resource
import time
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from scripts.package_exp022 import HERE
from scripts.validate_exp023 import sha256
from src.metrics import canonicalize_smiles, first_correct_ranks, mrr_at_25
from src.validate_ranking import _delta_interval


@cache
def formula(smiles: str) -> str:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError("Invalid candidate")
    return CalcMolFormula(molecule)


def run(root: Path) -> None:
    start = time.monotonic()
    hashes: dict[str, str] = {}

    def pin(path: Path) -> Path:
        hashes[str(path.relative_to(root.parent))] = sha256(path)
        return path

    output = root / "EXP-030"
    output.mkdir(exist_ok=True)
    truth = pd.read_csv(pin(root / "EXP-022/paired/truth.csv")).set_index(
        "molecule_id", drop=False
    )
    scores = pd.read_csv(pin(root / "EXP-028/paired-ranks.csv")).set_index(
        "molecule_id"
    )
    if not scores.index.is_unique or set(scores.index) != set(truth.index):
        raise ValueError("Replay ID mismatch")
    key = cache(canonicalize_smiles)
    train = pd.read_parquet(
        pin(root.parent / "raw/train.parquet"),
        columns=["molecular_formula", "normalized_smiles"],
    )
    results = []
    for name, replay, source in [
        ("guarded", "EXP-022", "EXP-027/fixed/lists.csv"),
        ("rebuilt", "EXP-028", "EXP-028/output/submission.csv"),
    ]:
        path = root / replay / "output"
        base = pd.read_csv(pin(root / source)).set_index("molecule_id").smiles
        library = (
            pd.read_parquet(
                pin(path / "frozen_candidate_evidence.parquet"),
                columns=["molecule_id", "library_max"],
            )
            .groupby("molecule_id")
            .library_max.max()
        )
        if not base.index.is_unique or set(base.index) != set(truth.index):
            raise ValueError(f"{name} prediction ID mismatch")
        sims = []
        for model in ("ice", "gl"):
            file = path / f"{model}_work/{model}_out.json"
            status = json.loads(pin(Path(str(file) + ".meta.json")).read_text())
            if status["status"] != "ok" or status["errors"] or status["n_pred_fail"]:
                raise ValueError(f"Bad simulator output in {file}")
            sims.append(json.loads(pin(file).read_text()))
        proposed = {}
        for mid, field in base.items():
            a, b, *_ = field.split(";")
            if not library.at[mid] < 0.825 or formula(a) != formula(b):
                continue
            if all(
                (s := model.get(mid, {})).get(a) is not None
                and s.get(b) is not None
                and np.isfinite([s[a], s[b]]).all()
                and s[b] > s[a]
                for model in sims
            ):
                proposed[mid] = (a, b)
        formulas = {formula(a) for a, _ in proposed.values()}
        known = {
            key(s)
            for s in train.loc[
                train.molecular_formula.isin(formulas), "normalized_smiles"
            ]
            .dropna()
            .unique()
        }
        variant = base.copy()
        for mid, (a, b) in proposed.items():
            if key(a) and key(b) and key(a) not in known and key(b) not in known:
                variant.at[mid] = ";".join([b, a, *base.at[mid].split(";")[2:]])
        changed = variant[variant.ne(base)].rename("smiles").reset_index()
        ranks = scores[["panel", "fold", name]].copy()
        ranks["proposed"] = ranks.index.isin(proposed)
        ranks["changed"] = ranks.index.isin(changed.molecule_id)
        ranks["variant"] = ranks[name]
        if len(changed):
            expected = truth.loc[changed.molecule_id]
            new = pd.Series(first_correct_ranks(expected, changed))
            if not np.isclose(
                mrr_at_25(expected, changed), (1 / new.replace(0, np.inf)).mean()
            ):
                raise ValueError("Metric mismatch")
            old = ranks.loc[new.index, name]
            if not old.replace({1: 2, 2: 1}).eq(new).all():
                raise ValueError("Unexpected change to an official rank")
            ranks.loc[new.index, "variant"] = new
        ranks.to_csv(output / f"{name}-ranks.csv")
        variant.to_csv(output / f"{name}-lists.csv")
        for panel, group in ranks.groupby("panel"):
            for fold, part in [("all", group), *group.groupby("fold")]:
                a, b = part[name], part.variant
                before, after = 1 / a.replace(0, np.inf), 1 / b.replace(0, np.inf)
                delta = after - before
                lo, hi = _delta_interval(delta.to_numpy(dtype=float))
                results.append(
                    {
                        "method": name,
                        "panel": panel,
                        "fold": fold,
                        "n": len(part),
                        "eligible": part.proposed.sum(),
                        "changed": part.changed.sum(),
                        "wins": (delta > 0).sum(),
                        "losses": (delta < 0).sum(),
                        "top1": b.eq(1).sum(),
                        "recall": b.gt(0).sum(),
                        "prior": before.mean(),
                        "mrr": after.mean(),
                        "delta": delta.mean(),
                        "lo": lo,
                        "hi": hi,
                        "without3": delta.sort_values().iloc[:-3].mean(),
                    }
                )
    stats = pd.DataFrame(results)
    stats.to_csv(output / "summary.csv", index=False)
    print(stats[stats.fold.eq("all")].to_string(index=False))
    receipt = {
        "inputs": hashes,
        "seconds": time.monotonic() - start,
        "rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    RDLogger.DisableLog("rdApp.*")
    run(HERE)
