"""Replay Cosmorin's W3 formula fusion before Sanpier C2 on saved evidence.

Reference: kaggle.com/code/cosmorin/how-to-reach-0-535-in-casmi26-w3-rule-full-code
Idea credited to Khang Truong. Use scorer-canonical identity for the promotion guard.
"""

import json
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import RDLogger

from scripts.compare_c2_policies import CHANNELS, SANPIER_SHA, load_rule
from scripts.package_exp022 import HERE
from scripts.validate_exp023 import sha256
from src.metrics import first_correct_ranks, mrr_at_25
from src.validate_ranking import _delta_interval

WEIGHTS = (
    (0.48, 0.22, 0.16, 0.14),
    (0.34, 0.26, 0.14, 0.14, 0.12),
    (0.25, 0.25, 0.22, 0.10, 0.10, 0.08),
)


def w3_winner(rows: pd.DataFrame, physics: list[str]) -> int:
    """Return the one-based challenger rank, keeping the leader on ties."""
    group = rows.loc[rows.formula.eq(rows.formula.iloc[0])]
    if len(group) < 2 or not group.formula.iloc[0]:
        return 1
    channels = physics + list(CHANNELS.values())
    values = group[channels].astype(float).replace([np.inf, -np.inf], np.nan)
    values.insert(0, "original", 1 / group["rank"])
    z = ((values - values.mean()) / values.std(ddof=1)).fillna(0)
    coefs = np.array([1.0] + [3 * w for w in WEIGHTS[len(physics)]])
    score = np.round((z.to_numpy() @ coefs) * 1e9)
    best = group.iloc[int(score.argmax())]
    if not best.scorer_key or best.scorer_key == group.scorer_key.iloc[0]:
        return 1
    return int(best["rank"])


def run(root: Path) -> None:
    start = time.monotonic()
    output = root / "EXP-031"
    output.mkdir(exist_ok=True)
    hashes = {}

    def pin(file: Path) -> Path:
        hashes[str(file.relative_to(root))] = sha256(file)
        return file

    def read(file: Path) -> pd.Series:
        return pd.read_csv(pin(file), dtype=str).set_index("molecule_id").smiles

    c2 = load_rule(pin(root / "EXP-013/decoded-audit/outer_59.py"), SANPIER_SHA)
    truth = pd.read_csv(pin(root / "EXP-022/paired/truth.csv")).set_index(
        "molecule_id", drop=False
    )
    tests = pd.concat(
        [
            pd.read_parquet(
                pin(root / path), columns=["molecule_id", "ionization_mode"]
            )
            for path in (
                "EXP-011/casmi2022/replay/input/test.parquet",
                "EXP-012/casmi-library/covered/input/test.parquet",
            )
        ],
        ignore_index=True,
    )
    positive = (
        tests.ionization_mode.str.lower()
        .str.startswith("pos")
        .groupby(tests.molecule_id)
        .all()
    )
    results = []
    for name in ("prior", "reduced"):
        prior = name == "prior"
        base = root / ("EXP-018/kaggle-output" if prior else "EXP-022/output")
        early = output / "prior" if prior else base
        sims = root / "EXP-024/prior5" if prior else base
        evidence = pd.read_parquet(pin(base / "exp017/pre-c2-evidence.parquet"))
        stock = read(base / "exp013/stock.csv")
        official = read(base / "exp013/swapped.csv")
        baseline = read(early / "submission_pre_apex_extlib.csv")
        unique = read(early / "submission_pre_uniq.csv")
        frozen = pd.read_parquet(pin(early / "frozen_candidate_evidence.parquet"))
        lm = frozen.groupby("molecule_id").library_max.max()
        if len(stock) != (204 if prior else 268) or set(stock.index) != set(lm.index):
            raise ValueError("Unexpected replay input")
        state = {}
        for channel, flag in [("ice", "iceberg_scored"), ("gl", "glacier_scored")]:
            path = sims / f"{channel}_work/{channel}_out.json"
            scores = json.loads(pin(path).read_text())
            valid = {
                m for m, v in scores.items() if any(x is not None for x in v.values())
            }
            if valid != set(evidence.loc[evidence[flag], "molecule_id"]):
                raise ValueError("Simulator coverage mismatch")
            state[f"_{channel}_out"] = scores
            evidence[channel] = [
                scores.get(m, {}).get(s)
                for m, s in zip(evidence.molecule_id, evidence.smiles)
            ]
        keys = dict(zip(evidence.smiles, evidence.c2_key))
        formula = dict(zip(evidence.smiles, evidence.formula))
        library = evidence.groupby("molecule_id").library_max.max().to_dict()
        alternate = stock.copy()
        for mid, rows in evidence.sort_values("rank").groupby("molecule_id"):
            if rows.smiles.tolist() != stock.at[mid].split(";"):
                raise ValueError(f"Rank mismatch for {mid}")
            if rows.all_neural_maps_present.iloc[0]:
                for key, col in CHANNELS.items():
                    state.setdefault(key, {})[mid] = dict(zip(rows.smiles, rows[col]))
            physics = [s for s in ("ice", "gl") if rows[s].notna().any()]
            if lm.at[mid] >= 0.825 or (
                positive.at[mid]
                and baseline.at[mid].split(";")[0] == unique.at[mid].split(";")[0]
            ):
                continue
            winner = w3_winner(rows, physics)
            if winner > 1:
                items = rows.smiles.tolist()
                items.insert(0, items.pop(winner - 1))
                alternate.at[mid] = ";".join(items)

        def swap(
            current: pd.Series,
            state: dict = state,
            library: dict = library,
            formula: dict = formula,
            keys: dict = keys,
        ) -> pd.Series:
            order = current.str.split(";").to_dict()
            picks = c2("a", order, state, library, 0.825, formula.get, keys.get, 10)[0]
            updated = current.copy()
            for item in picks[:15]:
                mid = item["mid"]
                items = order[mid]
                items.remove(item["chal"])
                updated.at[mid] = ";".join([item["chal"], *items])
            return updated

        if not swap(stock).equals(official):
            raise ValueError("C2 archive mismatch")
        proposed = swap(alternate)
        changed = proposed[proposed.ne(official)].rename("smiles").reset_index()
        if prior:
            control = pd.read_parquet(
                pin(root / "EXP-018/policy-comparison/paired.parquet")
            )
            old = (
                control[control.variant.eq("sanpier")]
                .set_index("molecule_id")
                .variant_rank
            )
        else:
            old = (
                pd.read_csv(pin(root / "EXP-022/paired/ranks.csv"))
                .set_index("molecule_id")
                .sanpier
            )
        ranks = truth.loc[stock.index, ["fold", "panel"]].copy()
        ranks["control"] = old
        ranks["w3"] = alternate.ne(stock)
        ranks["changed"] = proposed.ne(official)
        ranks["variant"] = ranks.control
        if len(changed):
            labels = truth.loc[changed.molecule_id]
            updated = pd.Series(first_correct_ranks(labels, changed))
            if not np.isclose(
                mrr_at_25(labels, changed), (1 / updated.replace(0, np.inf)).mean()
            ):
                raise ValueError("Score mismatch")
            ranks.loc[updated.index, "variant"] = updated
        if (
            ranks.isna().any().any()
            or ranks.variant.gt(0).ne(ranks.control.gt(0)).any()
        ):
            raise ValueError("Recall or ID mismatch")
        ranks.to_csv(output / f"{name}-ranks.csv")
        proposed.to_csv(output / f"{name}-lists.csv")
        for panel, group in ranks.groupby("panel"):
            for fold, part in [("all", group), *group.groupby("fold")]:
                a, b = part.control, part.variant
                before, after = 1 / a.replace(0, np.inf), 1 / b.replace(0, np.inf)
                delta = after - before
                lo, hi = _delta_interval(delta.to_numpy(dtype=float))
                results.append(
                    {
                        "version": name,
                        "panel": panel,
                        "fold": fold,
                        "n": len(part),
                        "w3": part.w3.sum(),
                        "changed": part.changed.sum(),
                        "wins": (b.eq(1) & a.ne(1)).sum(),
                        "losses": (a.eq(1) & b.ne(1)).sum(),
                        "top1": b.eq(1).sum(),
                        "recall": b.gt(0).sum(),
                        "control": before.mean(),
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
