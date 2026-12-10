"""Replay an earlier rank-1 choice on an unchanged set of late-stage candidates."""

import argparse
import json
from functools import cache
from pathlib import Path

import pandas as pd
from rdkit import rdBase

from .metrics import COLUMNS, MAX_RANK, canonicalize_smiles
from .validate_ranking import _align, _read, compare_rankings


def lock_leaders(early: pd.DataFrame, late: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Move the early scorer identity to rank 1 only if it survives in the late list."""
    if not early.index.equals(late.index):
        raise ValueError("Early and late stages must contain the same ordered molecule IDs")
    scoring_key = cache(canonicalize_smiles)
    predictions = []
    audit = []
    with rdBase.BlockLogs():
        for molecule_id, field in late["smiles"].items():
            candidate_list = field.split(";") if field else []
            keys = [scoring_key(guess) for guess in candidate_list]
            if len(keys) > MAX_RANK or None in keys or len(keys) != len(set(keys)):
                raise ValueError(f"Malformed or canonically duplicate late candidates for {molecule_id!r}")
            first = early.at[molecule_id, "smiles"].partition(";")[0]
            leader = scoring_key(first) if first else None
            if first and leader is None:
                raise ValueError(f"Invalid early leader for {molecule_id!r}")
            position = keys.index(leader) if leader in keys else -1
            if position > 0:
                candidate_list.insert(0, candidate_list.pop(position))
            predictions.append((molecule_id, ";".join(candidate_list)))
            audit.append((molecule_id, position + 1, position > 0))
    return pd.DataFrame(predictions, columns=COLUMNS), pd.DataFrame(
        audit, columns=["molecule_id", "early_leader_late_rank", "lock_changed"],
    )


def replay(truth_path: Path, early_path: Path, late_path: Path, output: Path) -> dict[str, object]:
    truth = _read(truth_path, COLUMNS).sort_index()
    early = _align(_read(early_path, COLUMNS), truth, early_path)
    late = _align(_read(late_path, COLUMNS), truth, late_path)
    locked, audit = lock_leaders(early, late)
    output.mkdir(parents=True, exist_ok=True)
    locked_path = output / "locked.csv"
    locked.to_csv(locked_path, index=False)
    summary, paired = compare_rankings(truth_path, late_path, {"early": early_path, "lock": locked_path})
    paired = paired.merge(audit, how="left", on="molecule_id", validate="many_to_one")
    summary.to_csv(output / "summary.csv", index=False)
    paired.to_csv(output / "paired.csv", index=False)
    receipt = {
        "molecules": len(audit),
        "lock_changes": int(audit["lock_changed"].sum()),
        "early_leader_missing_late": int(audit["early_leader_late_rank"].eq(0).sum()),
        "pooled": summary.loc[summary["slice"].eq("pooled")].to_dict("records"),
    }
    (output / "replay.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--early", type=Path, required=True)
    parser.add_argument("--late", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(replay(args.truth, args.early, args.late, args.output), indent=2))


if __name__ == "__main__":
    main()
