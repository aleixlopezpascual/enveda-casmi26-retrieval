"""Tests for training masks and consistency of the fingerprint feature tables."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.package_exp026 import NEW_ENERGY
from scripts.validate_exp023 import sha256
from scripts.validate_exp026 import validate
from src.validate_retrieval import identity_fold


def test_energy_default() -> None:
    parser = (
        "def parse(v):\n    a = np.abs(np.atleast_1d(np.asarray(v,float)))\n    "
        + NEW_ENERGY
    )
    scope = {"np": np}
    exec(compile(parser, "fixture", "exec"), scope)  # noqa: S102
    parse = scope["parse"]
    assert parse(None) == parse([]) == parse([np.nan]) == 25.0
    assert parse([-20.0, 40.0]) == 30.0


def test_manifest_exclusions_and_paired_row_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "output"
    out.mkdir()
    keys = [f"key{x}" for x in range(151)]
    g = pd.DataFrame(
        {
            "key": keys,
            "fold": list(map(identity_fold, keys)),
            "n": 2,
            "position": 1,
            "ingest_lib": "massbank",
        }
    )
    g.to_csv(out / "exp026-groups.csv", index=False)
    panels = {}
    for panel, name in [("identity-audited", "other"), ("covered", "key1")]:
        panels[panel] = tmp_path / f"{panel}.csv"
        pd.DataFrame({"scorer_key": [name]}).to_csv(panels[panel], index=False)
    monkeypatch.setattr("scripts.validate_exp026.PANELS", panels)
    count = len(g) * 4
    x = np.zeros((count, 31), np.float32)
    x[:, 15] = 1
    y = np.tile([0, 1], count // 2)
    group = np.repeat(np.arange(len(g)), 4)
    mask = np.tile([0, 0, 1, 1], len(g))
    p, q = out / "exp026-a.npz", out / "exp026-b.npz"
    np.savez(p, X=x, Y=y, M=mask, group=group)
    (tmp_path / "package-receipt.json").write_text(
        json.dumps({"meta": {"id": "fixture"}})
    )
    for invert in (False, True):
        np.savez(
            q,
            X=np.zeros((count, 51)),
            Y=y,
            S=(1 - mask if invert else mask),
            group=group,
            blocks=["base", "libx", "anapol", "fragx"],
        )
        (out / "exp026-receipt.json").write_text(
            json.dumps(
                {
                    "groups": len(g),
                    "rows": count,
                    "sha_a": sha256(p),
                    "sha_b": sha256(q),
                }
            )
        )
        if not invert:
            assert validate(tmp_path)["excluded"] == [1]
        else:
            with pytest.raises(ValueError, match="Rankers disagree"):
                validate(tmp_path)
