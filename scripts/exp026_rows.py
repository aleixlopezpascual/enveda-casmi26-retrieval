"""Private Kaggle training entry point for paired Engine 2 ranking tables.

The packager writes the pinned serving modules and the official scorer alongside
this script. Only competition training spectra enter the query and index sets.
"""

import gc
import hashlib
import json
import os
import random
import resource
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any

import casmi_engine as engine
import numpy as np
import pandas as pd
import pv
import pv_fp
import pyarrow.parquet as pq
import torch
from exp026_metric import canonicalize_smiles
from rdkit import RDLogger, rdBase

ROOT = Path("/kaggle/working")
TRAIN_SHA = "9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98"
FP = {
    "fp_merged_m1.pt": "261529c823825cbe2028684bbf7214a95a7e631ca9f656336d577c507cce8294",
    "fp_single_s2.pt": "c19aa29016ed4d7a67bac38105b8fa5076c696c29eb66a504558c9b2e52b614a",
}
SOURCES = {"massbank", "msdial"}
REFS = {"gnps", "riken", "mona", "pluskal_ms2", "spectraverse", "drug_plus", "masaryk"}
BLOCKS = ("base", "libx", "anapol", "fragx")
key = lru_cache(maxsize=250000)(canonicalize_smiles)
START = time.monotonic()
EXCLUDED = Counter()


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def log(*args: Any) -> None:
    print(round(time.monotonic() - START), *args, flush=True)


def peak_hash(mz: np.ndarray, intensity: np.ndarray) -> bytes:
    if len(mz) != len(intensity):
        raise ValueError("Unaligned training spectrum")
    pairs = np.column_stack((mz, intensity)).astype("<f4")
    return hashlib.blake2b(
        pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))].tobytes(), digest_size=16
    ).digest()


def sample(train: Path) -> pd.DataFrame:
    columns = [
        "ingest_lib",
        "normalized_smiles",
        "precursor_mz",
        "instrument_type",
        "ionization_mode",
        "adduct",
        "collision_energy_ev",
        "ms2_mzs",
        "ms2_normalized_intensities",
        "num_peaks",
    ]
    parts = []
    for batch in pq.ParquetFile(train).iter_batches(16384, columns=columns):
        frame = batch.to_pandas()
        take = frame.ingest_lib.isin(SOURCES) & frame.precursor_mz.between(160, 600)
        take &= frame.adduct.isin(["[M+H]+", "[M-H]-"]) & frame.num_peaks.ge(8)
        if take.any():
            parts.append(frame.loc[take].copy())
    frame = pd.concat(parts, ignore_index=True).dropna(subset=["normalized_smiles"])
    frame["molecule_id"] = frame.normalized_smiles.map(key)
    frame = frame.dropna(subset=["molecule_id"]).sort_values(
        "num_peaks", ascending=False, kind="stable"
    )
    frame = (
        frame.drop_duplicates("molecule_id")
        .sort_values("molecule_id")
        .sample(frac=1, random_state=42)
    )
    selected = []
    for r in frame.itertuples():
        mass = pv.neutral_mass(
            np.array([r.precursor_mz]), np.array([r.adduct], dtype=object)
        )[0]
        if not np.isfinite(mass):
            EXCLUDED["invalid_mass"] += 1
            continue
        candidates = engine.pool_window(mass, engine.CFG.PPM_WIN)
        if not 8 <= len(candidates) <= 240:
            EXCLUDED["window_size"] += 1
            continue
        if r.molecule_id not in engine.POOL["keys"][candidates]:
            EXCLUDED["unavailable_in_pool_index"] += 1
            continue
        selected.append(r.Index)
        if len(selected) == 640:
            break
    return frame.loc[selected].reset_index(drop=True)


def mask_references(lib: dict, train: Path, queries: pd.DataFrame) -> np.ndarray:
    source = pq.read_table(train, columns=["ingest_lib"]).column(0).to_pandas()
    allowed = (
        source.isin(REFS).to_numpy() & (lib["row_p"] >= 0) & np.isfinite(lib["nm"])
    )
    EXCLUDED["source_or_unindexed"] = int((~allowed).sum())
    exact = {
        peak_hash(r.ms2_mzs, r.ms2_normalized_intensities) for r in queries.itertuples()
    }
    sizes = {len(x) for x in queries.ms2_mzs}
    held = set(queries.molecule_id)
    same = np.zeros(len(allowed), dtype=bool)
    for i in np.flatnonzero(allowed):
        a, b = lib["off"][i : i + 2]
        if b - a in sizes and peak_hash(lib["mz"][a:b], lib["it"][a:b]) in exact:
            allowed[i] = False
            EXCLUDED["exact_copy"] += 1
            continue
        smi = lib["smi"][i]
        label = key(smi) if isinstance(smi, str) else None
        if not label:
            allowed[i] = False
            EXCLUDED["missing_scorer_key"] += 1
            continue
        same[i] = label in held
    lib["row_p"][~allowed] = -1
    EXCLUDED["held_out_identity"] = int(same.sum())
    log("reference masks", EXCLUDED, "valid", int(allowed.sum()))
    return same


def main() -> None:
    RDLogger.DisableLog("rdApp.*")
    random.seed(42)
    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(1)
    assert rdBase.rdkitVersion == "2026.03.3"
    train = Path(engine.find("train.parquet"))
    assert digest(train) == TRAIN_SHA
    model_paths = [engine.find("casmi26-fp-models-v2/" + name) for name in FP]
    assert all(digest(Path(p)) == FP[Path(p).name] for p in model_paths)
    bits = Path(engine.find("coco_fp.npy")).with_name("fp_bits.npy")
    assert (
        digest(bits)
        == "a61e372fc41091bf5c7467e08134081266262665077cb9e2c56d73e4887f3013"
    )
    find = engine.find
    engine.find = lambda s: str(bits) if s == "fp_bits.npy" else find(s)
    engine.CFG.N_ANALOG = 200
    workers = min(4, os.cpu_count() or 1)
    lib = engine.load_library(train)
    engine.POOL = engine.build_pool(lib, workers)
    lib["row_p"] = (
        engine.POOL["k2i"].reindex(lib["ik"]).fillna(-1).values.astype(np.int64)
    )
    del lib["ik"]
    queries = sample(train)
    missing_ce = queries.collision_energy_ev.map(
        lambda x: x is None or not np.isfinite(np.asarray(x, dtype=float)).all()
    )
    log("queries using missing-energy default", int(missing_ce.sum()))
    assert queries.collision_energy_ev.map(engine.parse_ce).map(np.isfinite).all()
    log("queries", len(queries), queries.ingest_lib.value_counts().to_dict())
    assert len(queries) >= 250 and queries.molecule_id.is_unique
    same = mask_references(lib, train, queries)
    del lib["smi"]
    single, merged, width = pv_fp.load_fp_models(model_paths, "cpu")
    assert len(single) == len(merged) == 1 and width == 6930
    records = []
    for regime in (0, 1):
        if regime:
            lib["row_p"][same] = -1
        idx = engine.build_index(lib)
        if regime:
            assert not same[idx["lib_rows"]].any()
        _, rows = engine.compute_channels(lib, idx, (single, merged, "cpu"), queries)
        records.append(rows)
        del idx
        gc.collect()
        log("completed regime", regime)
    del lib, single, merged
    gc.collect()
    engine.compute_frag(records[0], workers)
    log("fragment evidence ready")
    xa, xb, labels, regimes, groups = [], [], [], [], []
    manifest = []
    for a, b in zip(*records, strict=True):
        assert a["mid"] == b["mid"] and np.array_equal(a["cand"], b["cand"])
        if any(
            row["zlog"] is None or not np.isfinite(row["zlog"]).all() for row in (a, b)
        ):
            EXCLUDED["missing_fp_output"] += 1
            continue
        if not np.allclose(a["zlog"], b["zlog"], atol=1e-5):
            EXCLUDED["inconsistent_paired_logits"] += 1
            continue
        mid = a["mid"]
        smiles = engine.POOL["smiles"][a["cand"]]
        keys = [key(s) for s in smiles]
        y = np.array([int(k == mid) for k in keys], np.int8)
        if y.sum() != 1 or None in keys:
            EXCLUDED["ambiguous_or_invalid_group"] += 1
            continue
        if a["lib_cnt"][y == 1].item() == 0:
            EXCLUDED["no_independent_reference"] += 1
            continue
        if b["lib_cnt"][y == 1].item() != 0:
            EXCLUDED["pool_key_alias"] += 1
            continue
        for name in ("frag", "frag_ad", "frag_mean", "frag_pol"):
            b[name] = a[name]
        fps = engine.pool_fps(a["cand"])
        for mode, r in enumerate((a, b)):
            x = engine.blk_base(r, fps)
            q = dict(r, zlog=None)
            v = np.hstack([engine.BLOCKS[name](q, fps) for name in BLOCKS])
            assert x.shape == (len(y), 31) and v.shape == (len(y), 51)
            assert np.isfinite(x).all() and np.isfinite(v).all()
            xa.append(x)
            xb.append(v)
            labels.append(y)
            regimes.append(np.full(len(y), mode, np.int8))
            groups.append(np.full(len(y), len(manifest), np.int32))
        manifest.append(
            {
                "key": mid,
                "n": len(y),
                "position": int(y.argmax()),
                "candidates": hashlib.sha256("|".join(keys).encode()).hexdigest(),
                "fold": int.from_bytes(
                    hashlib.blake2b(f"42:{mid}".encode(), digest_size=8).digest(), "big"
                )
                % 5,
            }
        )
        if len(manifest) % 100 == 0:
            log("paired groups", len(manifest))
    assert len(manifest) >= 150, (len(manifest), EXCLUDED)
    y, s, g = map(np.concatenate, (labels, regimes, groups))
    a_path = ROOT / "exp026-a.npz"
    b_path = ROOT / "exp026-b.npz"
    np.savez_compressed(a_path, X=np.vstack(xa).astype(np.float32), Y=y, M=s, group=g)
    np.savez_compressed(
        b_path,
        X=np.vstack(xb).astype(np.float32),
        Y=y,
        S=s,
        group=g,
        blocks=np.array(BLOCKS),
    )
    pd.DataFrame(manifest).merge(
        queries[["molecule_id", "ingest_lib", "adduct"]],
        left_on="key",
        right_on="molecule_id",
        validate="1:1",
    ).to_csv(ROOT / "exp026-groups.csv", index=False)
    receipt = {
        "train": TRAIN_SHA,
        "models": FP,
        "seed": 42,
        "torch": torch.__version__,
        "rdkit": rdBase.rdkitVersion,
        "groups": len(manifest),
        "rows": len(y),
        "excluded": EXCLUDED,
        "sha_a": digest(a_path),
        "sha_b": digest(b_path),
        "rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "seconds": time.monotonic() - START,
    }
    (ROOT / "exp026-receipt.json").write_text(json.dumps(receipt, indent=2))
    log(receipt)


if __name__ == "__main__":
    main()
