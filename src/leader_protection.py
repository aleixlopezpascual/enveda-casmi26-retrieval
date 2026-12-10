"""Apply the frozen rank-one gate and export a label-free paired replay."""

import json
import math
from collections import defaultdict
from pathlib import Path

import pandas as pd

from .data import open_spectra
from .metrics import MAX_RANK, canonicalize_smiles
from .models import SPECTRUM_COLUMNS, QuerySpectrum, retrieve

STRONG_COSINE = 0.95


def promote_supported_leader(before: list[tuple[str, str]], after: list[str], support: float) -> list[str]:
    """Move a supported early leader to the front of the final ranking if present."""
    if not before or not math.isfinite(support) or support < STRONG_COSINE:
        return after
    for position, value in enumerate(after):
        if canonicalize_smiles(value) == before[0][0]:
            return [value] + after[:position] + after[position + 1:] if position else after
    return after


def _rankings(path: Path, expected_ids: set[str]) -> dict[str, str]:
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if (list(frame.columns) != ["molecule_id", "smiles"] or not frame.molecule_id.is_unique
            or set(frame.molecule_id) != expected_ids or frame.smiles.eq("").any()):
        raise ValueError(f"Invalid replay ranking snapshot at {path}")
    return dict(frame.itertuples(index=False, name=None))


def write_shadow_replay(data: Path, early_path: Path, stock_path: Path, output: Path) -> dict[str, int]:
    """Export both arms using the same stock ranking and the EXP-011 cosine transform."""
    with open_spectra("test", data) as reader:
        rows = reader.read(columns=["molecule_id", *SPECTRUM_COLUMNS]).to_pylist()
    ids = {row["molecule_id"] for row in rows}
    early = _rankings(early_path, ids)
    stock = _rankings(stock_path, ids)
    leaders = {mid: value.split(";", 1)[0] for mid, value in early.items()}
    keys = {mid: canonicalize_smiles(smiles) for mid, smiles in leaders.items()}
    supported = defaultdict(list)
    queries = [QuerySpectrum.from_row(*(row[name] for name in SPECTRUM_COLUMNS)) for row in rows]
    evidence = retrieve(queries, data, excluded_library="enveda-180", drop_exact_query_spectra=True)
    for row, candidates in zip(rows, evidence, strict=True):
        mid = row["molecule_id"]
        key = keys[mid]
        if key is not None and key in candidates:
            supported[mid].append(candidates[key][0])

    output.mkdir(parents=True, exist_ok=True)
    protected = []
    audit = []
    for mid, answer in stock.items():
        final = answer.split(";")
        final_keys = [canonicalize_smiles(smiles) for smiles in final]
        if not 1 <= len(final) <= MAX_RANK or None in final_keys or len(set(final_keys)) != len(final_keys):
            raise ValueError(f"Invalid final candidate list for {mid}")
        key = keys[mid]
        cosine = max(supported[mid], default=math.nan)
        revised = promote_supported_leader([(key, leaders[mid])] if key else [], final, cosine)
        rank = final_keys.index(key) + 1 if key in final_keys else None
        protected.append((mid, ";".join(revised)))
        audit.append((mid, key, cosine, rank, cosine >= STRONG_COSINE, final != revised))

    pd.DataFrame(protected, columns=["molecule_id", "smiles"]).to_csv(output / "protected.csv", index=False)
    detail = pd.DataFrame(audit, columns=["molecule_id", "early_leader_key", "fragment_cosine", "stock_rank",
                                          "strong_support", "changed"])
    detail.to_csv(output / "support.csv", index=False)
    receipt = {"molecules": len(ids), "spectra": len(rows), "with_reference": int(detail.fragment_cosine.notna().sum()),
               "strong_support": int(detail.strong_support.sum()), "promotions": int(detail.changed.sum())}
    (output / "gate-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt
