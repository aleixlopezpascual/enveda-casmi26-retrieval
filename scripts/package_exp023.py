"""Build a private, full-workload scoring candidate without replay inputs."""

import argparse
import json
from pathlib import Path
from typing import Literal

from scripts.compare_c2_policies import BANANY_SHA, SANPIER_SHA
from scripts.package_exp012 import (
    ROOT,
    adapt_frozen,
    cell_text,
    decode_wrapper,
    digest,
    patch_cell,
    replace_once,
    wrap,
)
from scripts.package_exp013 import ORIGINAL
from scripts.package_exp022 import HERE, code_hash, load, reduce_stack, save

BANANY = HERE / "public-research-2026-12-10/screenshot/lock/decoded/39.py"
Policy = Literal["banany", "sanpier"]
SWITCH = (
    "IS_RERUN = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or "
    "TEST_SIGNATURE != '654e030e4173780e945252b4a5adf70b'"
)
PREFLIGHT = """
IS_RERUN = True
_exp_ids = pd.read_parquet(COMP / 'test.parquet', columns=['molecule_id', 'spectrum_id'])
assert len(_exp_ids) and _exp_ids.notna().all().all() and _exp_ids.spectrum_id.is_unique
assert _exp_ids.molecule_id.astype(str).str.strip().ne('').all()
"""
POSTFLIGHT = """
import resource as _exp_resource
from functools import cache as _exp_cache
from rdkit import rdBase as _exp_rdkit

def _exp_export():
    started = time.time()
    execution = json.loads((ROOT / "execution_receipt.json").read_text())
    proof = json.loads((ROOT / "v43_execution_receipt.json").read_text())
    assert execution["mode"] == "submission" and execution["is_full_run"]
    assert execution["source_adaptations"] == [30, 32, 48, 50]
    expected = set(_exp_ids.molecule_id.astype(str))
    assert execution["processed_molecules"] == len(expected)
    assert proof["placeholder_rows"] == 0 and set(proof["processed_ids"]) == expected
    assert proof["engine2_lists"] == proof["engine2_nonempty"] == 0
    assert not (ROOT / "analog_cands.json").exists() and not (ROOT / "eng_lists.json").exists()
    assert SAMPLE_IDS and set(SAMPLE_IDS) == expected and len(SAMPLE_IDS) == len(expected)
    if "C2_ARM" in globals():
        assert C2_CAP == 15 and C2_LIB_GUARD == 0.825 and C2_ARM == "a"
    else:
        assert time.time() - NB_T0 >= 7.5 * 3600
    assert _exp_rdkit.rdkitVersion == "2026.03.3"
    path = ROOT / "submission.csv"
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert list(frame.columns) == ["molecule_id", "smiles"]
    assert frame.molecule_id.is_unique and set(frame.molecule_id) == expected
    ns = {}
    exec(compile(__METRIC__, "src/metrics.py", "exec"), ns)
    key = _exp_cache(ns["canonicalize_smiles"])
    counts = []
    fields = []
    removed = 0
    for mid, field in frame.itertuples(index=False, name=None):
        keep = {}
        candidates = field.split(";")
        for value in candidates:
            smiles = value.strip()
            identity = key(smiles) if smiles else None
            if identity:
                keep.setdefault(identity, smiles)
        values = list(keep.values())[:25]
        if not values:
            raise ValueError(f"Empty valid shortlist for {mid}")
        counts.append(len(values))
        fields.append(";".join(values))
        removed += len(candidates) - len(values)
    frame["smiles"] = fields
    temporary = ROOT / "submission.csv.tmp"
    frame.to_csv(temporary, index=False)
    assert pd.read_csv(temporary, dtype=str, keep_default_na=False).equals(frame)
    os.replace(temporary, path)
    audit_path = ROOT / "c2a_real_audit.json"
    audit = json.loads(audit_path.read_text()) if audit_path.exists() else {}
    record = {
        "policy": __POLICY__, "spectra": len(_exp_ids), "molecules": len(frame),
        "minimum": min(counts), "maximum": max(counts), "removed": removed,
        "engine2_lists": proof["engine2_lists"], "placeholders": proof["placeholder_rows"],
        "vt": (ROOT / "vt_lists.json").is_file(), "neural": audit.get("e160", {}),
        "swaps": audit.get("written"), "reason": audit.get("reason"),
        "export_seconds": time.time() - started, "seconds": time.time() - NB_T0,
        "rss_kib": _exp_resource.getrusage(_exp_resource.RUSAGE_SELF).ru_maxrss,
        "child_rss_kib": _exp_resource.getrusage(_exp_resource.RUSAGE_CHILDREN).ru_maxrss,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    (ROOT / "exp023-proof.json").write_text(json.dumps(record, indent=2))
    print("EXP023 complete", record, flush=True)

_exp_export()
"""


def package(output: Path, policy: Policy = "banany") -> dict:
    meta, notebook = load(HERE / "EXP-013/kaggle-staged")
    if code_hash(notebook) != ORIGINAL or policy not in ("banany", "sanpier"):
        raise ValueError("Unexpected source or policy")
    if any("exp012" in item or "neon" in item for item in meta["dataset_sources"]):
        raise ValueError("Forbidden diagnostic or Neon input")
    cells = notebook["cells"]
    reduce_stack(cells)
    patch_cell(cells, 5, SWITCH, PREFLIGHT, encoded=True)
    frozen, frozen_sha = adapt_frozen(
        decode_wrapper(cell_text(cells[11])), submission=True, without_engine2=True
    )
    if "CASMI_REPLAY_DIR" in frozen or "casmi22_replay" in frozen:
        raise ValueError("Diagnostic code in scoring notebook")
    cells[11]["source"] = wrap(frozen)
    if (
        digest(cell_text(cells[59]).encode()) != SANPIER_SHA
        or digest(BANANY.read_bytes()) != BANANY_SHA
    ):
        raise ValueError("Unexpected C2 code")
    if policy == "banany":
        cells[59]["source"] = BANANY.read_text()
    patch_cell(
        cells,
        59,
        "k = Chem.MolToInchiKey(te.Canonicalize(m))[:14] if m is not None else None",
        "if m is not None:\n                    Chem.RemoveStereochemistry(m)\n"
        "                k = Chem.MolToInchiKey(te.Canonicalize(m))[:14] if m is not None else None",
    )
    # Reserve time for score-key validation and output even when the upstream stages are slow.
    vt = decode_wrapper(cell_text(cells[48]))
    cells[48]["source"] = wrap(replace_once(vt, "8.75 * 3600", "8.0 * 3600"))
    for index in (54, 57, 59):
        source = cell_text(cells[index])
        cells[index]["source"] = (
            "if time.time() - NB_T0 < 7.5 * 3600:\n    exec(compile("
            + repr(source)
            + ", 'optional', 'exec'), globals())\n"
        )
    metrics = (ROOT / "src/metrics.py").read_text()
    post = replace_once(POSTFLIGHT, "__METRIC__", repr(metrics))
    cells[61]["source"] = replace_once(post, "__POLICY__", repr(policy))
    receipt = save(meta, notebook, output, f"CASMI26 EXP023 {policy.title()} Reduced")
    receipt.update(
        policy=policy,
        frozen_sha=frozen_sha,
        original=ORIGINAL,
        metrics_sha=digest(metrics.encode()),
    )
    (output.parent / "package-receipt.json").write_text(
        json.dumps(receipt, indent=2) + "\n"
    )
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--policy", choices=["banany", "sanpier"], default="banany")
    args = parser.parse_args()
    print(package(args.output, args.policy))
