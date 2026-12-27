"""Build an offline Kaggle diagnostic for the Banany and Iter17 interaction."""

import argparse
import ast
import io
import json
from pathlib import Path

import pandas as pd

from scripts.package_exp012 import NOVEL, cell_text, digest, load_notebook, wrap

NOTEBOOK = "aleixlopez/casmi26-exp019-iter17-policy-replay"
ITER17_SHA = "205b3a94ddf7088b3a5b726b8ae65658cf7ba6eeb9b43c770ef748f51cb4a2ae"
PARENT_SHA = "17606bc3db94a8bcedc2bb0c2595bc4f9e2054f65e308243a16f1d441cc413f3"
CHANNELS = {"v10": "v10", "v9": "v9", "cp": "crossphys", "v11": "v11"}
# Linux x86-64 distribution checksums from https://pypi.org/project/rdkit/2026.3.3/.
RDKIT_WHEEL_SHA256 = {
    "cp311": "49daed64f54ca589590cf63c5ec4c43afb94301cdf4ca85fec270fcd675e2c4d",
    "cp312": "c69a40ad52a2489cf592d55b41f5f6fa482f028341c038f3ed7d6b46834d1d3d",
    "cp313": "9a21f96d92c434c32a4c0d1cc6ebde5f0e57ddbbf24cbfbfd085a3a80e1ceab3",
    "cp314": "b7e920729e5f1e5708dd3a239bae461ae913a199befb36bf6c14faffc0217717",
}

RUN = '''
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

if os.environ.get("KAGGLE_IS_COMPETITION_RERUN", "").lower() not in {"", "0", "false"}:
    raise RuntimeError("EXP-019 is a labeled replay and cannot run for competition scoring")

INPUT = Path("/kaggle/input")
ROOT = Path("/kaggle/working/exp019")
ROOT.mkdir()
spectra = next(
    (p for p in sorted(INPUT.rglob("casmi22_replay.parquet"))
     if hashlib.sha256(p.read_bytes()).hexdigest() == SPECTRA_SHA),
    None,
)
if spectra is None:
    raise FileNotFoundError("Could not find the pinned 204-molecule spectra")
print("Verified replay spectra:", spectra, flush=True)
python_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
expected_wheel_hash = RDKIT_WHEEL_SHA256.get(python_tag)
if expected_wheel_hash is None:
    raise RuntimeError(f"No pinned RDKit wheel for {python_tag}")
wheel_name = f"rdkit-2026.3.3-{python_tag}-{python_tag}-manylinux_2_28_x86_64.whl"
wheel = None
for candidate in sorted(INPUT.rglob(wheel_name)):
    with candidate.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() == expected_wheel_hash:
            wheel = candidate
            break
if wheel is None:
    raise FileNotFoundError(f"Could not find the offline RDKit wheel matching {expected_wheel_hash}")
subprocess.run([
    sys.executable, "-m", "pip", "--isolated", "install", "--no-index", "--no-deps", str(wheel),
], check=True)

from rdkit import rdBase
assert rdBase.rdkitVersion == "2026.03.3"
print("Scorer RDKit:", rdBase.rdkitVersion, flush=True)

exec(compile(ITER17, "pinned_iter17.py", "exec"))
assert torch.cuda.is_available(), "Expected the same CUDA accelerator as the archived run"
assert torch.cuda.get_device_name() == "Tesla T4"

model = next(
    (p for p in sorted(INPUT.rglob("em_fpformer_v1.pt")) if "casmi26-neon-3neural-scorers" in p.parts),
    None,
)
if model is None:
    raise FileNotFoundError("Could not find the pinned Neon dataset")
for name, expected in MODEL_HASHES.items():
    with (model.parent / name).open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected SHA-256 for model {name}")

work = ROOT / "work"
work.mkdir()
meta = {}
frames = {name: pd.read_csv(io.StringIO(csv), dtype=str, keep_default_na=False) for name, csv in RANKINGS.items()}
for name in ("sanpier", "banany"):
    before = frames[name]
    output = ROOT / f"{name}.csv"
    before.to_csv(output, index=False)
    audit = run_neon17_e160_12arch_fdb_fusion(
        work_dir=work, sub_path=output, jn4_cache=CACHE, test_parquet=spectra,
        assets_root=INPUT, lib_shield_override=SHIELD, models_dir_override=model.parent,
        alpha_jn=NEON17_ALPHA_JN, w_log=NEON17_W_LOG, rrf_alpha=NEON17_RRF_ALPHA,
        lib_shield_tau=NEON17_LIB_SHIELD_TAU, device="cuda",
    )
    assert audit["status"] == "written" and audit["all_eight_self_ok"]
    assert audit["n_active"] == audit["n_jn4_full4"] == 175
    assert audit["r1_moved"] == 0 and audit["fp_stats"]["rdkit_fail"] == audit["graph_fail"] == 0
    after = pd.read_csv(output, dtype=str, keep_default_na=False)
    assert after.molecule_id.equals(before.molecule_id)
    for old, new in zip(before.smiles, after.smiles, strict=True):
        old, new = old.split(";"), new.split(";")
        assert old[0] == new[0] and Counter(old) == Counter(new)
    if name == "sanpier":
        archive = frames["archived_after"]
        assert after.molecule_id.equals(archive.molecule_id)
        differing = int(after.smiles.ne(archive.smiles).sum())
        print(f"Sanpier archive control differences: {differing}", flush=True)
        assert differing == 0, "Replayed control differs from the archived Iter17 rankings"
    meta[name] = audit
shutil.rmtree(work)
(ROOT / "receipt.json").write_text(json.dumps(meta, indent=2) + "\\n")
'''


def package(processed: Path, output: Path) -> dict:
    novel = processed / "EXP-018"
    covered = processed / "EXP-017"
    source_dir = novel / "kaggle-readback"
    metadata, notebook = load_notebook(source_dir)
    cells = [cell_text(cell) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    if digest("\n".join(cells).encode()) != PARENT_SHA or digest(cells[44].encode()) != ITER17_SHA:
        raise ValueError("The EXP-018 replay or Iter17 source differs from its recorded checksum")
    if not metadata["is_private"] or metadata["enable_internet"] or not metadata["enable_gpu"]:
        raise ValueError("Expected private, offline GPU metadata")

    def rankings(experiment: Path) -> dict[str, str]:
        archive = experiment / "kaggle-output" / "exp015"
        return {
            "sanpier": (archive / "before.csv").read_text(),
            "banany": (experiment / "policy-comparison" / "banany.csv").read_text(),
            "archived_after": (archive / "after.csv").read_text(),
        }

    covered_rankings = rankings(covered)
    novel_rankings = rankings(novel)
    covered_frames = [pd.read_csv(io.StringIO(covered_rankings[arm]), dtype=str) for arm in ("sanpier", "banany")]
    if not covered_frames[0].equals(covered_frames[1]) or len(covered_frames[0]) != 64:
        raise ValueError("The covered cohort requires a separate Iter17 replay")

    evidence = pd.read_parquet(novel / "kaggle-output" / "exp017" / "pre-c2-evidence.parquet")
    ids = set(pd.read_csv(io.StringIO(novel_rankings["sanpier"]), dtype=str).molecule_id)
    if set(evidence.molecule_id) != ids or len(ids) != NOVEL.molecules:
        raise ValueError("Unexpected identity-audited replay IDs")
    cache: dict[str, dict[str, dict[str, float]]] = {}
    for model, column in CHANNELS.items():
        cache[model] = {
            mid: dict(zip(group.smiles, group[column], strict=True))
            for mid, group in evidence.dropna(subset=[column]).groupby("molecule_id")
        }
    archived = output.parent / "archived"
    frozen = pd.read_parquet(archived / "frozen_candidate_evidence.parquet", columns=["molecule_id", "library_max"])
    analog = pd.read_csv(archived / "analog_audit.csv", dtype={"molecule_id": str})
    shield = pd.concat([
        frozen.set_index("molecule_id")["library_max"],
        analog.set_index("molecule_id")["direct"],
    ]).groupby(level=0).max().reindex(sorted(ids)).fillna(0.0).to_dict()
    if sum(value >= 0.8 for value in shield.values()) != 29:
        raise ValueError("The archived shield must reproduce all 29 guarded molecules")

    iter17 = ast.parse(cells[44])
    if not isinstance(iter17.body[-1], ast.If) or ast.unparse(iter17.body[-1].test) != "NEON17_ON":
        raise ValueError("Could not identify the automatic Iter17 entry point")
    source = "\n".join(cells[44].splitlines()[:iter17.body[-1].lineno - 1])
    model_hashes = json.loads((processed / "EXP-015" / "package-receipt.json").read_text())["neon_asset_sha256"]
    payload = json.dumps({"RANKINGS": novel_rankings, "CACHE": cache, "SHIELD": shield, "MODEL_HASHES": model_hashes})
    launcher = f"import json\nglobals().update(json.loads({payload!r}))\n"
    launcher += (
        f"ITER17 = {source!r}\nSPECTRA_SHA = {NOVEL.spectra_sha256!r}\n"
        f"RDKIT_WHEEL_SHA256 = {RDKIT_WHEEL_SHA256!r}\n" + RUN
    )
    compile(launcher, "exp019_diagnostic", "exec")

    metadata.update(id=NOTEBOOK, title="CASMI26 EXP019 Iter17 Policy Replay")
    metadata.pop("id_no", None)
    notebook["metadata"].pop("papermill", None)
    notebook["metadata"]["kaggle"]["isGpuEnabled"] = True
    notebook["cells"] = [{
        "cell_type": "code", "id": "exp019-iter17-policy-replay", "metadata": {},
        "source": wrap(launcher), "outputs": [], "execution_count": None,
    }]
    output.mkdir(parents=True, exist_ok=False)
    content = json.dumps(notebook, ensure_ascii=False, separators=(",", ":")).encode()
    (output / metadata["code_file"]).write_bytes(content)
    (output / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    receipt = {
        "id": NOTEBOOK, "parent_code_sha256": PARENT_SHA, "iter17_code_sha256": ITER17_SHA,
        "notebook_sha256": digest(content), "diagnostic_only": True, "identity_audited_molecules": len(ids),
        "covered_cohort": "all 64 Sanpier and Banany inputs match, reuse archived outputs",
        "input_sha256": {name: digest(csv.encode()) for name, csv in novel_rankings.items()},
        "shielded": 29, "active": 175,
    }
    (output.parent / "package-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=Path("data/processed"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(package(args.processed, args.output), indent=2))
