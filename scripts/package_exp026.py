"""Build a private, offline CPU trainer with the exact serving feature code."""

import ast
import json

from scripts.package_exp012 import ROOT, digest, replace_once
from scripts.package_exp022 import HERE, code_hash, load

OUT = HERE / "EXP-026/v2"
DECODED = HERE / "EXP-013/decoded-audit"
OLD_ENERGY = "return float(a.mean()) if len(a) else 25.0"
NEW_ENERGY = "return float(a.mean()) if len(a) and np.isfinite(a).all() else 25.0"
PIN = "90af83b179e38273c2a3e7f6bd6719f3dabc062404f87c06b09664926f5a519e"
RUN = """
import tempfile
with tempfile.TemporaryDirectory() as tmp:
    for name, source in files.items():
        (Path(tmp) / name).write_text(source)
    env = {**os.environ, 'PYTHONHASHSEED': '42', 'OPENBLAS_NUM_THREADS': '1',
           'MKL_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1', 'NUMBA_NUM_THREADS': '1',
           'NUMBA_THREADING_LAYER': 'workqueue'}
    subprocess.run([sys.executable, '-u', str(Path(tmp)/'train_rows.py')],
                   cwd=tmp, check=True, env=env, timeout=27000)
"""


def build() -> None:
    raw = (DECODED / "frozen_32.py").read_bytes()
    if digest(raw) != PIN:
        raise ValueError("Unexpected feature extraction source")
    files = ast.literal_eval(
        next(
            n.value
            for n in ast.parse(raw).body
            if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "ENG_FILES"
        )
    )
    files["casmi_engine.py"] = replace_once(
        files["casmi_engine.py"], OLD_ENERGY, NEW_ENERGY
    )
    files.update(
        {
            "train_rows.py": (ROOT / "scripts/exp026_rows.py").read_text(),
            "exp026_metric.py": (ROOT / "src/metrics.py").read_text(),
        }
    )
    for name, source in files.items():
        compile(source, name, "exec")
    src = (DECODED / "frozen_02.py").read_text() + "\nfiles=" + repr(files) + "\n" + RUN
    compile(src, "train", "exec")
    meta, _ = load(HERE / "EXP-020/kaggle-ready")
    parent, nb = load(HERE / "EXP-023/banany/ready")
    slug = "casmi26-exp026-ranker-rows"
    meta.update(
        id=f"aleixlopez/{slug}",
        title="CASMI26 EXP026 Ranker Rows",
        code_file=slug + ".ipynb",
        dataset_sources=[
            s
            for s in parent["dataset_sources"]
            if "attributed-v4g" in s or "rdkit-" in s
        ],
    )
    assert (
        len(meta["dataset_sources"]) == 2
        and not meta["enable_gpu"]
        and meta["is_private"]
        and not meta["enable_internet"]
    )
    settings = nb["metadata"]["kaggle"]
    settings.update(isGpuEnabled=False, accelerator="none")
    settings.pop("dockerImageVersionId", None)
    settings["dataSources"] = [
        p
        for p in settings["dataSources"]
        if p["sourceId"] in (143318, 23332403, 19518628)
    ]
    nb["cells"] = [
        {
            "cell_type": "code",
            "id": "ranker-rows",
            "execution_count": None,
            "metadata": {},
            "source": src,
            "outputs": [],
        }
    ]
    out = OUT / "ready"
    out.mkdir(exist_ok=False, parents=True)
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    (out / meta["code_file"]).write_text(json.dumps(nb))
    receipt = {
        "code_sha256": code_hash(nb),
        "hashes": {k: digest(v.encode()) for k, v in files.items()},
        "settings": settings,
        "meta": meta,
    }
    (OUT / "package-receipt.json").write_text(json.dumps(receipt, indent=2))
    print(receipt["code_sha256"])


if __name__ == "__main__":
    build()
