"""Package the EXP-008 CPU notebook with one direct-library promotion rule."""

import argparse
import ast
import json
from base64 import b64decode
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from scripts.package_exp007 import DATASET, ROOT, notebook_cell, write_json
from scripts.package_exp012 import load_notebook

CONTROL_SHA = "14fe9f6261179495aa525e49cbfe3a6d757739fc6ca44d0c0517854861113424"
NOTEBOOK = "casmi26-exp020-direct-library"
CHANGED = {"src/models.py", "src/predict_analogs.py"}


def package(origin: Path, output: Path) -> dict[str, object]:
    metadata, notebook = load_notebook(origin)
    cell, = notebook["cells"]
    tree = ast.parse("".join(cell["source"]))
    assignments = {
        node.targets[0].id: node.value for node in tree.body
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
    }
    archive = b64decode(ast.literal_eval(assignments["source"].args[0]), validate=True)
    if sha256(archive).hexdigest() != CONTROL_SHA:
        raise ValueError("Expected the archived EXP-008 v3 source archive")
    if not metadata["is_private"] or metadata["enable_gpu"] or metadata["enable_internet"]:
        raise ValueError("Expected the private offline CPU configuration")
    owner, _ = metadata["id"].split("/")
    asset_hashes = ast.literal_eval(assignments["asset_hashes"])
    source = BytesIO()
    with ZipFile(BytesIO(archive)) as original, ZipFile(source, "w", compression=ZIP_DEFLATED) as bundle:
        for name in original.namelist():
            code = (ROOT / name).read_bytes() if name in CHANGED else original.read(name)
            bundle.writestr(name, code)
    cell["source"] = notebook_cell(owner, source.getvalue(), asset_hashes, promote_direct_matches=True)
    compile(cell["source"], NOTEBOOK, "exec")
    cell["outputs"] = []
    cell["execution_count"] = None
    notebook["metadata"].pop("papermill", None)
    metadata.update(
        id=f"{owner}/{NOTEBOOK}", title="CASMI26 EXP020 Direct Library", code_file=f"{NOTEBOOK}.ipynb",
        dataset_sources=[f"{owner}/{DATASET}/2"], docker_image_pinning_type="original",
    )
    metadata.pop("id_no", None)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / metadata["code_file"], notebook)
    write_json(output / "kernel-metadata.json", metadata)
    receipt = {
        "id": metadata["id"], "control_source_sha256": CONTROL_SHA,
        "source_sha256": sha256(source.getvalue()).hexdigest(), "changed_modules": sorted(CHANGED),
        "asset_hashes": asset_hashes, "cpu_image": metadata["docker_image"],
    }
    write_json(output.parent / "package-receipt.json", receipt)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origin", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(package(args.origin, args.output), indent=2))
