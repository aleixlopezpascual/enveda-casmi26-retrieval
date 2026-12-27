"""Build the private EXP-007 Kaggle input dataset and CPU notebook locally."""

import argparse
import json
import shutil
from base64 import b64encode
from hashlib import file_digest, sha256
from io import BytesIO
from pathlib import Path
from textwrap import dedent
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
DATASET = "casmi26-exp007-offline-inputs"
NOTEBOOK = "casmi26-exp007-offline-cpu"
CPU_IMAGE = "gcr.io/kaggle-images/python@sha256:7de5e1496c568335455c8bb1f86f5c36f0591e87e92e9aa9f0eefcd07f227c66"
PYTHON_VERSION = (3, 13)
CATALOGS = {
    "coconut.blob": (
        ROOT / "data/raw/coconut/compound-discoverer-2024.zip",
        "225586eb2bf7460d9c8d3bad24c89faa13a038c49e6f18005d03d1f1c39d1fb8",
    ),
    "chebi.blob": (
        ROOT / "data/raw/chebi/rel253-chebi_3_stars.sdf.gz",
        "1260ca46d8f6193ce9abde0709b90debacb46957428efa59025ccc6f79c11182",
    ),
}
MODULES = (
    "__init__", "analog", "data", "metrics", "models", "predict_analogs", "utils", "validate_catalog", "validate_retrieval",
)
REQUIREMENTS = {
    "numpy": "2.5.1", "pandas": "3.0.5", "pillow": "12.3.0", "pyarrow": "26.0.1",
    "python_dateutil": "2.9.0.post0", "rdkit": "2026.3.3", "scipy": "1.18.0", "six": "1.17.0", "tzdata": "2026.3",
}
ATTRIBUTION = """# CASMI26 EXP-007 offline inputs

- `coconut.blob` is the original COCONUT 2024 Compound Discoverer archive, distributed under CC0 1.0.
  Source and citation: https://coconut.naturalproducts.net/download
- `chebi.blob` is EMBL-EBI ChEBI release 253, `chebi_3_stars.sdf.gz`, July 7, 2026, under CC BY 4.0.
  Source: https://ftp.ebi.ac.uk/pub/databases/chebi/archive/rel253/SDF/
  License: https://creativecommons.org/licenses/by/4.0/
- `wheelhouse.blob` contains the original PyPI wheels for Linux x86-64 and Python 3.13. Each wheel retains its license files.
  Versions and SHA-256 hashes are in `requirements.lock` inside the archive.

The catalog bytes are preserved under mount-safe filenames. Kaggle supplies the competition Parquet separately.
"""


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def bundle_wheels(directory: Path, output: Path) -> None:
    requirements = []
    with ZipFile(output, "w") as bundle:
        for name, version in REQUIREMENTS.items():
            matches = sorted(directory.glob(f"{name}-{version}-*.whl"))
            if len(matches) != 1:
                raise ValueError(f"Expected exactly one wheel for {name}=={version} in {directory}")
            wheel = matches[0]
            python_tag, abi, platform = wheel.stem.rsplit("-", 3)[-3:]
            if platform != "any" and (python_tag, abi) != ("cp313", "cp313"):
                raise ValueError(f"Expected CPython 3.13 for {name}: {wheel.name}")
            if platform != "any" and ("manylinux" not in platform or "x86_64" not in platform):
                raise ValueError(f"Expected an x86-64 Linux wheel for {name}: {wheel.name}")
            requirements.append(f"{name}=={version} --hash=sha256:{digest(wheel)}")
            with wheel.open("rb") as source, bundle.open(ZipInfo(wheel.name), "w") as target:
                shutil.copyfileobj(source, target)
        bundle.writestr(ZipInfo("requirements.lock"), "\n".join(requirements) + "\n")


def notebook_cell(
    owner: str, source_bytes: bytes, pins: dict[str, str], *, promote_direct_matches: bool = False,
) -> str:
    direct_args = ["--promote-direct-matches"] if promote_direct_matches else []
    return dedent(f"""\
        import hashlib
        import json
        import os
        import platform
        import subprocess
        import sys
        import tempfile
        from base64 import b64decode
        from pathlib import Path
        from zipfile import ZipFile

        if sys.platform != "linux" or sys.version_info[:2] != {PYTHON_VERSION!r} or platform.machine() != "x86_64":
            raise RuntimeError(f"Expected Linux x86-64 with Python 3.13, got {{platform.platform()}} / {{sys.version}}")

        def find_mount(roots, names):
            for root in roots:
                if all((root / name).is_file() for name in names):
                    return root
            raise FileNotFoundError(f"Expected {{names}} in one of {{roots}}")

        input_root = Path("/kaggle/input")
        working = Path("/kaggle/working")
        asset_hashes = {pins!r}
        assets = find_mount([
            input_root / "datasets" / {owner!r} / {DATASET!r}, input_root / {DATASET!r},
        ], asset_hashes)
        competition_folders = [{COMPETITION!r}, {COMPETITION.lower()!r}]
        data = find_mount(
            [parent / slug for parent in [input_root / "competitions", input_root] for slug in competition_folders],
            ["train.parquet", "test.parquet"],
        )

        for name, expected in asset_hashes.items():
            with (assets / name).open("rb") as handle:
                actual = hashlib.file_digest(handle, "sha256").hexdigest()
            if actual != expected:
                raise ValueError(f"Unexpected SHA-256 for {{name}}: {{actual}}")

        source = b64decode({b64encode(source_bytes).decode('ascii')!r})
        print(json.dumps({{"python": sys.version, "platform": platform.platform(),
                          "source_sha256": hashlib.sha256(source).hexdigest(), "asset_hashes": asset_hashes}}), flush=True)
        working.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="casmi26-exp007-") as directory:
            temp = Path(directory)
            archive = temp / "source.zip"
            archive.write_bytes(source)
            with ZipFile(archive) as bundle:
                bundle.extractall(temp)
            wheels = temp / "wheels"
            with ZipFile(assets / "wheelhouse.blob") as bundle:
                bundle.extractall(wheels)
            target = temp / "dependencies"
            subprocess.run([
                sys.executable, "-m", "pip", "--isolated", "install", "--no-index", "--ignore-installed",
                "--require-hashes", "--find-links", str(wheels), "--target", str(target),
                "-r", str(wheels / "requirements.lock"),
            ], check=True)
            environment = {{**os.environ, "PYTHONPATH": str(target), "OPENBLAS_NUM_THREADS": "1",
                            "MKL_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}}
            subprocess.run([
                sys.executable, "-m", "src.predict_analogs", "--data-dir", str(data),
                "--archive", str(assets / "coconut.blob"), "--chebi", str(assets / "chebi.blob"),
                "--catalog-workers", "4", "--output", str(working / "submission.csv"), *{direct_args!r},
            ], env=environment, cwd=temp, check=True)
        """)


def package(owner: str, wheelhouse: Path, output: Path, *, dataset_version: int) -> None:
    for path, expected in CATALOGS.values():
        if digest(path) != expected:
            raise ValueError(f"Unexpected SHA-256 for {path}")
    output.mkdir(parents=True, exist_ok=False)
    dataset = output / "dataset"
    dataset.mkdir()
    for name, (path, _) in CATALOGS.items():
        shutil.copyfile(path, dataset / name)
    bundle_wheels(wheelhouse, dataset / "wheelhouse.blob")
    (dataset / "README.md").write_text(ATTRIBUTION, encoding="utf-8")
    write_json(dataset / "dataset-metadata.json", {
        "id": f"{owner}/{DATASET}", "title": "CASMI26 EXP007 Offline Inputs",
        "description": ATTRIBUTION, "licenses": [{"name": "CC-BY-4.0"}],
    })
    pins = {name: digest(dataset / name) for name in (*CATALOGS, "wheelhouse.blob")}
    code = BytesIO()
    with ZipFile(code, "w", compression=ZIP_DEFLATED) as archive:
        for module in MODULES:
            name = f"src/{module}.py"
            archive.writestr(ZipInfo(name), (ROOT / name).read_bytes(), compress_type=ZIP_DEFLATED)
    source = code.getvalue()
    notebook = output / "notebook"
    notebook.mkdir()
    filename = f"{NOTEBOOK}.ipynb"
    cell = notebook_cell(owner, source, pins)
    compile(cell, filename, "exec")
    write_json(notebook / filename, {
        "cells": [{"id": "exp007-cpu", "cell_type": "code", "execution_count": None,
                   "metadata": {}, "outputs": [], "source": cell.splitlines(keepends=True)}],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "nbformat": 4, "nbformat_minor": 5,
    })
    dataset_ref = f"{owner}/{DATASET}/{dataset_version}"
    write_json(notebook / "kernel-metadata.json", {
        "id": f"{owner}/{NOTEBOOK}", "title": "CASMI26 EXP007 Offline CPU", "code_file": filename,
        "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": False,
        "enable_tpu": False, "enable_internet": False, "dataset_sources": [dataset_ref],
        "competition_sources": [COMPETITION], "kernel_sources": [], "model_sources": [],
        "docker_image": CPU_IMAGE, "docker_image_pinning_type": "original",
    })
    write_json(output / "package.json", {
        "assets_sha256": pins, "source_sha256": sha256(source).hexdigest(),
        "notebook_sha256": digest(notebook / filename), "cpu_image": CPU_IMAGE, "dataset": dataset_ref,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--wheelhouse", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset-version", type=int, required=True)
    args = parser.parse_args()
    if args.dataset_version < 1:
        parser.error("--dataset-version must be positive")
    package(args.owner, args.wheelhouse, args.output, dataset_version=args.dataset_version)


if __name__ == "__main__":
    main()
