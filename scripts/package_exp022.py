"""Prepare the joint CASMI 2022 replay from the private EXP-014 ablation."""

import argparse
import json
from pathlib import Path

from scripts.package_exp012 import (
    COVERED,
    NOVEL,
    ROOT,
    cell_text,
    decode_wrapper,
    digest,
    load_notebook,
    replace_once,
    wrap,
)
from scripts.package_exp017 import C2_EVIDENCE

PARENT_SHA = "800811843f79346539f59b093efc37a91aed91a79541cdf7199ed812cbf3fe09"
HERE = ROOT / "data/processed"
SPECTRA = {NOVEL.spectra_sha256: NOVEL.spectra, COVERED.spectra_sha256: COVERED.spectra}
JOIN = """
_exp022_inputs = {}
for _hit in INPUT.rglob("casmi22_replay.parquet"):
    _hash = hashlib.sha256(_hit.read_bytes()).hexdigest()
    if _hash in _exp022_pins:
        _exp022_inputs[_hash] = _hit
assert set(_exp022_inputs) == set(_exp022_pins), "Missing private spectra"
_exp022_tables = [pd.read_parquet(_exp022_inputs[_pin]) for _pin in _exp022_pins]
assert [len(_t) for _t in _exp022_tables] == list(_exp022_pins.values())
assert _exp022_tables[0].columns.equals(_exp022_tables[1].columns)
_exp022_queries = pd.concat(_exp022_tables, ignore_index=True)
assert not {"smiles", "normalized_smiles", "scorer_key", "inchikey14"} & set(_exp022_queries)
assert _exp022_queries.spectrum_id.is_unique and _exp022_queries.molecule_id.nunique() == 268
_replay_bytes = _exp022_queries.to_parquet(index=False)
"""

CHECKS = """
assert not (ROOT / "analog_cands.json").exists()
assert not (ROOT / "analog_src").exists()
assert not (ROOT / "eng_lists.json").exists()
assert C2_ARM == "a" and C2_LIB_GUARD == 0.825 and C2_CAP == 15
assert len(VT_CFG["NEURAL"]) == 2
assert (ROOT / "vt_lists.json").is_file()
assert "casmi26-scorer-train-v80" in str(_seed_folders()[0])
print("EXP022 reduced pipeline, no separate analog ranker or Engine 2", flush=True)
"""


def code_hash(notebook: dict) -> str:
    code = (cell_text(c) for c in notebook["cells"] if c["cell_type"] == "code")
    return digest("\n".join(code).encode())


load = load_notebook


def reduce_stack(cells: list[dict]) -> None:
    """Remove the embedded analog model, dependent overlays and separate v2 model."""
    for index, anchor in (
        (45, "analog_ranker3.txt"),
        (46, "ANALOG_MODEL"),
        (50, "AGREE_ON"),
    ):
        if anchor not in cell_text(cells[index]):
            raise ValueError(f"Unexpected cell {index}")
        cells[index]["source"] = (
            "# Disabled standalone analog ranker and its consumers.\n"
        )
    vt = decode_wrapper(cell_text(cells[48]))
    vt = replace_once(vt, "['casmi26-scorer-v2-model/**/final_model.pt', 0.125], ", "")
    vt = replace_once(vt, "'final_model.pt'), 0.15]", "'final_model.pt'), 0.275]")
    cells[48]["source"] = wrap(vt)
    dual = decode_wrapper(cell_text(cells[15]))
    dual = replace_once(
        dual,
        "_src = _folders[0]",
        "_src = _folders[0]\n    assert 'casmi26-scorer-train-v80' in str(_src)",
    )
    cells[15]["source"] = wrap(dual)


def save(meta: dict, notebook: dict, output: Path, title: str) -> dict:
    slug = title.lower().replace(" ", "-")
    meta.pop("id_no", None)
    meta.update(
        id=f"aleixlopez/{slug}",
        title=title,
        code_file=f"{slug}.ipynb",
        is_private=True,
        enable_gpu=True,
        enable_internet=False,
        machine_shape="NvidiaTeslaT4",
    )
    settings = notebook["metadata"]["kaggle"]
    settings.update(
        isGpuEnabled=True, accelerator="nvidiaTeslaT4", isInternetEnabled=False
    )
    notebook["cells"] = [
        cell for cell in notebook["cells"] if cell["cell_type"] == "code"
    ]
    for index, cell in enumerate(notebook["cells"]):
        cell.update(outputs=[], execution_count=None)
        code = cell_text(cell)
        compile(code, f"cell-{index}", "exec")
        if "_exp_b64.b85decode(" in code:
            compile(decode_wrapper(code), f"embedded-{index}", "exec")
    output.mkdir(parents=True, exist_ok=False)
    content = json.dumps(notebook, ensure_ascii=False, separators=(",", ":")).encode()
    (output / meta["code_file"]).write_bytes(content)
    (output / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return {
        "notebook": meta["id"],
        "notebook_sha256": digest(content),
        "code_sha256": code_hash(notebook),
        "code_cells": len(notebook["cells"]),
        "pins": settings["dataSources"],
    }


def package(output: Path) -> dict:
    meta, notebook = load(HERE / "EXP-014/kaggle-readback")
    if (
        code_hash(notebook) != PARENT_SHA
        or NOVEL.dataset not in meta["dataset_sources"]
    ):
        raise ValueError("Expected the EXP-014 version 2 replay")
    cells = notebook["cells"]
    setup = decode_wrapper(cell_text(cells[5]))
    start, end = setup.index("_replay_hits ="), setup.index("_exp012_dir =")
    setup = setup[:start] + f"_exp022_pins = {SPECTRA!r}\n" + JOIN + setup[end:]
    setup = replace_once(
        setup,
        "== 204 and _exp012_ids.molecule_id.nunique() == 204",
        "== 269 and _exp012_ids.molecule_id.nunique() == 268",
    )
    cells[5]["source"] = wrap(setup)
    meta["dataset_sources"].append(COVERED.dataset)
    reduce_stack(cells)
    cells[62]["source"] = CHECKS
    metrics = (ROOT / "src/metrics.py").read_text()
    evidence = replace_once(C2_EVIDENCE, "__METRIC_SOURCE__", repr(metrics))
    cells.append(
        {
            "cell_type": "code",
            "id": "exp022-export",
            "metadata": {},
            "source": wrap(evidence),
        }
    )
    receipt = save(meta, notebook, output, "CASMI26 EXP022 Joint Replay")
    receipt.update(parent_sha256=PARENT_SHA, spectra=SPECTRA, diagnostic_only=True)
    (output.parent / "package-receipt.json").write_text(
        json.dumps(receipt, indent=2) + "\n"
    )
    return receipt


def verify(local: Path, remote: Path) -> None:
    expected, original = load(local)
    actual, saved = load(remote)
    for field in (
        "id",
        "is_private",
        "enable_internet",
        "enable_gpu",
        "docker_image",
        "machine_shape",
        "dataset_sources",
        "kernel_sources",
        "competition_sources",
    ):
        a, b = expected[field], actual[field]
        if (sorted(a) != sorted(b)) if isinstance(a, list) else (a != b):
            raise ValueError(f"Readback mismatch for {field}")
    if code_hash(original) != code_hash(saved):
        raise ValueError("Code changed in readback")
    for field in ("accelerator", "dockerImageVersionId", "dataSources"):
        # The CPU image is pinned by the matching metadata digest above.
        if (
            field == "dockerImageVersionId"
            and not expected["enable_gpu"]
            and all(field not in nb["metadata"]["kaggle"] for nb in (original, saved))
        ):
            continue
        if original["metadata"]["kaggle"][field] != saved["metadata"]["kaggle"][field]:
            raise ValueError(f"Readback changed {field}")
    print("Readback verified", actual["id"], code_hash(saved))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--readback", type=Path)
    args = parser.parse_args()
    if args.readback:
        verify(args.output, args.readback)
    else:
        print(package(args.output))
