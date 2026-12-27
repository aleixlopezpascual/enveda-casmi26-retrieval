"""Package the pinned private EXP-015 replay with a pre-C2 score export."""

import argparse
import json
from pathlib import Path

from scripts.package_exp012 import (
    COVERED, NOVEL, ROOT, cell_text, digest, load_notebook, patch_cell, replace_once, wrap,
)

EXP015_CODE_SHA = "1e4e3d1d6676936d2ba78e15797bc7b34ede8e84bc0c21ee71bd0509e53db1b8"

C2_EVIDENCE = '''
def _exp017_export_c2_evidence(canonicalize):
    from functools import cache

    panel = _replay_prediction_rows(EXP013_OUTPUT / "stock.csv")
    state = globals()["_C2_E160_STATE"]
    library_max = _c2_libmax(str(ROOT), globals())
    formula, c2_key = _c2_chem()
    scorer_key = cache(canonicalize)
    channels = dict(zip(("v10", "v9", "crossphys", "v11"), _C2_NEURAL))
    rows = []
    for molecule_id, field in panel.items():
        scores = {name: (state.get(channel) or {}).get(molecule_id) or {} for name, channel in channels.items()}
        simulator_coverage = {
            name: any(score is not None for score in ((state.get(channel) or {}).get(molecule_id) or {}).values())
            for name, channel in (("iceberg_scored", "_ice_out"), ("glacier_scored", "_gl_out"))
        }
        for rank, smiles in enumerate(field.split(";"), 1):
            rows.append({
                "molecule_id": molecule_id,
                "rank": rank,
                "smiles": smiles,
                "formula": formula(smiles),
                "c2_key": c2_key(smiles),
                "scorer_key": scorer_key(smiles),
                "library_max": library_max.get(molecule_id, 0.0),
                "all_neural_maps_present": all(scores.values()),
                **simulator_coverage,
                **{name: _c2_f(values.get(smiles)) for name, values in scores.items()},
            })
    evidence = pd.DataFrame(rows)
    assert evidence.molecule_id.nunique() == len(SAMPLE_IDS)
    assert not evidence.duplicated(["molecule_id", "rank"]).any()
    assert evidence.scorer_key.notna().all(), "Missing scorer identity in pre-C2 lists"
    evidence_output = ROOT / "exp017"
    evidence_output.mkdir()
    evidence.to_parquet(evidence_output / "pre-c2-evidence.parquet", index=False)

_exp017_metrics = {}
exec(compile(__METRIC_SOURCE__, "src/metrics.py", "exec"), _exp017_metrics)
_exp017_export_c2_evidence(_exp017_metrics["canonicalize_smiles"])
'''


def package(origin: Path, output: Path, *, identity_audited: bool = False) -> dict:
    metadata, notebook = load_notebook(origin)
    cells = notebook["cells"]
    code = "\n".join(cell_text(cell) for cell in cells if cell["cell_type"] == "code")
    if digest(code.encode()) != EXP015_CODE_SHA:
        raise ValueError("The replay source differs from EXP-015 version 3")
    if metadata["id"] != "aleixlopez/casmi26-exp013-paired-replay":
        raise ValueError("Expected the private EXP-013 replay notebook")
    if not metadata["is_private"] or metadata["enable_internet"]:
        raise ValueError("Expected an offline, private replay configuration")

    cohort = NOVEL if identity_audited else COVERED
    dataset_sources = metadata["dataset_sources"]
    if dataset_sources.count(NOVEL.dataset) != 1 or COVERED.dataset in dataset_sources:
        raise ValueError("Expected the single EXP-015 replay mount")
    if not identity_audited:
        counts = f"len(_exp012_ids) == {NOVEL.spectra} and _exp012_ids.molecule_id.nunique() == {NOVEL.molecules}"
        covered_counts = f"len(_exp012_ids) == {COVERED.spectra} and _exp012_ids.molecule_id.nunique() == {COVERED.molecules}"
        patch_cell(cells, 5, NOVEL.spectra_sha256, COVERED.spectra_sha256, encoded=True)
        patch_cell(cells, 5, counts, covered_counts, encoded=True)
        dataset_sources[dataset_sources.index(NOVEL.dataset)] = cohort.dataset
    metrics_source = (ROOT / "src" / "metrics.py").read_text()
    evidence_cell = replace_once(C2_EVIDENCE, "__METRIC_SOURCE__", repr(metrics_source))
    compile(evidence_cell, "exp017_c2_evidence", "exec")
    # The pinned source is near Kaggle's notebook size limit. Keep its narrative in the archived parent.
    notebook["cells"] = [cell for cell in cells if cell["cell_type"] != "markdown"]
    notebook["cells"].append({"cell_type": "code", "id": "exp017-c2-evidence", "metadata": {},
                              "source": wrap(evidence_cell), "outputs": [], "execution_count": None})

    output.mkdir(parents=True, exist_ok=False)
    content = json.dumps(notebook, ensure_ascii=False, separators=(",", ":")).encode()
    (output / metadata["code_file"]).write_bytes(content)
    (output / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    receipt = {
        "notebook": metadata["id"], "parent_version": 3, "parent_code_sha256": EXP015_CODE_SHA,
        "notebook_sha256": digest(content), "scores_code_sha256": digest(metrics_source.encode()),
        "removed_markdown_cells": len(cells) + 1 - len(notebook["cells"]),
        "replay_dataset": cohort.dataset, "replay_spectra_sha256": cohort.spectra_sha256,
        "replay_molecules": cohort.molecules, "replay_spectra": cohort.spectra, "diagnostic_only": True,
    }
    (output.parent / "package-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origin", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--identity-audited", action="store_true", help="Reuse the 204-molecule cohort from EXP-015")
    arguments = parser.parse_args()
    print(json.dumps(package(arguments.origin, arguments.output, identity_audited=arguments.identity_audited), indent=2))
