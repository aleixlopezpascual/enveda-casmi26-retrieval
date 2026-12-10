"""Build private replay and timing diagnostics for the pinned 0.531 notebook."""

import argparse
import json
from pathlib import Path

from scripts.package_exp012 import (
    NOVEL,
    SETUP,
    adapt_frozen,
    cell_text,
    decode_wrapper,
    digest,
    patch_cell,
    wrap,
)

ORIGINAL = "d8bf2327e1f90c4e148ca6e8672d775a8373e5667c8ca6a3312dc506d5c214e8"
NOTEBOOK = "aleixlopez/casmi26-exp013-paired-replay"
TIMING_NOTEBOOK = "aleixlopez/casmi26-exp013-full-example-timing"
ENGINE2_ABLATION_NOTEBOOK = "aleixlopez/casmi26-exp014-without-engine2"

TIMING_SETUP = '''
if os.environ.get("KAGGLE_IS_COMPETITION_RERUN", "").lower() not in {"", "0", "false"}:
    raise RuntimeError("The full-example timing notebook cannot be scored by Kaggle")
assert TEST_SIGNATURE == "654e030e4173780e945252b4a5adf70b", "Expected the official example input"
example = pd.read_parquet(COMP / "test.parquet", columns=["molecule_id", "spectrum_id"])
assert len(example) == 1213 and example.molecule_id.nunique() == 400 and example.spectrum_id.is_unique
os.environ["CASMI_FULL_EXAMPLE_DIAGNOSTIC"] = "1"
IS_RERUN = True
'''

SNAPSHOT = '''
EXP013_OUTPUT = ROOT / "exp013"
EXP013_OUTPUT.mkdir()
shutil.copyfile(ROOT / "submission.csv", EXP013_OUTPUT / "stock.csv")
'''

ENGINE2_ABLATION_AUDIT = '''
assert execution["source_adaptations"] == [4, 26, 28, 32, 48, 50]
assert frozen_proof["engine2_lists"] == frozen_proof["engine2_nonempty"] == 0
assert not (ROOT / "eng_lists.json").exists()
rank2 = json.loads((ROOT / "rank2_overlay.json").read_text())
assert rank2["status"] == "ok" and rank2["inserted"] == 0
evidence = pd.read_parquet(ROOT / "frozen_candidate_evidence.parquet", columns=["molecule_id", "engine2_rank"])
assert set(evidence.molecule_id) == set(SAMPLE_IDS) and evidence.engine2_rank.eq(0).all()
(EXP013_OUTPUT / "engine2-audit.json").write_text(json.dumps({
    "engine2_lists": frozen_proof["engine2_lists"],
    "engine2_rank2_insertions": rank2["inserted"],
    "candidate_rows_checked": len(evidence),
    "molecules_checked": int(evidence.molecule_id.nunique()),
}, indent=2) + "\\n")
'''

POSTFLIGHT = '''
from collections import Counter

def _replay_prediction_rows(path):
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert list(table.columns) == ["molecule_id", "smiles"]
    assert len(table) == len(SAMPLE_IDS) and table.molecule_id.is_unique
    assert set(table.molecule_id) == set(SAMPLE_IDS)
    return dict(table.itertuples(index=False, name=None))

execution = json.loads((ROOT / "execution_receipt.json").read_text())
frozen_proof = json.loads((ROOT / "v43_execution_receipt.json").read_text())
assert execution["mode"] == "casmi22_replay" and execution["is_full_run"]
assert execution["processed_molecules"] == len(SAMPLE_IDS)
assert set(frozen_proof["processed_ids"]) == set(SAMPLE_IDS) and frozen_proof["placeholder_rows"] == 0
assert IS_RERUN and C2_ARM == "a" and C2_CAP == 15 and C2_LIB_GUARD == 0.825
stock = _replay_prediction_rows(EXP013_OUTPUT / "stock.csv")
variant = _replay_prediction_rows(ROOT / "submission.csv")
changed = {mid for mid in stock if stock[mid] != variant[mid]}
for mid, field in stock.items():
    base = field.split(";")
    result = variant[mid].split(";")
    assert 1 <= len(base) <= 25 and all(base)
    assert Counter(base) == Counter(result)
    if mid in changed:
        assert result[0] in base[1:] and result[1:] == [value for value in base if value != result[0]]

c2_path = ROOT / "c2a_real_audit.json"
c2_audit = json.loads(c2_path.read_text()) if c2_path.is_file() else None
if c2_audit:
    assert c2_audit["rerun"] and c2_audit["written"] == len(changed)
    assert not changed or changed == {row["mid"] for row in c2_audit["fired"]}
    shutil.copyfile(c2_path, EXP013_OUTPUT / "c2-audit.json")
else:
    assert not changed

state = globals().get("_C2_E160_STATE") or {}
queries = pd.read_parquet(COMP / "test.parquet", columns=["molecule_id", "ionization_mode"])
modes = queries.groupby("molecule_id").ionization_mode.agg(
    lambda values: values.iloc[0] if values.nunique() == 1 else "mixed"
)
lib = _c2_libmax(str(ROOT), globals())
groups = []
for mid in stock:
    simulator = any(
        score is not None
        for name in ("_ice_out", "_gl_out")
        for score in ((state.get(name) or {}).get(mid) or {}).values()
    )
    library_max = lib.get(mid, 0.0)
    group = f"{modes[mid]}_simulator_covered" if simulator else f"{modes[mid]}_simulator_uncovered"
    groups.append((mid, group, simulator, library_max, mid in changed))
pd.DataFrame(groups, columns=["molecule_id", "group", "simulator_scored", "library_max", "changed"]).to_csv(
    EXP013_OUTPUT / "groups.csv", index=False
)
shutil.move(ROOT / "submission.csv", EXP013_OUTPUT / "swapped.csv")
receipt = {
    "molecules": len(stock), "swaps": len(changed), "c2_audit_available": c2_audit is not None,
    "c2_reason": c2_audit.get("reason") if c2_audit else "missing C2 audit",
    "c2_start_hours": c2_audit.get("session_h") if c2_audit else None, "spectra": len(queries),
    "c2_cap": C2_CAP, "c2_library_guard": C2_LIB_GUARD, "elapsed_seconds": round(time.time() - NB_T0, 2),
    "source_sha256": FROZEN_SHA256,
}
(EXP013_OUTPUT / "run-receipt.json").write_text(json.dumps(receipt, indent=2) + "\\n")
print("EXP013_REPLAY_COMPLETE", json.dumps(receipt), flush=True)
'''


def package(
    origin: Path, output: Path, *, full_example: bool = False, without_engine2: bool = False
) -> dict:
    meta = json.loads((origin / "kernel-metadata.json").read_text())
    source_path = origin / meta["code_file"]
    notebook = json.loads(source_path.read_text())
    cells = notebook["cells"]
    source_code = "\n".join(cell_text(c) for c in cells if c["cell_type"] == "code")
    if digest(source_code.encode()) != ORIGINAL:
        raise ValueError("The EXP-013 code differs from the pinned source")
    if full_example:
        setting = "IS_RERUN = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or TEST_SIGNATURE != '654e030e4173780e945252b4a5adf70b'"
        patch_cell(cells, 5, setting, TIMING_SETUP, encoded=True)
        postflight = POSTFLIGHT.replace("casmi22_replay", "full_example_timing")
        ref, title = TIMING_NOTEBOOK, "CASMI26 EXP013 Full Example Timing"
        altered = [5, 11]
    else:
        setup = (SETUP.replace("EXP-012", "EXP-013").replace("exp012-input", "exp013-input")
                 .replace("__REPLAY_SHA__", repr(NOVEL.spectra_sha256))
                 .replace("__N_SPECTRA__", str(NOVEL.spectra)).replace("__N_MOLECULES__", str(NOVEL.molecules)))
        patch_cell(cells, 5, "if (COMP / 'test.parquet').is_file():",
                   setup + "\nif (COMP / 'test.parquet').is_file():", encoded=True)
        patch_cell(cells, 23, "te = pd.read_parquet(tp[0])",
                   "te = pd.read_parquet(COMP / 'test.parquet')", encoded=True)
        patch_cell(cells, 24, "test_df = pd.read_parquet(test_files[0])",
                   "test_df = pd.read_parquet(COMP / 'test.parquet')", encoded=True)
        patch_cell(cells, 25, "pd.read_parquet(tp[0], columns=", "pd.read_parquet(COMP / 'test.parquet', columns=")
        patch_cell(cells, 27, "te = pd.read_parquet(test_paths[0])",
                   "te = pd.read_parquet(COMP / 'test.parquet')", encoded=True)
        postflight = POSTFLIGHT
        ref, title = NOTEBOOK, "CASMI26 EXP013 Paired Replay"
        altered = [5, 11, 23, 24, 25, 27]
        meta["dataset_sources"].append(NOVEL.dataset)
    if without_engine2:
        ref, title = ENGINE2_ABLATION_NOTEBOOK, "CASMI26 EXP014 Without Engine2"
        postflight = postflight.replace(
            "stock = _replay_prediction_rows", ENGINE2_ABLATION_AUDIT + "\nstock = _replay_prediction_rows", 1
        )
    frozen, frozen_sha = adapt_frozen(
        decode_wrapper(cell_text(cells[11])), full_example=full_example, without_engine2=without_engine2
    )
    cells[11]["source"] = wrap(frozen)
    for name, code in (("exp013-stock-snapshot", SNAPSHOT), ("exp013-paired-export", postflight)):
        compile(code, name, "exec")
        cell = {"cell_type": "code", "id": name, "metadata": {}, "source": code,
                "outputs": [], "execution_count": None}
        if name == "exp013-stock-snapshot":
            cells.insert(59, cell)
        else:
            cells.append(cell)
    for cell in cells:
        if cell["cell_type"] == "code":
            cell["outputs"] = []
            cell["execution_count"] = None

    meta.update(id=ref, title=title, code_file=ref.split("/")[1] + ".ipynb", is_private=True, enable_internet=False)
    output.mkdir(parents=True, exist_ok=False)
    content = json.dumps(notebook, ensure_ascii=False, separators=(",", ":")).encode()
    (output / meta["code_file"]).write_bytes(content)
    (output / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    receipt = {
        "notebook": ref, "notebook_sha256": digest(content),
        "original_code_sha256": ORIGINAL, "diagnostic_frozen_sha256": frozen_sha,
        "input": "official example" if full_example else "CASMI 2022",
        "altered_cells": altered, "diagnostic_only": True,
    }
    if not full_example:
        receipt.update(replay_spectra_sha256=NOVEL.spectra_sha256, replay_molecules=NOVEL.molecules)
    receipt_name = "timing-package-receipt.json" if full_example else "paired-package-receipt.json"
    if without_engine2:
        receipt.update(engine2_enabled=False, modified_engine_cells=[32, 48, 50])
        receipt_name = "engine2-ablation-package-receipt.json"
    (output.parent / receipt_name).write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origin", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--full-example", action="store_true")
    variant.add_argument("--without-engine2", action="store_true")
    args = parser.parse_args()
    print(json.dumps(package(args.origin, args.output, full_example=args.full_example,
                             without_engine2=args.without_engine2), indent=2))
