"""Prepare a private diagnostic copy of pinned EXP-003 for the CASMI 2022 replay."""

import argparse
import ast
import base64
import hashlib
import json
import lzma
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL_CODE_SHA = "d81a9526d28e584f819f902ef9cd1571a2c962db66eef089baad6bd8414216c8"
FROZEN_SHA = "d1e757c2b71b46e6e8a5777f14302a4737d0fdbcd56d8365093c039b93c5fd88"
REPLAY_SHA = "417122875f39ae4bc5341c1c474374a5008492ee1aee023301d75f17c8796ab3"
DATASET = "aleixlopez/casmi26-exp012-replay-spectra"
NOTEBOOK = "aleixlopez/casmi26-exp012-leader-gate-replay"
FILES = ("__init__.py", "data.py", "metrics.py", "utils.py", "models.py", "leader_protection.py")


@dataclass(frozen=True)
class ReplayInput:
    notebook: str
    dataset: str
    title: str
    spectra_sha256: str
    molecules: int
    spectra: int


NOVEL = ReplayInput(NOTEBOOK, DATASET, "CASMI26 EXP012 Leader Gate Replay", REPLAY_SHA, 204, 204)
COVERED = ReplayInput(
    "aleixlopez/casmi26-exp012-library-covered-replay",
    "aleixlopez/casmi26-exp012-covered-spectra",
    "CASMI26 EXP012 Library Covered Replay",
    "d9c167d9d23845f080cfefd2f26de4eadd02ce46fd2e048835a77482b4b1e18b",
    64,
    65,
)

SETUP = '''
# EXP-012 deliberately tests external panel spectra in an ordinary private run.
if os.environ.get("KAGGLE_IS_COMPETITION_RERUN", "").lower() not in {"", "0", "false"}:
    raise RuntimeError("EXP-012 is a replay notebook and cannot be scored by Kaggle")
if COMP is None:
    raise FileNotFoundError("Attach the competition training data")
_replay_hits = list(INPUT.rglob("casmi22_replay.parquet"))
if len(_replay_hits) != 1:
    raise ValueError("Expected exactly one EXP-012 spectra asset")
_replay_bytes = _replay_hits[0].read_bytes()
assert hashlib.sha256(_replay_bytes).hexdigest() == __REPLAY_SHA__, "Unexpected replay spectra"
_exp012_dir = ROOT / "exp012-input"
_exp012_dir.mkdir()
(_exp012_dir / "test.parquet").write_bytes(_replay_bytes)
(_exp012_dir / "train.parquet").symlink_to((COMP / "train.parquet").resolve(strict=True))
_exp012_ids = pd.read_parquet(_exp012_dir / "test.parquet", columns=["molecule_id", "spectrum_id"])
assert len(_exp012_ids) == __N_SPECTRA__ and _exp012_ids.molecule_id.nunique() == __N_MOLECULES__
assert _exp012_ids.spectrum_id.is_unique
pd.DataFrame({"molecule_id": sorted(_exp012_ids.molecule_id.unique()), "smiles": ";".join(["CCO"] * 25)}).to_csv(
    _exp012_dir / "sample_submission.csv", index=False
)
os.environ["CASMI_REPLAY_DIR"] = str(_exp012_dir)
COMP = _exp012_dir
'''

POSTFLIGHT = '''
# Compare the paired arms after the stock notebook completes all ranking stages.
_replay_execution = json.loads((ROOT / "execution_receipt.json").read_text())
assert _replay_execution["mode"] == "casmi22_replay"
assert _replay_execution["is_full_run"] and _replay_execution["processed_molecules"] == __N_MOLECULES__
_replay_fold_proof = json.loads((ROOT / "v43_execution_receipt.json").read_text())
assert _replay_fold_proof["placeholder_rows"] == 0
assert set(_replay_fold_proof["processed_ids"]) == set(SAMPLE_IDS)
_replay_parts = ROOT / "exp012-python" / "src"
_replay_parts.mkdir(parents=True)
for _name, _payload in __REPLAY_CODE__.items():
    (_replay_parts / _name).write_bytes(lzma.decompress(base64.b85decode(_payload)))
sys.path.insert(0, str(_replay_parts.parent))
from src.leader_protection import write_shadow_replay as _write_shadow_replay
_exp012_report = _write_shadow_replay(COMP, EXP012_OUTPUT / "pre-e180x.csv",
                                     ROOT / "submission.csv", EXP012_OUTPUT)
shutil.move(ROOT / "submission.csv", EXP012_OUTPUT / "stock.csv")
_exp012_report.update(source_sha256=FROZEN_SHA256, elapsed_seconds=round(time.time() - NB_T0, 2),
                      e180x=json.loads((ROOT / "e180x_audit.json").read_text()).get("status"))
(EXP012_OUTPUT / "run-receipt.json").write_text(json.dumps(_exp012_report, indent=2) + "\\n")
print("EXP012_REPLAY_COMPLETE", json.dumps(_exp012_report), flush=True)
'''


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def cell_text(cell: dict) -> str:
    return "".join(cell["source"])


def load_notebook(directory: Path) -> tuple[dict, dict]:
    metadata = json.loads((directory / "kernel-metadata.json").read_text())
    filename = metadata["code_file"]
    if (
        not isinstance(filename, str)
        or Path(filename).name != filename
        or Path(filename).suffix != ".ipynb"
    ):
        raise ValueError(f"Expected an .ipynb filename in {directory / 'kernel-metadata.json'}")
    notebook = directory / filename
    if notebook.is_symlink():
        raise ValueError(f"Expected a notebook file, found a symlink at {notebook}")
    return metadata, json.loads(notebook.read_text())


def replace_once(source: str, before: str, after: str) -> str:
    if source.count(before) != 1:
        raise ValueError(f"Expected one anchored occurrence of {before!r}")
    return source.replace(before, after, 1)


def compressed(text: str) -> str:
    return base64.b85encode(lzma.compress(text.encode(), preset=6)).decode()


def decode_wrapper(source: str) -> str:
    payloads = [node.value for node in ast.walk(ast.parse(source))
                if isinstance(node, ast.Constant) and isinstance(node.value, str) and len(node.value) > 100]
    if len(payloads) != 1 or ".b85decode(" not in source:
        raise ValueError("Unexpected structure of the pinned compressed cell")
    return lzma.decompress(base64.b85decode(payloads[0])).decode()


def wrap(source: str) -> str:
    return ("import base64 as _exp_b64, lzma as _exp_lz\n"
            f"exec(compile(_exp_lz.decompress(_exp_b64.b85decode({compressed(source)!r})), "
            "'exp012_adapted_cell', 'exec'))\n")


def patch_cell(cells: list[dict], index: int, before: str, after: str, *, encoded: bool = False) -> None:
    source = cell_text(cells[index])
    shifted = replace_once(decode_wrapper(source) if encoded else source, before, after)
    compile(shifted, f"exp012_cell_{index}", "exec")
    cells[index]["source"] = wrap(shifted) if encoded else shifted


def adapt_frozen(
    source: str, *, full_example: bool = False, without_engine2: bool = False,
    submission: bool = False,
) -> tuple[str, str]:
    if submission and (full_example or not without_engine2):
        raise ValueError("Only the reduced full inference path supports submission")
    if full_example and without_engine2:
        raise ValueError("The Engine 2 ablation uses the labeled replay panel")
    assignment = next(node for node in ast.parse(source).body
                      if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "FROZEN_B64")
    old_code = ast.literal_eval(assignment.value)
    data = base64.b64decode(old_code, validate=True)
    if digest(data) != FROZEN_SHA:
        raise ValueError("The embedded EXP-003 baseline differs from its pin")
    frozen = json.loads(data)
    cells = frozen["cells"]
    if submission:
        switch = "IS_RERUN = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or _sig != '654e030e4173780e945252b4a5adf70b'"
        patch_cell(cells, 30, switch, "IS_RERUN = True")
    elif full_example:
        old = "IS_RERUN = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or _sig != '654e030e4173780e945252b4a5adf70b'"
        patch_cell(cells, 30, old, old + ' or os.environ.get("CASMI_FULL_EXAMPLE_DIAGNOSTIC") == "1"')
        mode = "mode='full_example_timing',source_adaptations=[30]"
    else:
        patch_cell(cells, 4, "DATA = locate_data_dir()",
                   'DATA = Path(os.environ["CASMI_REPLAY_DIR"])')
        patch_cell(cells, 26, "COMP = os.path.dirname(find('test.parquet'))",
                   'COMP = os.environ["CASMI_REPLAY_DIR"]')
        patch_cell(cells, 28, """assert comp in {f'/kaggle/input/{slug}', f'/kaggle/input/competitions/{slug}'}""",
                   'assert comp == os.path.realpath(os.environ["CASMI_REPLAY_DIR"])')
        mode = "mode='casmi22_replay',source_adaptations=[4,26,28]"
    if without_engine2:
        engine_cell = "ENG = {}\nprint('EXP-014: Engine 2 subprocess disabled', flush=True)\n"
        cells[32]["source"] = engine_cell
        patch_cell(cells, 48, "assert _active <= set(map(str, ENG)), 'Engine 2 did not cover all active molecules'",
                   "assert not ENG, 'The Engine 2 ablation requires an empty candidate map'")
        postflight = cell_text(cells[50])
        postflight = replace_once(postflight, "assert processed <= set(map(str, eng))", "assert not eng")
        postflight = replace_once(postflight, "eng[mid]['smiles'] and pc.get(mid, {}).get('pc')",
                                  "pc.get(mid, {}).get('pc')")
        postflight = replace_once(postflight, "'engine2': {mid: eng[mid] for mid in sorted(processed)}", "'engine2': {}")
        postflight = replace_once(postflight, "engine2_nonempty=sum(bool(eng[mid]['smiles']) for mid in processed)",
                                  "engine2_nonempty=0")
        compile(postflight, "without_engine2_postflight", "exec")
        cells[50]["source"] = postflight
        mode = ("mode='submission',source_adaptations=[30,32,48,50]" if submission else
                "mode='casmi22_replay',source_adaptations=[4,26,28,32,48,50]")
    adapted = json.dumps(frozen, ensure_ascii=False, separators=(",", ":")).encode()
    new_sha = digest(adapted)
    source = replace_once(source, old_code, base64.b64encode(adapted).decode())
    source = replace_once(source, FROZEN_SHA, new_sha)
    runner_node = next(node for node in ast.parse(source).body
                       if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "MODULES['runner.py']")
    runner = ast.literal_eval(runner_node.value)
    new_runner = replace_once(runner, "mode='submission',source_adaptations=[]", mode)
    source = replace_once(source, ast.get_source_segment(source, runner_node.value), repr(new_runner))
    source = replace_once(source, digest(runner.encode()), digest(new_runner.encode()))
    return source, new_sha


def write_package(origin: Path, output: Path, dataset_version_id: int | None, replay: ReplayInput) -> dict:
    metadata, notebook = load_notebook(origin)
    cells = notebook["cells"]
    original_text = [cell_text(cell) for cell in cells if cell["cell_type"] == "code"]
    code_hashes = {digest(separator.join(original_text).encode()) for separator in ("", "\n", "\n\n")}
    if ORIGINAL_CODE_SHA not in code_hashes:
        raise ValueError("The EXP-003 source cells differ from the pinned receipt")
    setup = (SETUP.replace("__REPLAY_SHA__", repr(replay.spectra_sha256))
             .replace("__N_SPECTRA__", str(replay.spectra)).replace("__N_MOLECULES__", str(replay.molecules)))
    patch_cell(cells, 3, "if (COMP / 'test.parquet').is_file():",
               setup + "\nif (COMP / 'test.parquet').is_file():", encoded=True)
    patched, frozen_hash = adapt_frozen(decode_wrapper(cell_text(cells[7])))
    cells[7]["source"] = wrap(patched)
    patch_cell(cells, 15, "te = pd.read_parquet(tp[0])", "te = pd.read_parquet(COMP / 'test.parquet')", encoded=True)
    patch_cell(cells, 16, "test_df = pd.read_parquet(test_files[0])",
               "test_df = pd.read_parquet(COMP / 'test.parquet')", encoded=True)
    patch_cell(cells, 17, "pd.read_parquet(tp[0], columns=", "pd.read_parquet(COMP / 'test.parquet', columns=")
    patch_cell(cells, 18, "te = pd.read_parquet(test_paths[0])",
               "te = pd.read_parquet(COMP / 'test.parquet')", encoded=True)
    patch_cell(cells, 40, "_test_df = pd.read_parquet(_test_hits[0])",
               "_test_df = pd.read_parquet(COMP / 'test.parquet')")
    patch_cell(cells, 25, "_EX_ON =",
               "EXP012_OUTPUT = ROOT / 'exp012'\nEXP012_OUTPUT.mkdir()\n"
               "shutil.copyfile(ROOT / 'submission.csv', EXP012_OUTPUT / 'pre-e180x.csv')\n"
               "_EX_ON =", encoded=True)
    payloads = {name: compressed((ROOT / "src" / name).read_text()) for name in FILES}
    postflight = "import lzma\n" + (POSTFLIGHT.replace("__REPLAY_CODE__", repr(payloads))
                                   .replace("__N_MOLECULES__", str(replay.molecules)))
    compile(postflight, "exp012_postflight", "exec")
    cells.append({"cell_type": "code", "id": "exp012-postflight", "metadata": {},
                  "source": postflight, "outputs": [], "execution_count": None})
    for cell in cells:
        if cell["cell_type"] == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
    if dataset_version_id is not None:
        notebook["metadata"]["kaggle"]["dataSources"].append(
            {"sourceType": "datasetVersion", "sourceId": dataset_version_id}
        )
    metadata.update(id=replay.notebook, title=replay.title,
                    code_file=replay.notebook.split("/")[1] + ".ipynb", is_private=True, enable_internet=False)
    metadata["dataset_sources"].append(replay.dataset)

    output.mkdir(parents=True, exist_ok=False)
    content = json.dumps(notebook, ensure_ascii=False, separators=(",", ":")).encode()
    (output / metadata["code_file"]).write_bytes(content)
    (output / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    receipt = {
        "competition": metadata["competition_sources"][0], "notebook": replay.notebook, "notebook_sha256": digest(content),
        "original_exp003_code_sha256": ORIGINAL_CODE_SHA, "original_frozen_sha256": FROZEN_SHA,
        "diagnostic_frozen_sha256": frozen_hash, "replay_spectra_sha256": replay.spectra_sha256,
        "replay_molecules": replay.molecules, "replay_spectra": replay.spectra,
        "replay_dataset_version_id": dataset_version_id, "altered_cells": [3, 7, 15, 16, 17, 18, 25, 40],
        "adapted_inner_cells": [4, 26, 28], "diagnostic_only": True,
    }
    (output.parent / f"{output.name}-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origin", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset-version-id", type=int)
    parser.add_argument("--library-covered", action="store_true")
    args = parser.parse_args()
    replay = COVERED if args.library_covered else NOVEL
    print(json.dumps(write_package(args.origin, args.output, args.dataset_version_id, replay), indent=2))


if __name__ == "__main__":
    main()
