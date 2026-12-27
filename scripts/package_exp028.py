"""Use the paired ranker rebuild with the protected vote, for replay or scoring."""

import argparse
import ast
import base64
import json
from pathlib import Path

from scripts.package_exp012 import cell_text, decode_wrapper, digest, replace_once, wrap
from scripts.package_exp022 import HERE, code_hash, load, save
from scripts.package_exp026 import DECODED, NEW_ENERGY, OLD_ENERGY, OUT, PIN
from scripts.validate_exp026 import validate

REPLAY = "6af65a1cba8dbcd57812bfaab30f7078c6e93b61d32f295c903f9ffc3ba05632"
SCORING = "eae5ddd5846e983354295299dabb34182ec9dce6af60e4c7c5d60ae92cee8f4b"

VERIFIED = """
    import hashlib
    from pathlib import Path
    def checked(name, expected):
        value = Path(E.find(name))
        assert hashlib.sha256(value.read_bytes()).hexdigest() == expected
        return value
    def rows(name, expected):
        value = checked(name, expected)
        with np.load(value, allow_pickle=False) as f:
            use = ~np.isin(f['group'], exclude)
            assert use.any()
            target = Path(here) / name
            np.savez(target, **{k: (f[k] if k == 'blocks' else f[k][use]) for k in f.files})
            print("EXP026", name, int(use.sum()), 'rows', expected, flush=True)
            return str(target)
    pins = __PINS__
    exclude = __EXCLUDE__
    assert len(fp_models) == len(pins['models'])
    for f in fp_models:
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest() == pins['models'][Path(f).name]
    a = rows('exp026-a.npz', pins['sha_a'])
    b = rows('exp026-b.npz', pins['sha_b'])
    T0 = time.time()
"""

REPLAY_END = """
assert SAMPLE_IDS and len(SAMPLE_IDS) == 268
assert not (ROOT / "analog_cands.json").exists()
meta = json.loads((ROOT / "execution_receipt.json").read_text())
assert meta["mode"] == "casmi22_replay" and meta["is_full_run"]
assert meta["source_adaptations"] == [4,26,28,32]
e2 = json.loads((ROOT / "v43_execution_receipt.json").read_text())
assert e2["engine2_lists"] == 268 and e2["engine2_nonempty"] > 0
assert not e2["placeholder_rows"] and not e2["main_errors"]
assert set(e2["processed_ids"]) == set(SAMPLE_IDS)
assert json.loads((ROOT / "exp027-vote.json").read_text())["reason"] is None
assert json.loads((ROOT / "c2a_real_audit.json").read_text())["e160"]["status"] == "applied"
assert _exp_rdkit.rdkitVersion == "2026.03.3"
result = {"seconds": time.time() - NB_T0, "molecules": len(SAMPLE_IDS),
          "rss_kib": _exp_resource.getrusage(_exp_resource.RUSAGE_SELF).ru_maxrss,
          "child_rss_kib": _exp_resource.getrusage(_exp_resource.RUSAGE_CHILDREN).ru_maxrss}
(ROOT / "exp028-proof.json").write_text(json.dumps(result))
print("EXP028 replay complete", result)
"""


def runner(verified: dict) -> str:
    frozen = (DECODED / "frozen_32.py").read_text()
    if digest(frozen.encode()) != PIN:
        raise ValueError("Unexpected Engine 2 source")
    script = (DECODED / "e2-original-eng_runner.py").read_text()
    pins = {k: verified["receipt"][k] for k in ("models", "sha_a", "sha_b")}
    preamble = VERIFIED.replace("__PINS__", repr(pins)).replace(
        "__EXCLUDE__", repr(verified["excluded"])
    )
    patched = replace_once(script, "    T0 = time.time()\n", preamble)
    patched = replace_once(
        patched, "E.find('sim_rank_rows_nofp.npz'), E.find('rank_train.npz')", "b, a"
    )
    compile(patched, "eng_runner.py", "exec")
    source = replace_once(frozen, repr(script), repr(patched))
    source = replace_once(source, OLD_ENERGY, NEW_ENERGY)
    source = replace_once(
        source,
        "        m = Chem.MolFromSmiles(smi)\\n        return Chem.MolToInchiKey",
        "        m = Chem.MolFromSmiles(smi)\\n        if m is not None: Chem.RemoveStereochemistry(m)\\n        return Chem.MolToInchiKey",
    )
    if "rank_train.npz')" in source or "sim_rank_rows_nofp.npz')" in source:
        raise ValueError("Unexpected historical ranker input")
    source = replace_once(
        source,
        "    print('ENGINE FAILED -> v4g lists kept:', repr(e))",
        "    raise RuntimeError('Rebuilt ranker failure') from e",
    )
    source += "\nassert rr.returncode == 0 and ENG, rr.stderr[-1500:]\n"
    source += "for _mid in _te.molecule_id.astype(str).unique(): ENG.setdefault(_mid, dict(smiles=[], keys=[]))\n"
    compile(source, "patched32", "exec")
    return source


def rebuild(source: str, verified: dict, replay: bool) -> tuple[str, str]:
    nodes = [x for x in ast.parse(source).body if isinstance(x, ast.Assign)]
    values = {ast.unparse(n.targets[0]): n.value for n in nodes}
    old = ast.literal_eval(values["FROZEN_B64"])
    binary = base64.b64decode(old, validate=True)
    data = json.loads(binary)
    cells = data["cells"]
    cells[32]["source"] = runner(verified)
    for idx in (48, 50):
        text = (DECODED / f"frozen_{idx}.py").read_text()
        compile(text, f"original{idx}", "exec")
        cells[idx]["source"] = text
    binary2 = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()
    node = values["MODULES['runner.py']"]
    original = ast.literal_eval(node)
    changes = "[4,26,28,32" if replay else "[30,32"
    updated = replace_once(original, changes + ",48,50]", changes + "]")
    source = replace_once(source, ast.get_source_segment(source, node), repr(updated))
    source = replace_once(source, digest(original.encode()), digest(updated.encode()))
    source = replace_once(source, old, base64.b64encode(binary2).decode())
    source = replace_once(source, digest(binary), digest(binary2))
    return source, digest(binary2)


def package(
    folder: Path, verified: dict, *, replay: bool, version_id: int | None
) -> dict:
    control = HERE / "EXP-027"
    live, main = load(control / "ready")
    private, diagnostic = load(HERE / "EXP-022/ready")
    if code_hash(main) != SCORING or code_hash(diagnostic) != REPLAY:
        raise ValueError("Unexpected readback source")
    if replay:
        meta, nb = private, diagnostic
        nb["cells"] = nb["cells"][:38] + main["cells"][38:]
    else:
        meta, nb = live, main
    meta["kernel_sources"].append(verified["trainer"])
    if version_id is not None:
        nb["metadata"]["kaggle"]["dataSources"].append(
            {"sourceType": "kernelVersion", "sourceId": version_id}
        )
    cells = nb["cells"]
    frozen, sha = rebuild(decode_wrapper(cell_text(cells[5])), verified, replay)
    cells[5]["source"] = wrap(frozen)
    # The joint diagnostic uses its local spectrum mount and the same final
    # ordering as live scoring. Keep both sides of each intervention.
    if replay:
        for idx, stage in ((38, "pre"), (39, "post")):
            cells[idx]["source"] = (
                "import shutil\nshutil.copyfile(ROOT/'submission.csv', ROOT/'exp028-"
                + stage
                + ".csv')\n"
                + cell_text(cells[idx])
            )
        cells[40]["source"] = (
            "import resource as _exp_resource\nfrom rdkit import rdBase as _exp_rdkit\n"
            + REPLAY_END
        )
        title = "CASMI26 EXP028 Rebuilt Replay"
    else:
        post = cell_text(cells[40])
        post = replace_once(post, "[30, 32, 48, 50]", "[30, 32]")
        post = replace_once(
            post,
            'proof["engine2_lists"] == proof["engine2_nonempty"] == 0',
            'proof["engine2_lists"] == len(expected) and proof["engine2_nonempty"] > 0',
        )
        post = replace_once(
            post,
            'and not (ROOT / "eng_lists.json").exists()',
            'and (ROOT / "eng_lists.json").exists()',
        )
        cells[40]["source"] = post
        title = "CASMI26 EXP029 Rebuilt Vote"
    record = save(meta, nb, folder, title)
    record.update(
        frozen_sha=sha,
        rebuilt=True,
        policy="banany",
        replay=replay,
        trainer=verified,
        metrics_sha=json.loads((control / "package-receipt.json").read_text())[
            "metrics_sha"
        ],
    )
    (folder.parent / "package-receipt.json").write_text(
        json.dumps(record, indent=2) + "\n"
    )
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--version-id", type=int)
    args = parser.parse_args()
    proof = validate(OUT)
    print(
        package(args.folder, proof, replay=args.replay, version_id=args.version_id)[
            "code_sha256"
        ]
    )
