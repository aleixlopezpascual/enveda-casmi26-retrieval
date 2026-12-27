"""Port the replayed W3 rule to the verified EXP-029 inference pipeline."""

import argparse
import inspect
import json
from pathlib import Path

from scripts.compare_c2_policies import CHANNELS, SANPIER_SHA
from scripts.package_exp012 import cell_text, digest, replace_once
from scripts.package_exp022 import HERE, code_hash, load, save
from scripts.validate_exp031 import WEIGHTS, w3_winner

PARENT = "52dc1b8ffb28c0fceebde60a072554bf6fa24b10f71cb7ecb8558df07b5ddd1a"
STAGE = """
# W3 method by Khang Truong, public recipe by Cosmorin.
# https://www.kaggle.com/code/cosmorin/how-to-reach-0-535-in-casmi26-w3-rule-full-code
def _exp032_apply():
    report = {"changed": 0, "protected": 0, "reason": None}
    scores = globals().get("_C2_E160_STATE", {})
    if time.time() - NB_T0 >= 7.5 * 3600:
        report["reason"] = "time"
    elif (scores.get("_audit") or {}).get("status") != "applied":
        report["reason"] = "scorers unavailable"
    else:
        path = ROOT / "submission.csv"
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        frozen = pd.read_parquet(ROOT / "frozen_candidate_evidence.parquet",
                                 columns=["molecule_id", "library_max"])
        library = frozen.groupby("molecule_id").library_max.max().to_dict()
        blocked = set(_weak_group(str(ROOT)))
        formula, key = _c2_chem()
        maps = {name: scores.get(channel) or {} for channel, name in
                {**CHANNELS, "_ice_out": "ice", "_gl_out": "gl"}.items()}
        report["channels"] = {k: len(v) for k,v in maps.items()}
        for i, (mid, field) in enumerate(frame.itertuples(index=False, name=None)):
            if mid in blocked or library.get(mid, 0.0) >= 0.825:
                report["protected"] += 1
                continue
            order = field.split(";")
            if len(order) < 2 or len(set(order)) != len(order) or report["changed"] >= 400:
                continue
            values = {k: v.get(mid) or {} for k,v in maps.items()}
            physics = [k for k in ("ice", "gl") if any(x is not None for x in values[k].values())]
            rows = pd.DataFrame({name: [v.get(s) for s in order] for name,v in values.items()})
            rows["rank"] = range(1,len(order)+1)
            rows["formula"] = [formula(s) for s in order]
            rows["scorer_key"] = [key(s) for s in order]
            winner = w3_winner(rows, physics)
            if winner > 1 and key(order[0]):
                order.insert(0,order.pop(winner-1))
                assert formula(order[0]) == formula(order[1])
                frame.at[i,"smiles"] = ";".join(order)
                report["changed"] += 1
        temporary = ROOT / "exp032.tmp"
        frame.to_csv(temporary,index=False)
        assert pd.read_csv(temporary,dtype=str,keep_default_na=False).equals(frame)
        os.replace(temporary, path)
    (ROOT / "exp032-w3.json").write_text(json.dumps(report,indent=2))
    print("EXP032", report, flush=True)

_exp032_apply()
"""


def package(output: Path) -> dict:
    base = HERE / "EXP-029"
    meta, notebook = load(base / "ready")
    parent = json.loads((base / "package-receipt.json").read_text())
    sanpier = (HERE / "EXP-013/decoded-audit/outer_59.py").read_text()
    if code_hash(notebook) != PARENT or digest(sanpier.encode()) != SANPIER_SHA:
        raise ValueError("Unexpected W3 parent or Sanpier cell")
    sanpier = replace_once(
        sanpier,
        "k = Chem.MolToInchiKey(te.Canonicalize(m))[:14] if m is not None else None",
        "if m is not None:\n                    Chem.RemoveStereochemistry(m)\n"
        "                k = Chem.MolToInchiKey(te.Canonicalize(m))[:14] if m is not None else None",
    )
    chemistry = sanpier[sanpier.index("def _c2_chem") : sanpier.index("def _c2_z")]
    cells = notebook["cells"]
    cells[38]["source"] = (
        "import numpy as np\nimport pandas as pd\n"
        f"CHANNELS = {CHANNELS!r}\nWEIGHTS = {WEIGHTS!r}\n"
        + chemistry
        + inspect.getsource(w3_winner)
        + STAGE
    )
    cells[39]["source"] = (
        "if time.time() - NB_T0 < 7.5 * 3600:\n    exec(compile("
        + repr(sanpier)
        + ", 'sanpier', 'exec'), globals())\n"
    )
    cells[40]["source"] = replace_once(cell_text(cells[40]), "'banany'", "'w3-sanpier'")
    receipt = save(meta, notebook, output, "CASMI26 EXP032 Rebuilt W3")
    receipt.update(
        parent_code=PARENT,
        rebuilt=True,
        replay=False,
        policy="w3-sanpier",
        **{k: parent[k] for k in ("trainer", "metrics_sha", "frozen_sha")},
    )
    (output.parent / "package-receipt.json").write_text(json.dumps(receipt, indent=2))
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(package(parser.parse_args().folder)["code_sha256"])
