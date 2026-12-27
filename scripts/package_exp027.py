"""Apply a within-formula rank vote only to candidates without training spectra."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.package_exp012 import ROOT, digest, replace_once, wrap
from scripts.package_exp022 import load, save
from scripts.package_exp023 import package as package_base
from scripts.package_exp025 import OVERLAY

LIBRARY = """
        formula, canonical = _c2_chem()
        path = ROOT / "submission.csv"
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        formulas = {formula(s) for raw in df.smiles for s in raw.split(";")}
        formulas.discard(None)
        train = pd.read_parquet(COMP / "train.parquet",
                                columns=["molecular_formula", "normalized_smiles"])
        pool = train.loc[train.molecular_formula.isin(formulas), "normalized_smiles"]
        structures = pool.dropna().unique()
        del pool, train
        known = {canonical(s) for s in structures}
        known.discard(None)
        record.update(formulas=len(formulas), structures=len(structures), keys=len(known))
        fields = []
"""
GUARD = """
            if voted != order:
                voted = ns["restore_library"](order, voted, formula, canonical, known)
            assert voted[0] == order[0] and sorted(voted) == sorted(order)
"""


def overlay() -> str:
    source = replace_once(
        OVERLAY,
        """        formula, _ = _c2_chem()
        path = ROOT / "submission.csv"
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        fields = []
""",
        LIBRARY,
    )
    source = replace_once(
        source,
        "            assert voted[0] == order[0] and sorted(voted) == sorted(order)\n",
        GUARD,
    )
    source = source.replace("exp025", "exp027").replace("EXP025", "EXP027")
    runtime = (ROOT / "src/tail_vote.py").read_text()
    return wrap(source.replace("__VOTE__", repr(runtime)))


def package(output: Path) -> dict:
    with TemporaryDirectory() as temp:
        folder = Path(temp) / "ready"
        parent = package_base(folder)
        meta, notebook = load(folder)
    if (
        parent["code_sha256"]
        != "a0401be5f291746b6f937d095f8ca02365f0875f45d6d1afc5713aadf78be49e"
    ):
        raise ValueError("Unexpected reduced parent")
    notebook["cells"].insert(
        -1,
        {"cell_type": "code", "id": "exp027-vote", "metadata": {}, "source": overlay()},
    )
    receipt = save(meta, notebook, output, "CASMI26 EXP027 Protected Vote")
    receipt.update(
        parent_code=parent["code_sha256"],
        vote_sha=digest((ROOT / "src/tail_vote.py").read_bytes()),
        **{k: parent[k] for k in ("policy", "frozen_sha", "original", "metrics_sha")},
    )
    (output.parent / "package-receipt.json").write_text(
        json.dumps(receipt, indent=2) + "\n"
    )
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(package(args.output)["code_sha256"])
