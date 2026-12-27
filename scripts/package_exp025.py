"""Add a rank-1-preserving within-formula vote to the reduced scoring path."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.package_exp012 import ROOT, digest, wrap
from scripts.package_exp022 import load, save
from scripts.package_exp023 import package as package_base

OVERLAY = """
def _exp025_vote():
    record = {"changed": 0, "reason": None}
    state = globals().get("_C2_E160_STATE", {})
    if time.time() - NB_T0 >= 7.5 * 3600:
        record["reason"] = "time"
    elif (state.get("_audit") or {}).get("status") != "applied":
        record["reason"] = "no member scores"
    else:
        ns = {}
        exec(compile(__VOTE__, "src/tail_vote.py", "exec"), ns)
        channels = [state.get(k) or {} for k in (*_C2_NEURAL, "_ice_out", "_gl_out")]
        library = _c2_libmax(str(ROOT), globals())
        formula, _ = _c2_chem()
        path = ROOT / "submission.csv"
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        fields = []
        for mid, raw in df.itertuples(index=False, name=None):
            order = raw.split(";")
            voted = ns["tail_vote"](order, formula, [ch.get(mid) or {} for ch in channels],
                                    library.get(mid, 0.0))
            assert voted[0] == order[0] and sorted(voted) == sorted(order)
            record["changed"] += int(voted != order)
            fields.append(";".join(voted))
        df["smiles"] = fields
        tmp = ROOT / "vote.tmp"
        df.to_csv(tmp, index=False)
        assert pd.read_csv(tmp, dtype=str, keep_default_na=False).equals(df)
        os.replace(tmp, path)
    (ROOT / "exp025-vote.json").write_text(json.dumps(record, indent=2))
    print("EXP025 rank vote", record, flush=True)

_exp025_vote()
"""


def package(output: Path) -> dict:
    with TemporaryDirectory() as temp:
        folder = Path(temp) / "ready"
        parent = package_base(folder)
        meta, notebook = load(folder)
    runtime = (ROOT / "src/tail_vote.py").read_text()
    cell = wrap(OVERLAY.replace("__VOTE__", repr(runtime)))
    notebook["cells"].insert(
        -1, {"cell_type": "code", "id": "exp025-vote", "metadata": {}, "source": cell}
    )
    receipt = save(meta, notebook, output, "CASMI26 EXP025 Tail Vote")
    receipt.update(
        parent_code=parent["code_sha256"],
        vote_sha=digest(runtime.encode()),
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
