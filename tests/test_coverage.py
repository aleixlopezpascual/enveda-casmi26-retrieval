import gzip
from pathlib import Path

from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcExactMolWt

from src.metrics import canonicalize_smiles
from src.validate_catalog import chebi_candidates, union_shortlists


def test_chebi_structure_filter_and_union_preserve_the_baseline(tmp_path: Path) -> None:
    archive = tmp_path / "chebi.sdf.gz"
    with gzip.open(archive, "wt") as stream:
        for smiles in ("CCO", "OCC", "CCN", "[Na+].[Cl-]"):
            stream.write(Chem.MolToMolBlock(Chem.MolFromSmiles(smiles)) + "$$$$\n")
    mass = CalcExactMolWt(Chem.MolFromSmiles("CCO"))
    key = canonicalize_smiles("CCO")

    candidates, counts = chebi_candidates(archive, {"known": mass, "outside": mass + 20})

    assert counts["rows"] == 4
    assert candidates == {"known": [(key, "CCO")], "outside": []}
    assert union_shortlists([(key, "OCC")], candidates["known"], [("other", "CCN")]) == [
        (key, "OCC"), ("other", "CCN"),
    ]
