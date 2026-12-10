import csv
import io
from pathlib import Path
from zipfile import ZipFile

import pytest
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcExactMolWt

from src.metrics import canonicalize_smiles
from src.models import QuerySpectrum
from src.validate_catalog import PROTON, catalog_candidates, neutral_mass


def test_adduct_consensus_uses_each_supported_adduct_once() -> None:
    spectra = [QuerySpectrum.from_row("[M+H]+", 100 + PROTON, [], [])] * 3
    spectra.append(QuerySpectrum.from_row("[M-H]-", 102 - PROTON, [], []))
    spectra.append(QuerySpectrum.from_row("unknown", 900, [], []))

    assert neutral_mass(spectra) == pytest.approx(101)


def test_catalog_deduplicates_and_checks_the_actual_mass(tmp_path: Path) -> None:
    molecule = Chem.MolFromSmiles("CCO")
    exact = CalcExactMolWt(molecule)
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["ExactMolecularWeight", "MolBlock"])
    for candidate in ("CCO", "OCC", "C"):
        writer.writerow([f"{exact:.5f}", Chem.MolToMolBlock(Chem.MolFromSmiles(candidate))])
    archive = tmp_path / "catalog.zip"
    with ZipFile(archive, "w") as bundle:
        bundle.writestr("export.csv", buffer.getvalue())

    matches, counts = catalog_candidates(archive, {"query": exact, "unknown": float("nan")})

    assert matches == {"query": [(canonicalize_smiles("CCO"), "CCO")], "unknown": []}
    assert counts["listed_mass_window_rows"] == 3


def test_catalog_applies_each_mass_tolerance_after_shared_search(tmp_path: Path) -> None:
    molecule = Chem.MolFromSmiles("CCO")
    exact = CalcExactMolWt(molecule)
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["ExactMolecularWeight", "MolBlock"])
    writer.writerow([f"{exact:.5f}", Chem.MolToMolBlock(molecule)])
    archive = tmp_path / "catalog.zip"
    with ZipFile(archive, "w") as bundle:
        bundle.writestr("export.csv", buffer.getvalue())
    shifted = exact * (1 + 15e-6)

    found, _ = catalog_candidates(
        archive, {"tight": shifted, "wide": shifted, "unshifted": exact}, ppm_overrides={"wide": 20},
    )

    assert found["tight"] == []
    assert found["wide"] == found["unshifted"] == [(canonicalize_smiles("CCO"), "CCO")]
