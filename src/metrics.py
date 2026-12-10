"""Molecule-level MRR@25 with Kaggle's CASMI structure matching."""

from collections import Counter
from functools import cache

import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem.MolStandardize import rdMolStandardize

MAX_RANK = 25
RDKIT_VERSION = "2026.03.3"
COLUMNS = ["molecule_id", "smiles"]


@cache
def _tautomer_enumerator() -> rdMolStandardize.TautomerEnumerator:
    if rdBase.rdkitVersion != RDKIT_VERSION:
        raise RuntimeError(
            f"CASMI scoring requires RDKit {RDKIT_VERSION}; "
            f"found {rdBase.rdkitVersion}"
        )
    return rdMolStandardize.TautomerEnumerator()


def canonicalize_smiles(smiles: str) -> str | None:
    """Return the tautomer-canonical InChIKey14 for a parseable SMILES."""
    enumerator = _tautomer_enumerator()
    try:
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            return None
        Chem.RemoveStereochemistry(molecule)
        canonical = enumerator.Canonicalize(molecule)
        return Chem.MolToInchiKey(canonical)[:14] or None
    except (ValueError, RuntimeError, TypeError):
        return None


def _heavy_atom_counts(smiles: str) -> tuple[tuple[str, int], ...] | None:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    counts = Counter(atom.GetSymbol() for atom in molecule.GetAtoms())
    counts.pop("H", None)
    return tuple(sorted(counts.items()))


def _parse_submission(
    submission: pd.DataFrame, *, allow_empty: bool = False
) -> dict[str, list[str]]:
    if not all(column in submission for column in COLUMNS):
        raise ValueError("Submission must include molecule_id and smiles")
    if submission.empty and not allow_empty:
        raise ValueError("Submission is empty")
    if submission[COLUMNS].isna().any().any():
        raise ValueError("Submission contains null molecule_id or smiles")
    if submission["molecule_id"].duplicated().any():
        raise ValueError("Submission contains duplicate molecule_id values")

    guesses_by_id = {}
    for molecule_id, field in submission[COLUMNS].itertuples(index=False, name=None):
        guesses = [guess for guess in map(str.strip, str(field).split(";")) if guess]
        if not 1 <= len(guesses) <= MAX_RANK:
            raise ValueError(f"{molecule_id!r} must have 1 to {MAX_RANK} guesses")
        guesses_by_id[molecule_id] = guesses
    return guesses_by_id


def mrr_at_25(solution: pd.DataFrame, submission: pd.DataFrame) -> float:
    """Score answer and prediction rows with molecule_id and smiles columns.

    Every solution molecule contributes to the mean. Missing predictions score
    zero and extra prediction IDs are unscored, as in Kaggle's metric notebook.
    """
    ranks = first_correct_ranks(solution, submission)
    return sum(1.0 / rank for rank in ranks.values() if rank) / len(ranks)


def first_correct_ranks(
    solution: pd.DataFrame, submission: pd.DataFrame, *, allow_empty: bool = False
) -> dict[str, int]:
    """Return the rank used by MRR@25 for every solution molecule, with zero for misses."""
    if solution.empty or not all(column in solution for column in COLUMNS):
        raise ValueError("Solution must have nonempty molecule_id and smiles columns")
    solution_ids = solution["molecule_id"]
    if solution_ids.isna().any() or solution_ids.duplicated().any():
        raise ValueError("Solution molecule_id values must be unique and non-null")

    guesses_by_id = _parse_submission(submission, allow_empty=allow_empty)
    canonicalize = cache(canonicalize_smiles)
    composition = cache(_heavy_atom_counts)
    ranks = {}

    for molecule_id, field in solution[COLUMNS].itertuples(index=False, name=None):
        answers = [answer for answer in field.split(",") if answer] if isinstance(field, str) else []
        answer_keys = {key for answer in answers if (key := canonicalize(answer))}
        answer_compositions = {key for answer in answers if (key := composition(answer))}
        if not answer_keys or not answer_compositions:
            raise ValueError(f"Solution has no parseable answer for {molecule_id!r}")

        ranks[molecule_id] = 0
        for rank, guess in enumerate(guesses_by_id.get(molecule_id, ()), start=1):
            if (
                composition(guess) in answer_compositions
                and canonicalize(guess) in answer_keys
            ):
                ranks[molecule_id] = rank
                break

    return ranks
