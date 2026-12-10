"""Retrieve training-library analogs and score fixed structure candidates."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from scipy.sparse import csr_matrix

from .data import open_spectra
from .metrics import canonicalize_smiles
from .models import SPECTRUM_COLUMNS, QuerySpectrum, Spectrum

MAX_PRECURSOR_GAP = 50.0
MIN_SHARED_PEAKS = 3
MIN_COSINE = 0.50
N_ANALOGS = 8
BATCH_SIZE = 4096


@dataclass(frozen=True)
class Analog:
    similarity: float
    smiles: str


@dataclass(frozen=True)
class QueryIndex:
    molecule_ids: tuple[str, ...]
    precursors: NDArray[np.float64]
    fragments: csr_matrix
    losses: csr_matrix


def _sparse_spectra(spectra: list[Spectrum], columns: int) -> csr_matrix:
    bins = np.concatenate([spectrum[0] for spectrum in spectra])
    values = np.concatenate([spectrum[1] for spectrum in spectra])
    rows = np.repeat(np.arange(len(spectra)), [len(spectrum[0]) for spectrum in spectra])
    valid = (bins >= 0) & (bins < columns)
    return csr_matrix(
        (values[valid], (rows[valid], bins[valid])), shape=(len(spectra), columns), dtype=np.float32,
    )


def _query_index(rows: list[tuple[str, QuerySpectrum]]) -> QueryIndex:
    ids, spectra = zip(*rows)
    fragments = [spectrum.fragments for spectrum in spectra]
    losses = [spectrum.neutral_losses for spectrum in spectra]
    columns = 1 + max((bins[-1] for bins, _ in fragments + losses if len(bins)), default=0)
    return QueryIndex(
        ids, np.array([s.precursor for s in spectra]),
        _sparse_spectra(fragments, columns), _sparse_spectra(losses, columns),
    )


def _matched_cosine(references: csr_matrix, queries: csr_matrix) -> csr_matrix:
    reference_presence, query_presence = references.copy(), queries.copy()
    reference_presence.data.fill(1)
    query_presence.data.fill(1)
    counts = reference_presence @ query_presence.T
    counts.data[:] = counts.data >= MIN_SHARED_PEAKS
    counts.eliminate_zeros()
    return (references @ queries.T).multiply(counts).tocsr()


def _batch_hits(
    refs: list[QuerySpectrum], queries: QueryIndex,
) -> tuple[NDArray[np.integer], NDArray[np.integer], NDArray[np.float32]]:
    direct = _matched_cosine(
        _sparse_spectra([s.fragments for s in refs], queries.fragments.shape[1]), queries.fragments,
    )
    shifted = _matched_cosine(
        _sparse_spectra([s.neutral_losses for s in refs], queries.losses.shape[1]), queries.losses,
    )
    matches = direct.maximum(shifted).tocoo()
    ref_mz = np.array([s.precursor for s in refs])
    gap = np.abs(ref_mz[matches.row] - queries.precursors[matches.col])
    eligible = (matches.data >= MIN_COSINE) & (gap <= MAX_PRECURSOR_GAP)
    ref_ids, query_ids, scores = matches.row[eligible], matches.col[eligible], matches.data[eligible]
    order = np.argsort(-scores, kind="stable")
    return ref_ids[order], query_ids[order], scores[order]


def retrieve_analogs(
    queries: dict[str, list[QuerySpectrum]], directory: Path, *,
    excluded_keys: frozenset[str], excluded_library: str | None,
) -> tuple[dict[str, dict[str, Analog]], Counter[str]]:
    """Retain at most eight non-held-out reference identities for each molecule."""
    by_adduct: dict[str, list[tuple[str, QuerySpectrum]]] = defaultdict(list)
    exact_queries = set()
    for key, spectra in queries.items():
        for spectrum in spectra:
            exact_queries.add(spectrum.fingerprint)
            if np.isfinite(spectrum.precursor) and spectrum.precursor > 0:
                by_adduct[spectrum.adduct].append((key, spectrum))
    indices = {adduct: _query_index(rows) for adduct, rows in by_adduct.items()}
    neighbors: dict[str, dict[str, Analog]] = {key: {} for key in queries}
    floors = dict.fromkeys(queries, 0.0)
    structure_key = lru_cache(maxsize=65_536)(canonicalize_smiles)
    counts: Counter[str] = Counter()
    with open_spectra("train", directory) as spectra:
        for batch in spectra.iter_batches(
            batch_size=BATCH_SIZE, columns=["ingest_lib", "normalized_smiles", *SPECTRUM_COLUMNS],
        ):
            counts["reference_rows_scanned"] += batch.num_rows
            libraries = np.asarray(batch.column("ingest_lib"))
            adducts = np.asarray(batch.column("adduct"))
            mz = np.asarray(batch.column("precursor_mz"))
            for adduct, index in indices.items():
                lower = index.precursors.min() - MAX_PRECURSOR_GAP
                upper = index.precursors.max() + MAX_PRECURSOR_GAP
                selected = np.flatnonzero(
                    (libraries != excluded_library) & (adducts == adduct) & (mz >= lower) & (mz <= upper),
                )
                refs = []
                smiles = []
                for row in batch.take(selected).to_pylist():
                    if not row["normalized_smiles"] or not row["precursor_mz"] > 0:
                        counts["invalid_reference_rows"] += 1
                        continue
                    try:
                        spectrum = QuerySpectrum.from_row(*(row[col] for col in SPECTRUM_COLUMNS))
                    except (TypeError, ValueError):
                        counts["invalid_reference_rows"] += 1
                        continue
                    if spectrum.fingerprint in exact_queries:
                        counts["exact_copy_rows_excluded"] += 1
                        continue
                    refs.append(spectrum)
                    smiles.append(row["normalized_smiles"])
                if not refs:
                    continue
                counts["reference_rows_compared"] += len(refs)
                for ref_row, query_row, value in zip(*_batch_hits(refs, index)):
                    query = index.molecule_ids[query_row]
                    score = float(value)
                    if score < floors[query]:
                        continue
                    candidate = smiles[ref_row]
                    key = structure_key(candidate)
                    if key is None:
                        counts["invalid_reference_key_hits"] += 1
                        continue
                    if key in excluded_keys:
                        counts["held_out_identity_hits_excluded"] += 1
                        continue
                    entries = neighbors[query]
                    previous = entries.get(key)
                    if previous and (-previous.similarity, previous.smiles) <= (-score, candidate):
                        continue
                    entries[key] = Analog(score, candidate)
                    if len(entries) > N_ANALOGS:
                        worst = max(entries, key=lambda item: (-entries[item].similarity, item))
                        del entries[worst]
                    if len(entries) == N_ANALOGS:
                        floors[query] = min(analog.similarity for analog in entries.values())
    return neighbors, counts


_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def analog_scores(
    candidates: list[str], analogs: list[Analog],
) -> list[float]:
    """Weight Morgan Tanimoto by squared spectral similarity across analogs."""
    if not analogs:
        return [0.0] * len(candidates)
    references = [_MORGAN.GetFingerprint(Chem.MolFromSmiles(a.smiles)) for a in analogs]
    weights = np.square([analog.similarity for analog in analogs])
    weights /= weights.sum()
    output = []
    for smiles in candidates:
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            raise ValueError(f"Catalog candidate SMILES failed to parse: {smiles!r}")
        fingerprint = _MORGAN.GetFingerprint(molecule)
        output.append(float(weights @ DataStructs.BulkTanimotoSimilarity(fingerprint, references)))
    return output


def ranked_analog_scores(candidates: list[str], analogs: list[Analog]) -> list[tuple[int, float]]:
    """Return candidate indices and scores, preserving mass order in ties."""
    return sorted(enumerate(analog_scores(candidates, analogs)), key=lambda result: (-result[1], result[0]))
