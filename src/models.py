"""CPU spectral-library retrieval and molecule-level candidate ranking."""

from collections import defaultdict
from dataclasses import dataclass
from functools import cache
from hashlib import blake2b
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from .data import open_spectra
from .metrics import MAX_RANK, canonicalize_smiles

Spectrum = tuple[NDArray[np.int64], NDArray[np.float64]]
Evidence = dict[str, tuple[float, float, str]]
Ranking = Literal["max", "rrf", "dual_rrf"]
MATCH_PPM = 10.0
BIN_WIDTH = 0.02
PEAK_FLOOR = 0.01
MAX_PEAKS = 128
FUSION_OFFSET = 5
SPECTRUM_COLUMNS = [
    "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities",
]


def _encode(mz: NDArray, intensity: NDArray) -> Spectrum:
    bins = np.rint(mz / BIN_WIDTH).astype(np.int64)
    unique_bins, indices = np.unique(bins, return_inverse=True)
    weights = np.zeros(unique_bins.size)
    np.maximum.at(weights, indices, np.sqrt(intensity))
    norm = np.linalg.norm(weights)
    return unique_bins, weights / norm if norm else weights


@dataclass(frozen=True)
class QuerySpectrum:
    """A precursor and its prepared fragment and neutral-loss peaks."""

    adduct: str
    precursor: float
    fingerprint: bytes
    fragments: Spectrum
    neutral_losses: Spectrum

    @classmethod
    def from_row(
        cls, adduct: str, precursor: float, mzs: list[float], intensities: list[float]
    ) -> "QuerySpectrum":
        if precursor is None or not np.isfinite(precursor) or precursor <= 0:
            raise ValueError("Spectrum precursor m/z must be positive and finite")
        mz = np.asarray(mzs, dtype=np.float64)
        intensity = np.asarray(intensities, dtype=np.float64)
        if mz.ndim != 1 or intensity.ndim != 1 or mz.shape != intensity.shape:
            raise ValueError("Spectrum peak arrays must be one-dimensional and aligned")
        order = np.lexsort((intensity, mz))
        identity = blake2b(np.column_stack((mz, intensity))[order].tobytes(), digest_size=16)
        valid = np.isfinite(mz) & np.isfinite(intensity)
        valid &= (mz > 0) & (mz <= precursor + 2) & (intensity >= PEAK_FLOOR)
        mz, intensity = mz[valid], intensity[valid]
        if mz.size > MAX_PEAKS:
            top = np.argsort(-intensity, kind="stable")[:MAX_PEAKS]
            mz, intensity = mz[top], intensity[top]
        loss = precursor - mz
        return cls(
            adduct, precursor, identity.digest(), _encode(mz, intensity),
            _encode(loss[loss > 0], intensity[loss > 0]),
        )


def _cosine(left: Spectrum, right: Spectrum, minimum_matches: int = 0) -> float:
    _, left_index, right_index = np.intersect1d(
        left[0], right[0], assume_unique=True, return_indices=True
    )
    if left_index.size < minimum_matches:
        return 0.0
    return float(left[1][left_index] @ right[1][right_index])


def retrieve(
    queries: list[QuerySpectrum],
    directory: Path,
    *,
    excluded_library: str | tuple[str, ...] | None = None,
    drop_exact_query_spectra: bool = False,
    minimum_fragment_matches: int = 0,
) -> list[Evidence]:
    """Scan the library once and retain best similarities per query and canonical key."""
    if any(not np.isfinite(query.precursor) or query.precursor <= 0 for query in queries):
        raise ValueError("Query precursor m/z must be positive and finite")

    grouped_queries = defaultdict(list)
    for index, query in enumerate(queries):
        grouped_queries[query.adduct].append((query.precursor, index))

    windows = {}
    for adduct, group in grouped_queries.items():
        ordered = sorted(group)
        masses, indices = zip(*ordered)
        windows[adduct] = (np.asarray(masses), indices)

    excluded = {query.fingerprint for query in queries} if drop_exact_query_spectra else set()
    structure_key = cache(canonicalize_smiles)
    out: list[Evidence] = [{} for _ in queries]
    columns = ["ingest_lib", "normalized_smiles", *SPECTRUM_COLUMNS]
    tolerance = MATCH_PPM / 1_000_000
    excluded_libraries = (excluded_library,) if isinstance(excluded_library, str) else excluded_library

    with open_spectra("train", directory) as spectra:
        for batch in spectra.iter_batches(batch_size=16_384, columns=columns):
            precursor = np.asarray(batch.column("precursor_mz"))
            adducts = np.asarray(batch.column("adduct"))
            indices = np.arange(batch.num_rows)
            if excluded_libraries:
                indices = indices[~np.isin(np.asarray(batch.column("ingest_lib")), excluded_libraries)]
            for adduct, (query_mz, query_ids) in windows.items():
                rows = indices[adducts[indices] == adduct]
                masses = precursor[rows]
                lower = np.searchsorted(query_mz, masses / (1 + tolerance), side="left")
                upper = np.searchsorted(query_mz, masses / (1 - tolerance), side="right")
                matching = np.flatnonzero(upper > lower)
                if not matching.size:
                    continue

                records = batch.take(rows[matching]).to_pylist()
                for record, low, high in zip(records, lower[matching], upper[matching]):
                    smiles = record["normalized_smiles"]
                    key = structure_key(smiles)
                    if key is None:
                        continue
                    reference = QuerySpectrum.from_row(*(record[col] for col in SPECTRUM_COLUMNS))
                    if reference.fingerprint in excluded:
                        continue
                    for position in range(low, high):
                        query_index = query_ids[position]
                        query = queries[query_index]
                        fragment = _cosine(query.fragments, reference.fragments, minimum_fragment_matches)
                        loss = _cosine(query.neutral_losses, reference.neutral_losses)
                        previous_fragment, previous_loss, previous_smiles = out[query_index].get(
                            key, (0.0, 0.0, smiles)
                        )
                        out[query_index][key] = (
                            max(fragment, previous_fragment),
                            max(loss, previous_loss),
                            min(smiles, previous_smiles),
                        )
    return out


def rank_candidates(
    spectra: list[Evidence],
    method: Ranking,
    *,
    excluded_keys: frozenset[str] = frozenset(),
) -> list[tuple[str, str]]:
    """Rank canonical keys across spectra using max cosine or reciprocal-rank fusion."""
    if method not in ("max", "rrf", "dual_rrf"):
        raise ValueError(f"Unknown ranking method: {method!r}")

    scores: dict[str, float] = defaultdict(float)
    smiles = {}
    for evidence in spectra:
        eligible = {key: value for key, value in evidence.items() if key not in excluded_keys}
        for key, value in eligible.items():
            smiles[key] = min(smiles.get(key, value[2]), value[2])
        if method == "max":
            for key, (fragment, _, _) in eligible.items():
                scores[key] = max(scores[key], fragment)
            continue
        for channel in ((0, 1) if method == "dual_rrf" else (0,)):
            order = sorted(eligible, key=lambda key: (-eligible[key][channel], key))
            for rank, key in enumerate(order[:MAX_RANK], start=1):
                if eligible[key][channel] > 0:
                    scores[key] += 1 / (FUSION_OFFSET + rank)

    order = sorted(smiles, key=lambda key: (-scores.get(key, 0.0), key))
    return [(key, smiles[key]) for key in order[:MAX_RANK]]
