"""Run the CPU retrieval baseline with two invented spectra and a temporary library."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.metrics import mrr_at_25
from src.predict_retrieval import predict


def main() -> None:
    query_a = {
        "adduct": "[M+H]+",
        "precursor_mz": 47.0491,
        "ms2_mzs": [18.0, 31.0],
        "ms2_normalized_intensities": [0.2, 1.0],
    }
    query_b = {
        **query_a,
        "ms2_mzs": [15.0, 45.0],
        "ms2_normalized_intensities": [1.0, 0.3],
    }
    examples = [("synthetic-a", "CCO", query_a), ("synthetic-b", "COC", query_b)]
    with TemporaryDirectory(prefix="casmi-synthetic-") as temp:
        directory = Path(temp)
        references = [
            {**spectrum, "ingest_lib": "invented", "normalized_smiles": smiles}
            for _, smiles, spectrum in examples
        ]
        queries = [
            {**spectrum, "molecule_id": molecule_id}
            for molecule_id, _, spectrum in examples
        ]
        pq.write_table(pa.Table.from_pylist(references), directory / "train.parquet")
        pq.write_table(pa.Table.from_pylist(queries), directory / "test.parquet")
        ranked = predict(directory, method="rrf")
    truth = pd.DataFrame(
        [(molecule_id, smiles) for molecule_id, smiles, _ in examples],
        columns=["molecule_id", "smiles"],
    )
    print(ranked.to_csv(index=False), end="")
    print(f"Synthetic MRR@25 = {mrr_at_25(truth, ranked):.3f}")


if __name__ == "__main__":
    main()
