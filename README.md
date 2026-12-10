# Enveda CASMI 2026 — Molecule ID From Mass Spectra

Rank up to 25 candidate 2D structures for each molecule from its LC–MS/MS spectra. Kaggle scores one ranked list per molecule using MRR@25 and tautomer-canonical InChIKey14 matching. [Kaggle competition](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra)

## Competition reference

| File | Contents |
| --- | --- |
| [Overview](docs/OVERVIEW.md) | Task, MS/MS background, deadlines, prizes, and notebook requirements |
| [Evaluation](docs/EVALUATION.md) | Exact score, structure matching, submission CSV, and local scoring |
| [Rules](docs/RULES.md) | Entry, team and submission limits, licensing, external data, and prize obligations |
| [Data](docs/DATA.md) | File inventory, train/test schema, source libraries, and data handling |
| [Public benchmark](docs/PUBLIC_BENCHMARK.md) | Source review, local comparisons, and baseline roadmap |
| [December 10 baseline review](docs/PUBLIC_BASELINE_REVIEW.md) | Comparison of seven public notebooks, the pinned development baseline, and next experiments |
| [Discussion research](docs/DISCUSSION_RESEARCH.md) | Forum evidence, failed experiments, validation priorities, and asset provenance |
| [Scored asset audit](docs/ASSET_AUDIT.md) | Shared dependencies, resolved provenance, and requirements for a labeled replay |
| [Agent guidelines](AGENTS.md) | Cross-validation, scoring, and experiment conventions |
| [Experiments](EXPERIMENTS.md) | Results and reproducibility log |
| [Competition backlog](BACKLOG.md) | Prioritized next runs, validation checks, and submission deadlines |

## Local setup

Use Python 3.12 and run the following from the repository root.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest
```

The Kaggle CLI requires authentication and competition entry to download files. A fresh clone can recreate the ignored directories and fetch the files individually.

```sh
mkdir -p data/raw data/processed
slug=enveda-casmi26-molecule-id-mass-spectra
kaggle competitions download "$slug" -f sample_submission.csv -p data/raw
kaggle competitions download "$slug" -f test.parquet -p data/raw
kaggle competitions download "$slug" -f train.parquet -p data/raw
```

Open [01_eda.ipynb](notebooks/01_eda.ipynb) with `jupyter notebook`. It inspects Parquet metadata and bounded spectrum batches. The local example test file can verify input and output contracts. Build validation folds from training data.

## Kaggle submissions

Run the final notebook with internet access disabled and all required inputs attached. It must finish within nine hours on CPU or GPU and produce `/kaggle/working/submission.csv`. Read the IDs from the test file mounted at runtime and aggregate all spectra for each molecule into its ranked list. [Code requirements](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/overview/code-requirements)

Run the local retrieval comparison and an example-file submission smoke test from the repository root.

```sh
python -m src.validate_retrieval
python -m src.predict_retrieval --method rrf --output data/processed/EXP-001/example_submission_rrf.csv
```

The example CSV checks runtime IDs and formatting. For the independent fallback, use `src.predict_analogs` with the pinned COCONUT and ChEBI inputs. See the [held-out MassBank comparison and offline command](EXPERIMENTS.md#exp-007).
