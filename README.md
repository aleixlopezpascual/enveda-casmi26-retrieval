# Enveda CASMI 2026 molecule identification

This project ranks up to 25 candidate 2D structures per molecule from its LC–MS/MS spectra. It includes CPU library and catalog retrieval, GPU replay and ranking experiments, and a local implementation of the competition's MRR@25 metric. [Kaggle competition](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra) · [Evaluation contract](docs/EVALUATION.md)

The independent CPU entry scored **0.227** on the private leaderboard. The final selected GPU pipeline scored **0.370**, and a separate GPU variant scored **0.377** after final selection closed. The GPU results used pretrained assets and configurations outside the CPU quickstart. [Top solutions and project results](docs/TOP_SOLUTIONS.md)

## Local setup

Use a current Python 3.12 patch release on macOS or Linux. Run these commands from the repository root. The demo creates two synthetic queries in a temporary directory and runs retrieval, molecule-level aggregation and scoring. It needs no Kaggle login, downloaded data, or GPU.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m examples.synthetic_demo
python -m pytest
```

Expected demo output includes `Synthetic MRR@25 = 1.000`. This is a pipeline check on invented spectra. See the [dependency and security notes](SECURITY.md) before installing or updating packages.

## Run on competition data

If you have authorized access, obtain the files directly from Kaggle with its CLI. Store credentials outside the checkout. The project scans training spectra in batches and groups candidates by molecule. [Data schema](docs/DATA.md) · [Competition rules](docs/RULES.md)

```sh
mkdir -p data/raw data/processed
slug=enveda-casmi26-molecule-id-mass-spectra
kaggle competitions download "$slug" -f sample_submission.csv -p data/raw
kaggle competitions download "$slug" -f test.parquet -p data/raw
kaggle competitions download "$slug" -f train.parquet -p data/raw
```

Inspect bounded Parquet samples with [the exploratory notebook](notebooks/01_eda.ipynb). Use the packaged example for input and output checks. The grouped benchmark builds folds from the training data.

```sh
python -m src.validate_retrieval --data-dir data/raw --output data/processed/library-benchmark
python -m src.predict_retrieval --data-dir data/raw --method rrf --output data/processed/example_submission.csv
```

Library-only inference requires reference coverage and raises an error if it leaves a molecule without candidates. The independent catalog fallback adds COCONUT and ChEBI candidates. Run `python -m src.predict_analogs --help` for its input and output options.

## Where to start in the code

| Entry point | Purpose |
| --- | --- |
| [src/models.py](src/models.py) | Sparse fragment matching, precursor filtering and molecule-level rank fusion |
| [src/analog.py](src/analog.py) | Spectral analog search and structure scoring |
| [src/metrics.py](src/metrics.py) | Scorer-compatible canonicalization and MRR@25 |
| [src/validate_retrieval.py](src/validate_retrieval.py) | Grouped evaluation with reference coverage and identity holdout |
| [scripts/](scripts/) | Historical Kaggle notebook packaging, replay, and ranking experiments |
| [tests/](tests/) | Scoring, data and ranking tests built from generated fixtures |

## Competition record

- The [experiment log](EXPERIMENTS.md) records validation results, Kaggle scores, runtime and decisions from the first baseline through the final submission.
- The [asset audit](docs/ASSET_AUDIT.md) documents the GPU inputs and their provenance. The GPU packagers expect versioned notebooks, weights and replay artifacts obtained separately. Some historical inputs were private or had incomplete training provenance. Use the CPU quickstart for a standalone run.
- The [top solutions review](docs/TOP_SOLUTIONS.md), [competition post-mortem](docs/POSTMORTEM.md) and [LLM workflow retrospective](docs/LLM_WORKFLOW_RETROSPECTIVE.md) cover the leaderboard results and lessons.

The [MIT license](LICENSE) covers original code and documentation contributed to this repository. Competition data and third-party assets have their own terms. See the [competition rules](docs/RULES.md) and [asset audit](docs/ASSET_AUDIT.md) for details.
