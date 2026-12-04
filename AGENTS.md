# Workspace guidelines

## Architecture

- `docs/` holds the competition overview, scoring contract, rules, and data schema. Record specification changes against the original Kaggle source.
- `data/raw/` holds the original files. Write derived data, folds, OOF predictions, model artifacts, and submission drafts to `data/processed/`. Keep both directories out of Git.
- `notebooks/01_eda.ipynb` is the first data inspection entry point. Put reusable code in `src/` and third-party notebook downloads in the ignored `notebooks/external/` directory. Record their provenance in its `README.md`.
- `src/data.py` loads data, `src/metrics.py` scores candidates, `src/models.py` is the model entry point, and `src/utils.py` exposes workspace paths. Use typed Python and run `python -m pytest` before committing a pipeline change.

## Cross-validation

- Build a versioned five-fold split from training labels using a fixed seed of 42. Assign folds at the level of tautomer-canonical InChIKey14 computed from `normalized_smiles` with the scoring implementation. Group all spectra, adducts, and library occurrences of a structure together. Verify that each canonical key occurs in only one fold and record the split version and fingerprint.
- Fit learned transforms, feature selection, rankers, and hyperparameter selection on fold-training data. When simulating structures with no public spectra, exclude every held-out canonical key from spectral reference indices and training. For a library-covered slice, use independent reference spectra and exclude exact copies and correlated acquisitions of the query. Report candidate coverage and results by slice and by source. Keep the same folds and reference policy for comparisons.
- Use the Enveda natural-product example library as a domain-relevant validation slice, accounting for matching structures in other libraries. Use the downloadable test and sample CSV for schema and output smoke tests. Kaggle replaces the example test during scoring.
- Aggregate spectra before scoring. Save one OOF row per validation molecule with its fold, true structure, and ranked predictions. Report pooled molecule-level MRR@25, fold scores and sizes, and the exact scoring environment. Use public leaderboard scores as a separate check.

## Metric and submission

- Score with `src.metrics.mrr_at_25` and pin `rdkit==2026.3.3`. Strip stereochemistry, canonicalize tautomers, and compare the first 14 characters of InChIKey. For the first correct candidate at 1-based rank `r` up to 25, credit `1/r`. Credit zero for a miss and average over validation molecules.
- Canonicalize the training SMILES before grouping or comparing structures. Use the precomputed dataset keys for exploratory inspection, with scorer-derived keys for decisions. When producing a ranked list, deduplicate candidates by the scoring key before taking the best 25.
- At inference, verify that prediction IDs exactly equal the set of IDs in the mounted test data. Check one nonempty semicolon-separated SMILES field per ID, with 1–25 guesses. Write `submission.csv` and verify the offline Kaggle runtime before submission.

## Experiment logging

- Add an entry to [EXPERIMENTS.md](EXPERIMENTS.md) for each comparable run, including failed runs. Record the Git commit, hypothesis, data/fold versions, seed, dependencies, external inputs and licenses, runtime, metric values, and a decision grounded in the results.
- Use `—` for unavailable scores. Record the Kaggle version or submission ID alongside any public LB result. Reference generated artifacts by local path or run ID and keep competition data within the access terms summarized in [RULES.md](docs/RULES.md).
