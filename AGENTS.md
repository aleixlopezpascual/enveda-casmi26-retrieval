# Enveda CASMI 2026 agent instructions

Use this file as the repository-wide guidance. Edit it directly when a convention changes. Cursor can read it at the repository root. Copilot, Claude Code, and Gemini CLI have the corresponding paths described in [Assistant setup](#assistant-setup).

## Start here

- This is a molecule-retrieval competition. Aggregate LC–MS/MS spectra into one ranked list of 1–25 candidate SMILES per `molecule_id`. Optimize molecule-level MRR@25 and monitor top-1 accuracy and candidate recall.
- Use `src.metrics.mrr_at_25` and scorer-canonical InChIKey14 throughout. Install `rdkit==2026.3.3`, which reports version `2026.03.3`. Parse SMILES, remove stereochemistry before canonicalizing tautomers, then take the first 14 InChIKey characters. Scoring also checks heavy-atom element counts. The first correct rank `r` contributes `1/r`. A miss contributes zero. [Evaluation contract](docs/EVALUATION.md)
- Group all spectra and sources of each scorer identity together. Use seed 42 and the fixed fold manifest for comparable experiments. Reserve the packaged test file for I/O checks. Kaggle substitutes hidden spectra during scoring.
- Use Python 3.12 locally and install [requirements.txt](requirements.txt). Run `python -m pytest` before committing pipeline changes. Read the [backlog](BACKLOG.md) for current priorities and record results and Kaggle versions in the [experiment log](EXPERIMENTS.md).
- Keep data, generated artifacts, credentials, and third-party notebook copies out of Git. Use eligible external inputs with recorded versions, licenses, and training provenance. Follow the [competition rules](docs/RULES.md).

## Architecture and stack

| Path | Role |
| --- | --- |
| [docs/](docs/) | [Overview](docs/OVERVIEW.md), [evaluation contract](docs/EVALUATION.md), [rules](docs/RULES.md), [data schema](docs/DATA.md), and [public baseline analysis](docs/PUBLIC_BENCHMARK.md) |
| `data/raw/` and `data/processed/` | Original competition files and ignored derived artifacts, including fold manifests, predictions, metrics, weights, and submission drafts |
| [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb) | Inspect schemas, bounded samples, molecule coverage, and the submission template |
| [notebooks/external/README.md](notebooks/external/README.md) | Record provenance for ignored public notebook copies and Kaggle reproductions |
| [src/data.py](src/data.py), [src/utils.py](src/utils.py) | Open train/test Parquet with PyArrow, load the CSV template with string IDs, and resolve workspace paths |
| [src/models.py](src/models.py) | NumPy CPU library retrieval, sparse fragment and neutral-loss scoring, and molecule-level ranking |
| [src/metrics.py](src/metrics.py) | RDKit scoring identity and pandas MRR@25 |
| [src/validate_retrieval.py](src/validate_retrieval.py), [src/predict_retrieval.py](src/predict_retrieval.py) | Local grouped benchmark and inference entry points |
| [src/validate_catalog.py](src/validate_catalog.py), [src/validate_ranking.py](src/validate_ranking.py) | Independent structure-catalog coverage and molecule-paired stage comparisons |
| [src/analog.py](src/analog.py), [src/validate_analogs.py](src/validate_analogs.py) | Sparse spectral analog retrieval and fixed-shortlist reranking with panel identity exclusion |
| [src/validate_analog_transfer.py](src/validate_analog_transfer.py), [src/predict_analogs.py](src/predict_analogs.py) | Independent-source analog benchmark and offline submission inference |
| [src/validate_coverage.py](src/validate_coverage.py) | Candidate coverage ablations with a frozen analog ranker |
| [src/validate_rescue.py](src/validate_rescue.py) | Coverage audit for molecules left empty by the catalogs and direct library search |
| [src/audit_replay_panel.py](src/audit_replay_panel.py), [src/validate_replay_proxy.py](src/validate_replay_proxy.py) | Audit source exposure and test ranking changes on labeled CPU proxies |
| [src/validate_candidate_retention.py](src/validate_candidate_retention.py), [src/leader_protection.py](src/leader_protection.py) | Reproduce late ranking stages, test candidate retention, and export the fixed rank-1 gate comparison |
| [scripts/package_exp007.py](scripts/package_exp007.py), [scripts/package_exp012.py](scripts/package_exp012.py) | Build the offline CPU notebook and the private GPU diagnostic from pinned sources |
| [scripts/package_exp013.py](scripts/package_exp013.py) | Build the pinned 0.531 stack's private paired replay, full-example timing run, and Engine 2 ablation |
| [scripts/package_exp017.py](scripts/package_exp017.py) | Adapt the pinned Iter17 replay to the library-covered cohort and capture pre-C2 evidence |
| [tests/](tests/) | pytest coverage for metric parity, retrieval, coverage, ranking, and replay input and output |

The local comparator is deterministic spectral retrieval with no fitting step or learned loss. It uses NumPy, pandas, PyArrow, and RDKit. The reproduced EXP-003 GPU pipeline combines library searches, structure catalogs, fingerprint models, learned rankers, and ICEBERG and GLACIER spectral simulation. Its pinned dependencies and historical training provenance gaps are documented in the [asset audit](docs/ASSET_AUDIT.md). Keep run outputs under `data/processed/`.

### Spectrum data and performance

- The verified training file is about 3.03 GB and contains about 2.54 million labeled spectra. Each row is a spectrum with aligned, variable-length `ms2_mzs` and `ms2_normalized_intensities`. Train provides `normalized_smiles` and `ingest_lib`. Test provides `molecule_id` and `spectrum_id`. Fit and run inference with columns available for both sides. Use train-only fields for labels, provenance, and offline quality checks.
- Use column projection and bounded Parquet batches. The CPU retriever reads batches of 16,384 rows, matches adducts, and uses a ±10 ppm precursor window before decoding matched rows into Python objects. Reuse the shared scan and avoid a dense query-by-library matrix.
- The current peak transform drops fragments above precursor m/z + 2 Da, applies a 1% relative intensity floor, keeps at most 128 peaks, and bins at 0.02 Da. It square-roots intensities, retains the strongest peak per bin, and L2-normalizes the weights. Fragment cosine is the main signal. Neutral losses form an optional channel. Preserve peak pairing when filtering, sorting, or augmenting spectra.
- Handle expected source differences explicitly. Check required columns, aligned arrays, and finite positive precursor m/z. Preserve unknown adducts, missing collision energies, and empty peak lists as explicit missing evidence where the channel supports them. Prefer `collision_energy_ev` for comparable energy inputs. Fail on malformed files or schema mismatches with the file, split, or row context. If a reference row is excluded, count it and record the reason. Fail inference if any test molecule has no valid candidates.
- Profile wall time, peak RAM or VRAM, and candidate count on held-out data and a representative Kaggle workload. Use sparse representations and batched GPU inference where the model supports it. If introducing mixed precision, verify score parity and retain adequate precision for mass-window checks, score normalization, and deterministic tie resolution.

## Competition strategy and validation

- Use `rrf` as the local library-retrieval reference and `max` as its control. The natural-product panel measured 0.9226 MRR@25 for `rrf` with reference spectra from other libraries. Its paired gain over `max` was uncertain. Library-only retrieval scored zero under identity holdout. Compare local runs on the same folds and Kaggle runs by pinned notebook version.
- [EXP-016](EXPERIMENTS.md#exp-016) leads the public submissions at 0.532 MRR@25. Keep [EXP-003](EXPERIMENTS.md#exp-003) at 0.524 and [AS355](EXPERIMENTS.md#exp-002) at 0.521 as scored alternatives with substantial shared assets. [EXP-008](EXPERIMENTS.md#exp-008) is the independent 0.272 CPU catalog and analog baseline. Track training provenance and final selection in the [backlog](BACKLOG.md).
- Use the pinned [EXP-013](EXPERIMENTS.md#exp-013) notebook as the development control for changes to the public GPU stack. Compare rankers on its fixed candidates first and report the 204 identity-audited and 64 library-covered replay cohorts separately. With Iter17 active, Banany's fixed rank-1 swap gained 0.011963 MRR@25 over Sanpier on the first cohort and matched it on the second. The pre-C2 control scored 0.831194 on the covered cohort. Keep Banany plus Iter17 as the first local challenger and review its inherited training provenance before a scored run. [EXP-017](EXPERIMENTS.md#exp-017) · [EXP-019](EXPERIMENTS.md#exp-019)
- Strong public methods combine library retrieval with structure catalogs, fingerprint models, analog candidates, gradient-boosted ranking, and same-formula forward scoring. Prioritize eligible catalog coverage and measure recall before adding a reranker. Test reranking on a fixed candidate set, check rank-1 wins and losses, and use molecule-paired comparisons before promoting a change. [Public methods and tradeoffs](docs/PUBLIC_BENCHMARK.md)
- Compute groups from train SMILES with the official canonicalizer. Retain the five folds and seed in `blake2b-scorer-key-seed42-v1`. Verify no scorer key spans folds and record the assignment fingerprint. Keep the same split and reference policy per comparison. Version and explain any proposed split change.
- Keep learned preprocessing, feature selection, augmentations derived from training data, candidate prior fitting, checkpoint training, and parameter selection within the relevant training folds. Use held-out fold predictions as the final comparison. Keep `precursor_error_ppm`, released structure keys, and other label-derived values out of query features.
- Separate validation regimes. For library-covered queries, hold out the query library and audit reference independence across sources. Exclude exact spectral copies and flag correlated or near-duplicate acquisitions where provenance allows. For the no-public-spectrum proxy, exclude all held-out identities from fitting and spectral references and allow a pinned structure-only catalog. For the novel proxy, remove the true structure from the catalog and use a scaffold holdout when feasible. Treat subgroup proportions as unknown and report results by regime, source, and candidate availability.
- When replaying a pretrained GPU pipeline, audit structure and acquisition overlap against each observable training corpus. Record unknown historical inputs explicitly. Treat a library-covered acquisition holdout and an unseen-identity holdout as separate results. Report activation counts, rank-1 wins and losses, paired MRR@25, and recall@25. Use [EXP-011](EXPERIMENTS.md#exp-011) for the local proxy result and [EXP-012](EXPERIMENTS.md#exp-012) for full-pipeline replay evidence.
- For proposed augmentations, start with physically plausible controls such as peak dropout, train-calibrated m/z jitter, or intensity perturbations. Apply them to training groups only, keep precursor/adduct semantics intact, and ablate one change at a time.

## Code style and reproducibility

- Annotate function parameters, return values, and public data structures. Use `Path` for paths, explicit array dtypes for numerical interfaces, and `Literal` or typed records for finite option sets. Validate table schemas at I/O boundaries.
- Follow PEP 8, use descriptive names and absolute standard-library and third-party imports, and keep dependency groups ordered. Use Ruff to check touched Python files when available. Scope formatting and lint fixes to the change, and keep `python -m pytest` as the required pre-commit check.
- Use explicit seeds for randomized work. Prefer `numpy.random.default_rng(42)`. When adding a stochastic trainer, seed Python and the framework as well as loader workers, use stable ordering for ties, and record unavoidable nondeterminism and the hardware or precision settings.
- Keep reusable logic in `src/` and notebooks focused on orchestration or inspection. Handle expected exceptions near the boundary, retain useful error context, and avoid swallowing unexpected failures. Test regressions for malformed spectra, missing candidates, leakage exclusion, and score or output changes when the affected code path warrants it.
- Record every comparable run, including failures, in the [experiment log](EXPERIMENTS.md). Include the commit, data/input hashes, fold version and fingerprint, seed, parameters, software versions, model provenance, runtime and memory, per-fold and pooled metrics, decision, and artifact paths. Record the exact notebook version or submission ID for public results.

## Common workflows

### Run the local grouped benchmark

1. Set up the environment and download the official files using the [README](README.md#local-setup).
2. Use a fresh experiment output path. The command runs all five folds across the library and identity-holdout regimes and writes `folds.csv`, `predictions.parquet`, and `metrics.csv`.

   ```bash
   python -m pytest
   python -m src.validate_retrieval --data-dir data/raw --output data/processed/EXP-NEW
   ```

3. Verify the fold fingerprint and group counts. Save one OOF row per molecule for each method and regime, with fold, true structure, and ranked predictions. Report official pooled MRR@25, per-fold values and sizes, top-1, and recall@25. For shortlist work also log recall before truncation.

### Add a candidate channel or ranker

1. Specify the hypothesis, input provenance, candidate set, and expected improvement by validation regime. Keep the frozen `rrf` benchmark as the local comparator.
2. Implement generation or scoring behind the existing molecule-ranking path. Return scorer-keyed candidates with valid SMILES, stable scores, and availability flags where relevant. Merge by canonical key before ranking and truncation.
3. For a learned model, generate fold-specific candidate evidence and train on its training groups. Consider bitwise binary cross-entropy for a fingerprint prediction head or a query-group ranking loss for candidate reranking. Evaluate either with official MRR@25 after molecule pooling and deduplication.
4. Compare against the same frozen folds, check where top-1 wins and losses come from, and profile runtime. Promote only when the recorded evidence supports the change.

### Replay a late ranking change

1. Pin the EXP-003 source, image, and mounted assets. Use [the replay packager](scripts/package_exp012.py) for the CASMI 2022 diagnostic. Give the notebook spectra with opaque IDs and keep the truth table local. Generate exactly one template row per distinct molecule ID and retain every spectrum. Verify the generated setup and export cells before starting a GPU job.
2. Run the stock stages once. Save every pre-E180X list and the final lists after rollback. For the EXP-012 gate, use the early candidate's own same-adduct fragment cosine under the frozen transform and ±10 ppm window. Exclude Enveda-180 references and exact spectral copies. Restore the early leader only at cosine ≥0.95 and only when its scorer identity is already present in the final list. Preserve candidate membership and the relative order of the other candidates.
3. Validate ID coverage and compare the saved `stock.csv` and `protected.csv` against the local labels with `python -m src.validate_ranking`. Keep `pre-e180x.csv`, `support.csv`, and the run receipt with the ranking files. Report the 204-molecule unseen-to-training and the 64-molecule library-covered cohorts separately. A run with zero promotions measures how often the rule fires on that panel. Apply the competition submission workflow only after a paired gain transfers to the full pipeline and a scored run is authorized. [Replay commands and receipts](EXPERIMENTS.md#exp-012)

### Simulate inference and submit on Kaggle

1. Run the local example inference using the mounted file layout.

   ```bash
   python -m src.predict_retrieval --data-dir data/raw --method rrf \
     --output data/processed/EXP-NEW/example_submission.csv
   ```

   For the spectral-analog fallback, run the offline entry point with the pinned COCONUT and ChEBI archives from [EXP-007](EXPERIMENTS.md#exp-007).

   ```bash
   python -m src.predict_analogs --data-dir data/raw \
     --archive data/raw/coconut/compound-discoverer-2024.zip \
     --chebi data/raw/chebi/rel253-chebi_3_stars.sdf.gz \
     --output data/processed/EXP-NEW/example_submission.csv
   ```

2. Validate that IDs exactly match the mounted `test.parquet`, with one row per distinct ID and columns `molecule_id,smiles`. The second field must contain 1–25 parseable, distinct scorer identities as SMILES separated by semicolons, strongest candidate first. Use the current test mount for IDs and candidates. The library-only local comparator requires a validated fallback for uncovered molecules before a scored run.
   The spectral-analog entry point uses the approximate COCONUT search only when both its primary catalog and direct library results are empty. Measure its coverage and runtime separately from the existing ranking routes.
3. For a Kaggle run, pin the notebook and inputs, disable internet access, and attach the required data, models, and dependency wheels. Write `/kaggle/working/submission.csv` and verify the saved notebook output. Allow headroom under the official nine-hour CPU/GPU limit for the full hidden rerun. Treat a short example run as a format and runtime smoke test.
4. Submit the exact validated notebook version when authorized and log the submission ID and status.

   ```bash
   kaggle competitions submit enveda-casmi26-molecule-id-mass-spectra \
     -k OWNER/NOTEBOOK_SLUG -v VERSION -f submission.csv -m "EXP-NNN concise change"
   ```

### Assistant setup

Run `./scripts/setup-agent-instructions.sh` from the repository root after checkout. The script creates relative links and reports conflicts for manual review.

| Assistant | Entry point | Target |
| --- | --- | --- |
| Cursor | `AGENTS.md` | Root guidance |
| GitHub Copilot | `.github/copilot-instructions.md` | `../AGENTS.md` |
| Claude Code | `CLAUDE.md` | `AGENTS.md` |
| Gemini CLI | `GEMINI.md` | `AGENTS.md` |
