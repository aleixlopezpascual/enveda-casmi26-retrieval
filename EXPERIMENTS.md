# Experiments

## Master Results Table

| Exp ID | Date | Commit | Hypothesis | CV Score | LB Score | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| [EXP-001](#exp-001) | 2026-12-04 | `03ccfec` + working tree | Test fragment rank fusion and neutral losses against max cosine. | 0.922605 source holdout / 0.000000 identity holdout | — | Use fragment rank fusion as the comparator and retain max cosine as the control. |
| [EXP-002](#exp-002) | 2026-12-04 | `03ccfec` + working tree | Reproduce the published AS355 baseline with its exact code and mounted input versions. | — | 0.521 | Kaggle submission `59363979` reproduced the public baseline. |

CV and LB scores use molecule-level MRR@25. LB denotes the public Kaggle leaderboard unless explicitly labeled otherwise. Use `—` when a score is unavailable.

## Standard entry template

```markdown
### EXP-NNN

- Date and status
- Git commit and parent experiment
- Hypothesis and one primary change
- Data snapshots and external input versions, provenance, and licenses
- Split version, grouping key, seed, fold sizes, and reference-index policy
- Command, dependency versions, compute, and runtime
- Pooled OOF MRR@25, per-fold MRR@25, slice metrics, and candidate coverage
- Public LB score, submission ID, notebook version, and runtime if applicable
- Artifact paths for fold assignments, OOF predictions, weights, and submission
- Decision, supporting evidence, and follow-up
```

### EXP-001

- Completed on local arm64 CPU in 184.58 seconds using Python 3.12.8, NumPy 2.5.1, pandas 3.0.5, PyArrow 26.0.1, and RDKit 2026.03.3. Run `python -m src.validate_retrieval`. The only data input was the official training Parquet, SHA-256 `9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98`. No pretrained checkpoints were used.
- The query source contained 1,184 spectra of 250 canonical structures. All `enveda-np-examples` rows and exact re-ordered copies of panel peak arrays were excluded from spectral references. In the library scenario reference spectra from other sources could match the queries' structures. In the identity-held-out scenario all canonical structure keys in the active fold were excluded from ranking. The library scenario retained 248 reachable answers at ±10 ppm and exact adduct.
- `blake2b-scorer-key-seed42-v1` assigned 53, 51, 60, 47, and 39 molecules to the five folds. Fold manifest SHA-256 is `d2b58bf8adf54a92d64ad0a037e163e3de860b75c05d11347c1349c58e8e6b73`.
- Pooled library MRR@25 was 0.915576 for max fragment cosine, 0.922605 for fragment reciprocal-rank fusion (RRF), and 0.922429 for fragment plus neutral-loss RRF. Fragment RRF fold scores were 0.942610, 0.928396, 0.958333, 0.917933, and 0.838511. Library recall@25 was 0.992 across variants, with top-1 rates 0.864, 0.884, and 0.880. All three scored zero on identity holdout. The exact competition scorer agreed with every pooled score.
- Fragment RRF minus max cosine gave +0.007029 MRR with a paired molecule-bootstrap 95% interval of [−0.013876, +0.028198] at 20,000 draws and seed 42. Top-1 improved for 14 molecules and worsened for 9. Keep max cosine as the control. Defer dual-channel fusion and prioritize a catalog candidate channel for the identity-held-out slice.
- Find per-molecule predictions, fold assignments, and metrics in `data/processed/EXP-001/`. The separate `example_submission_rrf.csv` smoke test ran in 117.92 seconds and contained all 400 mounted example IDs, with 1–25 unique candidate strings per row. See [the public methods review](docs/PUBLIC_BENCHMARK.md) for methodology and the evidence behind the next iteration.

### EXP-002

- Source is kozykappa’s AS355 version 2. It has the same 36 code cells as the independently reported 0.521 reproduction, version 16 and submission `59305127`. The joined code-cell SHA-256 is `feb1184157aa5709f4d9cb2dfe9409601238791f536cb461d9bc7491124147a3`. [Source](https://www.kaggle.com/code/kozykappa/casmi26-lb-0-521-isomer-fusion-as355) · [Reproduction](https://www.kaggle.com/code/alexchilton/casmi26-0-521-what-moved-the-board-78-arms)
- Uploaded as private version 1 on T4 with internet disabled. Readback matched the public source code, Docker image, 16 dataset version IDs, one upstream notebook version ID, and the competition mount. The local source receipt and upload metadata are in the ignored `notebooks/external/as355-reproduction/` directory. [Private run](https://www.kaggle.com/code/aleixlopez/casmi26-as355-reproduction)
- Reviewed the public v80 training recipe, the v2 scorer's training description, and the attributed inference assets' checksums and license notes. The original notebook filters NIST-tagged records in its GNPS overlay. The reference baseline's local CV score is unavailable.
- The offline example run completed in about 46 minutes 34 seconds. The CSV in `data/processed/EXP-002/submission.csv` matched all 400 example test IDs and held 1–25 parseable, pairwise-distinct scoring structures per row under RDKit 2026.03.3. Its SHA-256 is `7583e0aadd3b0196bcf5ee443aac3063320d037e9b3e241e3d426083d92f68d6`. The example commit runs inference on a small subset and checks format for all IDs. Kaggle runs the full pipeline on its hidden inputs for scoring.
- Kaggle notebook version 1 scored **0.521 public MRR@25** as submission `59363979`. Status was `COMPLETE` on 2026-12-05. The December 5 public export placed `aleixlopez` at rank 953 of 6,863 teams. The bronze position was 686 at displayed score 0.521 and the silver position was 343 at 0.522. Final medals use the private leaderboard. [My submissions](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/submissions) · [Leaderboard](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/leaderboard)
