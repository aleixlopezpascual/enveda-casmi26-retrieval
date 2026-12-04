# Experiments

## Master Results Table

| Exp ID | Date | Commit | Hypothesis | CV Score | LB Score | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| [EXP-001](#exp-001) | — | — | Pool spectral-library retrieval across each molecule's spectra to establish a baseline. | — | — | Planned |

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

- Status is planned. Establish a spectral-library retrieval baseline using shared adduct and precursor-m/z filtering, a spectral similarity score, and molecule-level pooling.
- Compare the library-covered slice with held-out structures excluded from the index. Record rank and candidate coverage before testing reranking.
