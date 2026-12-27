# CASMI26 lessons learned through EXP-019

**December 12, 2026.** The strongest scored submission is **EXP-016 at 0.532**. Keep **EXP-013** as the development control and **EXP-003 at 0.524** as the primary scored fallback. Banany plus Iter17 is the strongest local challenger and retains the inherited Engine 2 and Neon provenance gaps. [Experiment log](../EXPERIMENTS.md) · [Backlog](../BACKLOG.md)

## The same pipeline behaves differently by cohort

| GPU pipeline stage | 204 identity-audited molecules | 64 library-covered molecules |
| --- | ---: | ---: |
| EXP-003 stock | 0.270785 | 0.828342 |
| EXP-013 before the C2 swap | 0.285633 | 0.831194 |
| EXP-013 after the C2 swap | 0.293033 | 0.814267 |
| EXP-013 after C2 and the Iter17 tail reranker | 0.300033 | 0.814267 |
| EXP-013 with Banany C2 before Iter17 | 0.307692 | 0.814267 |
| EXP-013 with Banany C2 and Iter17 | 0.311996 | 0.814267 |

Values are molecule-level MRR@25 from labeled replays. Compare changes down each column. The 204 identities were absent from competition training and MassSpecGym v1 in the overlap audit. Some historical model corpora remain unverified. The 64 covered identities appear in competition training, and the audit detected zero exact acquisition copies at the reported tolerance. Keep the cohorts separate because their proportions in the hidden test are unknown. [Cohort construction](../EXPERIMENTS.md#exp-011) · [EXP-003 replay](../EXPERIMENTS.md#exp-012) · [EXP-013](../EXPERIMENTS.md#exp-013) · [EXP-015](../EXPERIMENTS.md#exp-015) · [EXP-017](../EXPERIMENTS.md#exp-017)

- **C2 can help where direct evidence is weak, and it can displace a correct leader.** On 204 molecules Sanpier gained **+0.007400** over no swap, with three top-1 wins and zero losses. The 95% paired interval crossed zero, and removing the three biggest gains reversed the sign. On 64 covered molecules both swap policies lost **−0.016927**, including two top-1 losses in the 13 negative-mode queries without simulator scores. [EXP-018](../EXPERIMENTS.md#exp-018)
- **Iter17 delivered a tail-ranking gain with low incremental runtime.** On 204 molecules it gained **+0.007000** with a 95% paired interval of **[+0.002504, +0.012203]**, and the gain remained positive after dropping the three biggest improvements. On the covered cohort it reordered 25 lists and left every true rank unchanged. It preserved rank 1 and candidate membership on both panels, adding 56 and 35 seconds, respectively. Keep it in the 0.532 reference. [EXP-015](../EXPERIMENTS.md#exp-015) · [EXP-017](../EXPERIMENTS.md#exp-017)
- **Removing Engine 2 changes which queries benefit.** The ablation saved 57 minutes and lost **0.010180** MRR@25 overall on 204 molecules, with an interval crossing zero. The simulator-covered positive-mode subgroup lost **0.041366** while the uncovered negative-mode subgroup gained **0.029323**. Keep Engine 2 in the control and measure a reproducible replacement by subgroup. Polarity and simulator availability coincide in this replay. [EXP-014](../EXPERIMENTS.md#exp-014)

## Candidate coverage and rank need separate measurements

- **Direct spectral matching is a strong control when independent reference spectra exist.** Fragment reciprocal-rank fusion scored **0.922605** in the source holdout, versus **0.915576** for max cosine. The interval for the fusion gain crossed zero. All library-only variants scored zero when reference identities were held out. Keep this as a diagnostic split and log the availability of a correct reference. [EXP-001](../EXPERIMENTS.md#exp-001)
- **Catalog membership and top-25 recall can diverge sharply.** On the 250 known natural products, COCONUT contained **249 truths** before truncation and mass ranking retained **161** in the top 25. The spectral analog ranker increased that to **229** using the same untruncated candidate sets. It also improved from **0.124736 to 0.298773 MRR@25** on the held-out RIKEN panel. These results support analog scoring for candidate work. [EXP-004](../EXPERIMENTS.md#exp-004) · [EXP-005](../EXPERIMENTS.md#exp-005) · [EXP-006](../EXPERIMENTS.md#exp-006)
- **Better catalogs helped more than wider mass windows.** On the MassBank panel, adding ChEBI lifted top-25 recall from **60.0% to 66.4%** and MRR@25 from **0.334226 to 0.383282**. Broadening the mass search admitted more distractors and scored **0.327516**. Keep the original consensus ±10 ppm window for this CPU comparator. Its complete Kaggle submission scored **0.272**, so use it to test independent candidate channels. [EXP-007](../EXPERIMENTS.md#exp-007) · [EXP-008](../EXPERIMENTS.md#exp-008)
- **The current GPU stack still misses structures that no tail reranker can recover.** EXP-013 retrieved **114 of 204** truths in the top 25. Iter17 retained the same candidates, leaving **90** missing. On the covered replay it retained **59 of 64**. Trace missing truths through library retrieval, catalogs, the virtual tier, and final truncation before deciding where to add candidates. When an independent catalog contains an omitted truth, measure whether inclusion displaces another supported candidate. [EXP-013](../EXPERIMENTS.md#exp-013) · [EXP-017](../EXPERIMENTS.md#exp-017)

## Tests that changed our priorities

| Idea | Evidence | Action |
| --- | --- | --- |
| Add neutral-loss fusion to the library control | Fragment-only fusion scored 0.922605 and the dual-channel version scored 0.922429 on the same panel. | Keep fragment-only as the reference. [EXP-001](../EXPERIMENTS.md#exp-001) |
| Restore a strong early candidate in one tail slot | The fixed rule gained 0.000200 in the library-covered proxy and zero in identity holdout. | Defer the tail rule. [EXP-010](../EXPERIMENTS.md#exp-010) |
| Protect the early leader at cosine ≥0.95 | Gained 0.035032 on the CPU library-covered proxy, but the full EXP-003 replay made zero promotions across 268 molecules. | Measure activation in the actual pipeline before promoting a proxy result. [EXP-011](../EXPERIMENTS.md#exp-011) · [EXP-012](../EXPERIMENTS.md#exp-012) |
| Treat five 0.531 public notebooks as independent alternatives | The decoded sources have the same substantive ranking policy. Banany and Dvorkin provide distinct changes. | Compare isolated changes against EXP-013. [Public baseline review](PUBLIC_BASELINE_REVIEW.md#comparison-of-the-seven-notebooks) |
| Remove the standalone analog ranker | Dvorkin v54 to v55 went from 0.531 to 0.525 after removing the ranker and several dependent steps. | Hold Engine 2 fixed and isolate the analog branch. The published score change covers the bundled revision. [Revision audit](PUBLIC_BASELINE_REVIEW.md#dvorkin-v55-removes-one-analog-dependency-and-several-uses) |

## What we can use for the final decision

- **Public scoring, validation, and reproducibility each provide different evidence.** EXP-016 reproduced the published 0.532 in a Kaggle hidden rerun. At the December 12, 21:16 CET public snapshot it ranked **879 of 7,311**, with the top-10% cutoff at 731. Final medals use the private board. EXP-002 and EXP-003 share substantial upstream assets, so their distinct scores provide limited protection against shared dependency failures. [Backlog snapshot](../BACKLOG.md) · [Submission receipt](../EXPERIMENTS.md#exp-016) · [Leaderboard](https://www.kaggle.com/competitions/enveda-casmi26-molecule-id-mass-spectra/leaderboard)
- **Inference pins and training provenance need separate checks.** We verified the seven EXP-013 late-scorer files against the author's training release. Engine 2's exact ranker-row builders and historical fingerprint-logit cache remain open. The eight additional Neon checkpoints have verified inference artifacts, while the original training pipeline and split lineage remain open. Review the organizer's reproducibility guidance and record the producers and inputs or replacements for each final candidate. [Asset audit](ASSET_AUDIT.md) · [Organizer clarification](https://www.kaggle.com/competitions/enveda-casmi26-molecule-id-mass-spectra/discussion/762314)
- **Banany's gain persisted with Iter17.** At cap 15 and library guard 0.825, the paired improvement over Sanpier was **+0.011963** MRR@25 with four additional top-1 matches. Removing the three largest gains left **+0.002606**. Recall stayed at **114/204**. Both policies produced identical inputs for Iter17 on the covered cohort. [EXP-018](../EXPERIMENTS.md#exp-018) · [EXP-019](../EXPERIMENTS.md#exp-019)
