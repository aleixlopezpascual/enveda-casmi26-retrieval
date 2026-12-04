# Evaluation and submission

## Mean Reciprocal Rank at 25

Let $U$ be the number of molecules in the scored split, $s_u$ the answer SMILES, and $\hat{s}_{u,j}$ candidate $j$ in that molecule's submitted list. With $C(s)$ denoting the scoring canonicalization below, define the first correct 1-based position as

$$
r_u = \min\{ j \in \{1,\dots,\min(25,k_u)\} : C(\hat{s}_{u,j}) = C(s_u) \},
$$

where $k_u$ is the number of candidates and $r_u=\infty$ when the set of matches is empty. Only valid canonical keys can match.

$$
\operatorname{MRR@25} = \frac{1}{U}\sum_{u=1}^{U}
\begin{cases}
1/r_u & \text{if } r_u \leq 25, \\
0 & \text{otherwise.}
\end{cases}
$$

Each molecule contributes equally regardless of its number of spectra. Scores range from 0 to 1 and higher is better. The first correct candidate contributes 1, 0.5, and 0.04 at ranks 1, 2, and 25 respectively. For three molecules with a rank-1 hit, a rank-2 hit, and a miss, the score is $(1 + 0.5 + 0)/3 = 0.5$. Repeated correct guesses add zero beyond the first hit. [Official evaluation](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/overview/evaluation)

## Structure matching

Both answer and candidate pass through RDKit 2026.03.3 (PyPI package pin `rdkit==2026.3.3`). Parse SMILES, remove stereochemistry before tautomer enumeration, canonicalize with RDKit's default `TautomerEnumerator`, generate InChIKey, and compare the first 14 characters. Removing stereo first prevents stereocenters from influencing which tautomer RDKit selects. Different stereo annotations and tautomer drawings can therefore receive equal credit. The scorer compares heavy-atom element counts as a prefilter, with hydrogen excluded and charge ignored. Invalid, nonempty SMILES consume their submitted rank and cannot match. The official data describe one correct structure per molecule. The scoring notebook also accepts comma-delimited equivalent answers internally and still credits only the first hit. [Official scoring notebook](https://www.kaggle.com/code/metric/casmi-mean-reciprocal-rank)

## Submission file

Write a header and one CSV row for every distinct `molecule_id` in the runtime test file. Each `smiles` cell contains 1–25 candidate SMILES joined by ASCII semicolons, ordered from most to least likely. Preserve molecule IDs exactly. The following illustrative CSV shows two rows and can be adapted by replacing the example IDs with those in the relevant test mount.

```csv
molecule_id,smiles
m_example_1,CCO;CC(=O)O;c1ccccc1
m_example_2,CC(=O)NC
```

Name the notebook output `submission.csv`. Missing required columns, an empty submission, null IDs or SMILES, duplicate IDs, rows without a nonempty candidate, and rows with more than 25 candidates are invalid. The metric trims whitespace around tokens and ignores empty tokens. Write clean fields without blank tokens. In the metric function an omitted scored ID contributes zero and an extra ID is ignored. Meet the official complete-ID requirement when writing the file. [Official evaluation](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/overview/evaluation) · [Official scoring notebook](https://www.kaggle.com/code/metric/casmi-mean-reciprocal-rank)

## Local evaluation

Call `src.metrics.mrr_at_25(solution, submission)` with pandas tables containing `molecule_id` and `smiles`. For the solution, use one validated answer row for each held-out molecule. The local scorer requires the pinned RDKit version and rejects malformed answer tables. Run `python -m pytest tests/test_metrics.py` to verify the edge cases. The public leaderboard scores the public split of the hidden data, and the final private leaderboard uses a different split. The bundled example test is for development. [Host clarification](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741404)
