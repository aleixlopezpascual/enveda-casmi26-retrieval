# Competition overview

Enveda CASMI 2026 is a Kaggle Featured Code Competition hosted by Enveda Therapeutics, Inc. The task is to recover the 2D chemical structures of small molecules measured by liquid chromatography coupled to tandem mass spectrometry (LC–MS/MS). Many detectable compounds in complex biological extracts lack an annotated reference spectrum. The benchmark captures three cases, ranging from compounds with public reference spectra to compounds that require de novo identification. The mixture includes natural products, plausible natural products, analogs, and synthetic compounds that resemble molecules found in nature. [Official overview](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/overview/description) · [Official data description](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/data)

## What a spectrum measures

1. Ionization gives the molecule a charge and can change its mass. A protonated molecule is written `[M+H]+`, and a deprotonated molecule is `[M-H]-`. The adduct describes that relationship to the neutral molecule.
2. The instrument records the precursor mass-to-charge ratio, `precursor_mz`. The reported adduct helps translate it to a neutral molecular mass and constrain plausible formulas.
3. Collision with neutral gas breaks some of the selected precursor ions into fragments. MS/MS records each detected fragment's m/z and intensity. The strongest fragment signal sets the base peak. A peak at the precursor m/z can remain when some intact ions survive.
4. Collision energy, adduct, polarity, and instrument affect the peak pattern. Different spectra assigned to the same `molecule_id` provide complementary evidence for a single candidate ranking. See [Data](DATA.md) for the metadata and peak encoding.

## Prediction and scoring

Generate 1–25 ranked SMILES candidates per test `molecule_id`. Kaggle averages reciprocal rank across molecules, using the first matching candidate at rank 1–25 and zero for a miss. Matching compares connectivity after tautomer canonicalization with stereochemistry removed. [Evaluation](EVALUATION.md) records the formula, exact behavior, and CSV contract.

## Official timeline

| Milestone | Kaggle date and time | Europe/Madrid deadline |
| --- | --- | --- |
| Competition opens | 2026-09-14 | — |
| Entry and rule acceptance | 2026-12-07 23:59 UTC | 2026-12-08 00:59 CET |
| Team mergers close | 2026-12-07 23:59 UTC | 2026-12-08 00:59 CET |
| Final submissions close | 2026-12-14 23:59 UTC | 2026-12-15 00:59 CET |

The official timeline was fetched on 2026-12-04. Kaggle lists deadlines at 23:59 UTC unless it specifies otherwise. Organizers can revise the schedule. [Official timeline](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/overview/timeline)

## Prizes and submission environment

The $50,000 pool pays $16,000, $12,000, $9,000, $7,000, and $6,000 for places one through five. There are up to five submissions per day and up to two final selections. Final placement is based on the private leaderboard. See [Rules](RULES.md) for eligibility and winner obligations. [Official prizes](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/overview/prizes)

Submit via a committed Kaggle Notebook. CPU and GPU runs each have a nine-hour cap. Disable internet access and attach the allowed data, models, or wheels needed at runtime. The notebook must write `submission.csv` to its output directory. During scoring, Kaggle replaces the bundled example test file with hidden data. [Code requirements](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/overview/code-requirements)

## Citation

David Healey, Christoph Krettler, Tobias Kind, Marie Killian, Seth Drake, Erik DeBloois, Ivy Lightheart, Yojana Gadiya, Pelle Simpson, Daniel Domingo-Fernandez, Viswa Colluru, August Allen, Walter Reade, Ashley Oldacre. *Enveda CASMI 2026 - Molecule ID From Mass Spectra*. Kaggle, 2026. The challenge revives CASMI, founded by Emma Schymanski and Steffen Neumann in 2012 and organized by academic teams through 2022. [Competition citation and acknowledgements](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra)
