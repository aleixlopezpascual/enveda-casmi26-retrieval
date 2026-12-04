# Data inventory and schema

The file manifest and Parquet schemas were verified on 2026-12-04. Train row counts and types came from the remote Parquet footer, and example counts came from the downloaded files. [Kaggle data and file manifest](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/data)

| File | Bytes | Contents at kickoff |
| --- | ---: | --- |
| `train.parquet` | 3,033,286,496 | 2,539,608 labeled spectra in 21 row groups, 18 columns, and about 275,810 unique structures per the organizer |
| `test.parquet` | 4,848,729 | 1,213 example spectra covering 400 anonymous molecules, one row group, 12 columns |
| `sample_submission.csv` | 43,619 | 400 rows, columns `molecule_id,smiles`, with 25 candidates per row in this release |
| **Total** | **3,038,178,844** | |

The example Parquet has unique spectrum IDs and 1–9 spectra per molecule with a median of 3. Its 400 molecule IDs match the sample CSV. The organizer confirms that the example spectra come from training and that scoring uses a separate hidden test file mounted during the Kaggle rerun. Use the example files to check the I/O contract and use grouped training folds to estimate performance. [Host clarification](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741404)

## Shared spectrum fields

Arrow types are from the files. List values in the two peak arrays are aligned by index and every spectrum is scaled so its largest relative intensity is 1.0.

| Column | Train type | Test type | Meaning |
| --- | --- | --- | --- |
| `ms2_mzs` | list&lt;double&gt; | list&lt;double&gt; | Fragment ion mass-to-charge ratios |
| `ms2_normalized_intensities` | list&lt;double&gt; | list&lt;double&gt; | Relative intensity per corresponding fragment m/z |
| `base_peak_intensity` | double | double | Raw base-peak intensity before normalization, nullable in training sources that only supply relative intensities |
| `adduct` | string | large_string | Standardized description of the charged precursor relative to the neutral molecule |
| `ionization_mode` | string | large_string | Positive or negative ion mode |
| `instrument_type` | string | large_string | Instrument label, nullable free text in train, `timsTOF` in test |
| `precursor_mz` | double | double | Observed precursor mass-to-charge ratio |
| `collision_energy_orig` | string | large_string | Verbatim source encoding such as `40`, `[20 40 60]`, `35HCD`, or `6V` |
| `collision_energy_ev` | list&lt;double&gt; | list&lt;double&gt; | Energies expressed in eV, nullable when unknown. Multiple values indicate a merged acquisition. |
| `collision_energy_orig_units` | string | large_string | Source unit (`eV`, `NCE`, `V`, `unknown`), always `eV` in test |

To align train and test energy conventions, use `collision_energy_ev`. Training NCE values are converted approximately with `NCE × precursor_mz / 500 × charge factor`. A single eV value corresponds to one acquisition. Values such as `[20, 40, 60, 80]` represent merged acquisitions. The conversion depends on instrument tuning. [Kaggle data description](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/data)

## Test-only fields

| Column | Arrow type | Meaning |
| --- | --- | --- |
| `molecule_id` | large_string | Anonymous compound group and required CSV identifier |
| `spectrum_id` | large_string | Unique row identifier for a spectrum |

## Train-only fields

| Column | Arrow type | Meaning |
| --- | --- | --- |
| `ingest_lib` | string | Source library |
| `normalized_smiles` | string | RDKit-standardized labeled structure |
| `inchikey` | string | Full InChIKey for the labeled structure |
| `inchikey14` | string | Released connectivity block. Derive the scoring key from the label SMILES using the competition canonicalizer. |
| `molecular_formula` | string | Formula of the neutral labeled structure |
| `adduct_orig` | string | Source adduct before standardization |
| `precursor_error_ppm` | double | Reported error between measured m/z and the m/z implied by the label and adduct, useful for investigating label quality |
| `num_peaks` | int64 | Number of listed fragments |

The train schema comprises ten shared and eight train-only fields. Group training spectra for validation by the scoring canonical connectivity key. [Schema discussion](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/742042)

## Hidden test scope

The organizer publishes approximate test characteristics of 1,500 spectra from 400 molecules, 1–16 spectra per molecule with median 3, collected on a Bruker timsTOF. Monoisotopic masses span 157–1,159 Da with a median of 348 Da. The downloadable example covers a separate set of 400 molecules. Kaggle withholds hidden split assignments and novelty proportions. [Kaggle data description](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/data)

| Novelty class | Structure availability |
| --- | --- |
| 1 · Public spectra | Public reference spectra exist for the structure |
| 2 · Known structure | No public spectrum is available, and the structure appears in a catalog such as PubChem or COCONUT |
| 3 · Novel structure | The host describes these compounds as absent from PubChem and requiring de novo identification |

The published adduct set is `[M+H]+`, `[M+NH4]+`, `[M-H2O+H]+`, `[M-2H2O+H]+`, `[M+Na]+`, `[M+K]+`, `[M-H]-`, `[M-H2O-H]-`, `[M+CH2O2-H]-`, and `[M+Cl]-`. The downloaded example contains seven of these. Test preparation drops spectra with inconsistent precursor masses or base peaks under 1,000 raw counts, and trims fragment peaks above precursor m/z + 2 Da. [Kaggle data description](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/data)

## Training sources

The organizer describes a multi-library collection with exact duplicate spectra removed and independent measurements of shared compounds preserved. Source-level structure counts overlap. Upstream acquisition and normalization differ across sources.

| `ingest_lib` | Published spectra | Published unique structures | Source context |
| --- | ---: | ---: | --- |
| `enveda-180` | 1,153,785 | 182,941 | Bruker timsTOF with synthetic screening chemistry |
| `pluskal_ms2` | 527,581 | 46,821 | Pluskal MSnLib Orbitrap screening and bioactive compounds |
| `riken` | 347,171 | 15,892 | Plant-specialized metabolites |
| `gnps` | 220,849 | 45,750 | Heterogeneous community reference libraries with natural products |
| `massbank` | 101,727 | 9,180 | Curated spectra across labs and instruments |
| `mona` | 92,416 | 11,681 | MassBank of North America at UC Davis |
| `spectraverse` | 50,933 | 9,631 | Harmonized collection spanning several public libraries |
| `msdial` | 40,765 | 9,127 | Multi-instrument public MS-DIAL collections |
| `drug_plus` | 2,545 | 2,539 | Pharmaceutical compounds without collision-energy metadata |
| `enveda-np-examples` | 1,151 | 250 | Common natural products acquired and processed like the hidden test |
| `masaryk` | 652 | 416 | RECETOX chemical standards |

Per-source figures come from the published description. The overall training row count in the inventory comes from the actual footer. The official data page points to MIST-CF and SIRIUS for formula annotation, matchms for spectral processing, and MassIVE, GeMS, and DreaMS for unlabeled spectra or pretraining. FragHub shares substantial coverage with the provided training data. GNPS propagated annotations were omitted from the official train because they carry inferred labels. External inputs remain subject to the [licensing rules](RULES.md). [Kaggle data description](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/data)

Optional preprocessing experiments include intensity thresholds, minimum peak counts, top-intensity peaks within m/z windows, precursor-relative filtering, deisotoping, and square-root or log intensity transforms. Compare them using identical grouped folds because instrument and library differences can change their effects.

## Local storage

Keep original files under `data/raw/` and derived artifacts under `data/processed/`. Kickoff downloaded the example Parquet and sample CSV. The bulk training download was deferred because the manifest exceeds the kickoff skill's 2 GiB automatic-download threshold. [Local setup](../README.md#local-setup)
