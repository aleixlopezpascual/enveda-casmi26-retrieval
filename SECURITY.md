# Security

Report suspected vulnerabilities to the repository owner through GitHub's private security advisory feature when available. Use a private channel for reports involving credentials, private inputs, or unreleased research. Include the affected revision and package versions.

The documented CPU baseline runs offline. Obtain spectra and structure catalogs from the publishers linked in the documentation. Open source notebooks and locally installed packages only from sources you trust. Keep API credentials, competition data, generated predictions, checkpoints and private run receipts outside the published repository.

The historical Kaggle replay notebooks run third-party code and load model checkpoints. Use the offline environment and the input versions recorded for each experiment. The audit of the local Python environment covers its installed packages. Dependency and training provenance for the historical GPU runs is documented separately. [Asset audit](docs/ASSET_AUDIT.md)

The pinned RDKit version is required for metric parity and pulls in Pillow. The December 27, 2026 audit reported an ImageMath advisory for Pillow 13.0.0. The CPU retrieval, analog ranking and metric paths do not call ImageMath. No patched PyPI release was available at the audit date. [Pillow advisory](https://github.com/python-pillow/Pillow/security/advisories/GHSA-rr9w-vmjp-9cg9)
