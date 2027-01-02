# Gastrointestinal Bleeding, Immune-Mediated Hepatitis and Hepatic Encephalopathy Across Systemic Therapies for Hepatocellular Carcinoma: An Active-Comparator FAERS Disproportionality Study

Reproducible Python (3.10) and R (4.5.3) active-comparator pharmacovigilance disproportionality pipeline, full-precision dual-engine cross-verification (`cross_verify_py_r.py` and `cross_verify_r.R` with `digits = NA`, including all 24 full-precision Table S8A strata, 26 active-comparator contrasts, 10 Weibull time-to-onset domains, and exact permutation Spearman calibrations), vector figure-generation code, and frozen summary tables across eight systemic therapies for hepatocellular carcinoma.

> **Versioning note:** The immutable `v1.0-submitted` tag preserves the initial submission snapshot, while the `main` branch provides the updated reproducible analysis suite and frozen aggregate results.

## Contents

### `code/`
- `code/cross_verify_py_r.py`
- `code/cross_verify_r.R`
- `code/stage1_analyze.py`
- `code/stage1_download.py`
- `code/stage2_generate_figures.py`
- `code/tnr_nogrid_mpl.py`

### `results/`
- `results/Table1_regimen_baseline.csv`
- `results/Table2_active_comparator_tradeoffs.csv`
- `results/Table3_rct_uspi_calibration.csv`
- `results/TableS2_empirical_null_30pt.csv`
- `results/TableS3_weibull_tto_windows.csv`
- `results/TableS4_tto_missingness_smd.csv`
- `results/TableS5_ddi_concomitant.csv`
- `results/TableS6_multiverse_32specs.csv`
- `results/TableS7_regional_replication.csv`
- `results/full_precision_verification_py.json`
- `results/master_results.json`
- `results/meddra_pt_definitions.json`
- `results/r_cross_verify_453.json`

### `environment/`
- `environment/manifest_sha256.json`
- `environment/python_environment.txt`
- `environment/r_session_info.txt`

## Public Data Access

All analyses rely exclusively on open-access public regulatory datasets: openFDA FAERS adverse event reports, FDA USPI structured product labeling, and ClinicalTrials.gov v2 Phase III trial safety summaries.

## Reproduction

1. Install Python 3.10 and R 4.5.3 dependencies recorded in `environment/python_environment.txt` and `environment/r_session_info.txt`.
2. Verify SHA-256 integrity of all scripts and frozen aggregate outputs against `environment/manifest_sha256.json`.
3. Execute the analytical, independent R 4.5.3 cross-verification, and figure-generation scripts in order:

```bash
python code/stage1_download.py
python code/stage1_analyze.py
python code/cross_verify_py_r.py
Rscript code/cross_verify_r.R
python code/stage2_generate_figures.py
```

## License

Released under the MIT License (see `LICENSE`).
