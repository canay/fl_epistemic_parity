# FL Epistemic Parity

Replication package for the study:

> Accuracy parity without epistemic parity: confidence, decision, explanation, and client/global instability in tabular federated learning

The package contains the runnable experiment and analysis code, fixed processed
benchmark arrays, aggregate outputs, and generated figures used to audit five
surfaces of federated-learning behavior: predictive utility, calibration,
decision stability, explanation agreement, and client/global consistency.

## Repository structure

- `code/`: experiment, analysis, verification, table, and figure scripts.
- `data/`: fixed processed arrays for Adult, Bank Marketing, German Credit, and
  the scikit-learn handwritten-digits benchmark.
- `results/`: aggregate primary, comparator, robustness, and diagnostic outputs.
- `figures/`: figures regenerated from the saved aggregate outputs.
- `requirements-lock.txt`: reported Python package versions.
- `checksums.sha256`: SHA-256 manifest for the public package.
- `DATA_LICENSES.md`: dataset provenance, licenses, and attribution.

The repository deliberately excludes manuscript source, internal workflow
records, private logs, caches, and raw CIFAR-10 files.

## Environment

Create an isolated environment and install the recorded dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-lock.txt
```

The primary tabular grid was reported with Python 3.10.12, NumPy 2.2.6,
SciPy 1.15.3, scikit-learn 1.7.2, and Matplotlib 3.10.9. The comparator and
image extensions record their environments in the saved outputs and study
documentation.

## Verify the fixed processed data

```powershell
python code\verify_data.py
```

The script checks train/test sizes, encoded dimensions, feature-group tiling,
binary labels, train-standardization, and fixed attribution-evaluation indices
against the accompanying metadata.

## Regenerate aggregate analyses and figures

Run from the repository root:

```powershell
python code\analyze.py
python code\gen_tables.py
python code\make_figures.py
python code\q1_extra_analysis.py
python code\q1_expansion_contrasts.py
python code\q1_equivalence_tost.py
python code\q1_round_sensitivity.py
python code\plot_fl_baseline_expansion.py `
  --run-dir results\fl_baseline_expansion_vps_20260614_125648 `
  --fig-dir figures\fl_baseline_expansion_vps_20260614_125648
```

The saved aggregate outputs are sufficient to inspect the reported results.
Some analysis scripts additionally require per-run arrays when recomputing
statistics from first principles; those arrays can be regenerated with the
experiment commands below.

## Rerun the experiments

Run one primary tabular unit:

```powershell
python code\run_unit.py adult fed_a0.1_E5 0
```

Run the comparator expansion:

```powershell
python code\run_fl_baseline_expansion.py `
  --out-dir results\fl_baseline_expansion_vps_20260614_125648
```

Run the architecture, heterogeneity-type, and client-scale robustness
expansion:

```powershell
python code\run_robustness_expansion.py `
  --out-dir results\robustness_expansion
```

The handwritten-digits extension is regenerated from the dataset bundled with
scikit-learn:

```powershell
python code\export_digits.py
python code\run_image_extension.py `
  --dataset digits --rounds 40 --clients 10 --seeds 5 --alphas 100 1 0.1
```

CIFAR-10 is not redistributed here. The image script downloads it through
`torchvision` when this command is run:

```powershell
python code\run_image_extension.py `
  --dataset cifar --rounds 40 --clients 10 --seeds 3 `
  --alphas 100 1 0.1 --local-epochs 5 `
  --out results\image_extension_cifar_summary.csv
```

GPU acceleration is recommended for CIFAR-10. Experiment scripts are resumable
at the unit level when the same output directory is reused.

## Integrity

Regenerate and verify the package manifest:

```powershell
python code\gen_checksums.py
Get-Content checksums.sha256
```

## Licensing

Source code is released under the MIT License. Dataset files retain the
licenses and attribution requirements listed in `DATA_LICENSES.md`. Generated
aggregate outputs and figures are provided for research verification with
attribution to this repository and the associated study.

## Citation

Use `CITATION.cff` or cite the associated article when its bibliographic record
becomes available.

Package preparation metadata: 2026-07-27 00:05 +03:00; Tool: Codex; Model:
GPT-5; Operation ID: `g11-github-journal-closure-20260727`.
