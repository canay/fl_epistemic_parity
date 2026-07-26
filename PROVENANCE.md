# Reproducibility provenance

The public package is curated from the canonical study workspace. It is not a
raw project export.

- Primary grid: 165 evaluation units.
- Comparator expansion: 315 evaluation units.
- Robustness expansion: 195 evaluation units.
- Image extension: 32 evaluation units.
- Total: 707 evaluation units corresponding to 572 nonduplicate fitted-model
  units after duplicate reference fits and post-hoc-only copies are counted
  once.
- Random seeds: fixed and recorded by the scripts and aggregate outputs.
- Public tabular data: fixed processed arrays with structural metadata.
- Public outputs: aggregate CSV/JSON records and generated figures.
- Excluded: manuscript files, internal audit/state records, raw execution logs,
  caches, and raw CIFAR-10 files.

The saved aggregate outputs support direct inspection of every reported table
and figure. A from-scratch recomputation of statistics that depend on per-run
arrays requires rerunning the corresponding experiment script.

Preparation metadata: 2026-07-27 00:05 +03:00; Tool: Codex; Model: GPT-5;
Operation ID: `g11-github-journal-closure-20260727`.
