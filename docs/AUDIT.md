# Post hoc analyses after the confirmatory run (8 December 2026)

Everything here was designed **after** the confirmatory holdout result (H1 null) was seen, in response to
the first author's request to reframe the paper and to an internal critique of the first draft.
None of it is confirmatory, and the paper labels it as exploratory.

| Script | What | Data |
|---|---|---|
| code/02_build_panel.py | Added two exploratory outcomes: Y_nogap (serious injury in t+1..t+3), Y_concurrent (t-3..t). All confirmatory columns verified identical (copy kept as data/processed/panel_confirmatory.parquet). | all |
| code/15_design_audit.py | Design audit: baseline (none / exposure / full) × timing (gap / no gap / concurrent) × split (temporal / random) × text (T / C), each with borrowed (donor) text, 3 draws; B family ablation. Fixed LightGBM configuration (the frozen B+T one). | practice years 2019-2022 (training data) |
| code/15_design_audit.py --holdout | Same ladder on the 2024-2025 holdout. Exploratory; random-split cells are not meaningful there and are not reported. | holdout |
| code/16_mechanisms.py | Seed variance (10 seeds), within-mine ICC of features, in-sample vs out-of-sample fit, text-only score and its correlates, holdout calibration and net benefit (reproduces the confirmatory predictions exactly). | practice years; holdout descriptive |
| code/17_figures_v2.py | Figures 3 and 4. | results only |

Seven references were added after verification against Crossref.
