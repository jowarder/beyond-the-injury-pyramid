# Code: what each script does and how to run it end to end

There are two layers of code.

1. **Main pipeline** (`code/`, this folder). Written for the original study repository. Every data read goes through `loader.py`, which hashes the file, logs it to `data/ACCESS_LOG.csv` and refuses holdout files until the unlock is committed in git. Several steps also check that a git tag exists (for example `study2-frozen`) before a confirmation run.
2. **Supplementary-analysis modules** (`forecasting_benchmarks/`, `nonoverlapping_windows/`, `expected_count_and_borrowed_text/`, `covariate_attenuation/`, `cross_domain/`). Written later in a separate analysis environment. They read the main pipeline's outputs and have absolute paths at the top of each file (see "Path settings" below).

## Setting up

```
pip install -r code/requirements.txt
python -m spacy download en_core_web_sm      # model name is recorded in results/rule_primitives.log
```

Several steps check for git tags (`prereg-stage1`, `stage2-frozen`, `study2-frozen` …) and for a committed `data/HOLDOUT_UNLOCKED.txt` before they run. To rerun them, put this folder under git, commit, and create those tags, or remove the tag checks; the original git history with the tags is available from the authors on request.

## Main pipeline, in run order

| Step | Script | What it does | Writes |
|---|---|---|---|
| 1 | `01_download_and_lock.py` | Downloads the seven MSHA zips once, hashes them, converts to parquet, splits records dated 2024-01-01 or later into the locked holdout. Requires tag `prereg-stage1`. | `data/raw/`, `data/holdout_locked/`, `data/MANIFEST.csv` |
| 2 | `02_build_panel.py` | Builds the mine-quarter panel: origins, outcome (serious injury in quarters t+2..t+4), eligibility, 67-feature baseline block B. Run again with `--with-holdout` after the unlock. | `data/processed/panel.parquet` |
| 3 | `03_rule_primitives.py` | Per-narrative rule-based text primitives (R1–R10) with spaCy. | `data/processed/doc_rules.parquet` |
| 4 | `04_llm_extract.py` | Language-model fact extraction with local Ollama models (used only for the 200-report measurement check). Uses `prompts.py`. | `results/llm_raw/` |
| 5 | `05_embeddings.py` | Sentence embeddings of every eligible narrative. | `data/processed/emb_*.npy` |
| 6 | `05c_rosen_climate.py` | Comparator block C: port of the Rosen et al. (2026) narrative safety-climate score. Needs the DynamicNarrativeClimateToolkit repository (GitHub, dr-rosen-rosen), not included here. | `data/processed/text_C.parquet` |
| 7 | `06_text_window_features.py` | Pools rule primitives into mine-window text features T. | `data/processed/text_R.parquet` |
| 8 | `06b_embedding_window_features.py` | Embedding window features E1–E3. | `data/processed/text_E_minilm.parquet` |
| 9 | `07_model.py` | Training-period model development, B vs B+T. | `results/model_dev_R.json` |
| 10 | `08_pilot_sanity.py` | Pilot check of text features on training data (found deviation 5). | `results/pilot_sanity.*` |
| 11 | `09_validation_sets.py` | Samples narratives for the measurement check. | `results/validation/` |
| 12 | `10_analysis.py pseudo` | Pseudo-holdout years 2019–2022, training data only. | `results/pseudo_holdouts.json` |
| 13 | `12_freeze.py stage2-frozen …` | Freezes the specification under a git tag with an OpenTimestamps proof. | `prereg/FREEZE_*.sha256(.ots)` |
| 14 | `11_holdout_features.py` | After the unlock, adds holdout narratives to the feature files. | `data/processed/` |
| 15 | `10_analysis.py holdout` | The single Study 1 holdout run (H1–H5, specification curve). | `results/holdout_results.json` |
| 16 | `13_llm_substudy.py` | Agreement between three local language models on 200 reports. | `results/llm_substudy.json` |
| 17 | `15_design_audit.py`, `16_mechanisms.py`, `18_round2.py` | Exploratory audit of narrative features (Supplement S5). | `results/design_audit*.json`, `mechanisms.json`, `round2.json` |
| 18 | `20_study2.py discovery` → `12_freeze.py` → `20_study2.py confirmation` | Study 2, minor-injury excess and deficit. | `results/study2_*.json` |
| 19 | `21_study3.py discovery` → freeze → `confirmation` | Study 3, reporting-noncompliance citations. | `results/study3_*.json` |
| 20 | `23_study4.py discovery` → freeze → `confirmation` | Study 4, no-injury accidents and documented concealment. | `results/study4_*.json` |
| 21 | `25_figures.py`, `27_figures_polish.py` | Figure 1 (`fig6_quintiles`), Figure S1 (`fig5_forest`), Figure S2 (`fig3_dissolution_ladder`). | figures |
| 22 | `28_figures_final.py <study4_dir> <critical_fixes_dir> <out_dir>` | Final Figures 2 and 3 (PNG and PDF). Run after `forecasting_benchmarks`. | `figures/` |

`loader.py` (logged data access), `progress.py` (progress file) and `prompts.py` (language-model prompts) are helpers. `tests/` holds unit tests for the panel and text-window code (`pytest code/tests`).

## Supplementary-analysis modules, in run order

All of these read `data/processed/panel.parquet`, `text_R.parquet`, `text_E_minilm.parquet`, `text_C.parquet` and `results/holdout_results.json` from the main pipeline.

**1. `forecasting_benchmarks/` (point-in-time features, benchmarks, untouched 2026 check).**
- `audit1.py` … `audit4.py`: checks of receipt-date decoding and late-arriving records that motivated the point-in-time rebuild.
- `build_pit.py`: rebuilds block B in three versions (`orig` = 2026 snapshot, `strict` = known by end of quarter t, `buffer` = by end of t+1). Writes `base.parquet` and `B_<version>.parquet` to the work folder. Run it a second time with the environment variable `EXT=1` to add the 2025Q3 origins for the untouched check: that run writes their outcomes to a separate sealed file and blanks them in `base.parquet`.
- `evalcore.py`: shared model, metric and bootstrap code (same search space and seed as `code/10_analysis.py`).
- `run_eval.py <version> [n_boot]`: benchmark rankings and LightGBM B / B+T for one version (`orig`, `strict`, `buffer`, `immutable`). Writes `res_<version>.json`.
- `seeds.py`: 10-seed refit to show run-to-run noise. Writes `seeds.json`.
- `untouched.py freeze` then `untouched.py score`: the untouched 2026 check (Supplement S12). `freeze` reads no outcome; `score` refuses to run unless the prediction hashes match `FROZEN_SPEC.json`.
- `export_preds.py`, `make_outputs.py`: prediction export, `TABLES.md`, `table_*.csv`, benchmark figures.

**2. `nonoverlapping_windows/`.** `issue4_run.py PRED_PARQUET ACCIDENTS_PARQUET OUT_DIR`, then `issue4_diffs.py` and `issue4_report.py RESULTS_DIR code/labels.json`. Input is the holdout prediction file from `forecasting_benchmarks/export_preds.py` (strict and orig).

**3. `expected_count_and_borrowed_text/`.** `s1.py` (13 expectation models) and `fix_s1.py`, `calib.py` (calibration), `make_outputs.py` (Tables S7–S9, Figure S3); `t_repro.py` (reproduces the paper's B vs B+T), `bt.py 500` (500 borrowed-text draws, uses `donors.py`), `r6.py`/`r6_check.py` (re-implementation of the frozen R6 feature, checked identical), `pc.py` (planted-phrase positive control), `bt_report.py` (Figure 4). `common.py` and `fastglm.py` are helpers.

**4. `covariate_attenuation/`.** `ladder.py <orig|strict> [ladder|confirmation]`, then `make_outputs.py`. Reads `base.parquet` and `B_<version>.parquet` from `forecasting_benchmarks`.

**5. `cross_domain/`.** `build.py RAW_CSV WORK_DIR` → `run_bt.py WORK_DIR 500` → `run_pc.py WORK_DIR` → `run_textonly.py WORK_DIR` → `make_outputs.py WORK_DIR OUT_DIR`. Input is `cross_domain/data/fra_85tf-25kj_2008_2026.csv` (included).

## Path settings in the supplementary-analysis modules

These scripts were left exactly as run, because `FROZEN_SPEC.json` records the SHA-256 of `untouched.py`, `evalcore.py` and `build_pit.py`, and editing them would break that check. Before rerunning, point these constants at your own folders:

| Constant in the scripts | Meaning |
|---|---|
| `/mnt/user-data/uploads/08Dec2026_research_paper/` (`R`, `D`, `U`) | Root of the main study repository (this folder with `data/` filled) |
| `/mnt/project-files/` (`P`) | Folder holding the MSHA `*_holdout.parquet` files and `mines.parquet` |
| `/tmp/w/` (`W`), `/tmp/w/ext/`, `/tmp/w/sealed/` | Work folder for `base.parquet`, `B_*.parquet`, tuned configs and the sealed 2026 outcomes |
| `/mnt/project-files/revision_v5/<module>/` (`O`, `OUT`) | Output folder of each module (this package's module folder) |
| `/home/user/yorio/` | Output folder for `covariate_attenuation` |

