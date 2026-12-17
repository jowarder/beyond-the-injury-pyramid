# Beyond the Injury Pyramid: replication package

**Paper.** *Beyond the Injury Pyramid: Evaluating Leading Indicators of Fatal and Disabling Mine Injuries Using 25 Years of U.S. Federal Records.* Rafiul Azim Jowarder and James Curry, Department of Industrial and Systems Engineering, Lamar University. Submitted to *Safety Science* (December 2026).

**What the paper does.** Using public U.S. Mine Safety and Health Administration (MSHA) records, 2000–2025, it tests whether common leading indicators (exposure-adjusted minor-injury counts, reporting-completeness proxies, no-injury accidents, and incident-narrative text features) carry information about fatal or permanently disabling injury 6–12 months later, beyond exposure and reporting activity. It introduces a borrowed-text negative control with a planted-signal positive control, replicates that control on U.S. rail (FRA) accident reports, and ends with one untouched 2026 forecasting check.

This folder holds the final manuscript, every result file cited in the paper (Supplement Section S8), the code that produced them, the time-stamped plans, and a hash manifest of the data. Folder names match the paths cited in Supplement S8, so `forecasting_benchmarks/untouched/FROZEN_SPEC.json` in the paper is `forecasting_benchmarks/untouched/FROZEN_SPEC.json` here.

## Folder map

| Folder | Contents | Paper sections |
|---|---|---|
| `submission/` | The two files uploaded to the journal: `manuscript_final.docx`, `supplement_final.docx` | — |
| `figures/` | Final figures, named by figure number (PNG; PDF where available) | Figures 1–4, S1–S4 |
| `code/` | Main pipeline: download and lock, panel build, text features, Study 1 analysis, Studies 2–4, figures. See `code/README.md` | 2, 3.1, 3.2; S1–S6 |
| `results/` | Result files and run logs from `code/` (Study 1–4 JSONs, audit, mechanisms, LLM check) | 3.1, 3.2; S2–S6 |
| `prereg/` | Time-stamped plans (Stage 1, Studies 2–4), deviations log, discovery logs, freeze manifests and OpenTimestamps proofs (`*.ots`) | 2.3; S1, S7 |
| `docs/` | Design audit note, redesign note, full study design | S5, S7 |
| `forecasting_benchmarks/` | Point-in-time features, benchmark rankings, leakage versions, seed check, untouched 2026 check (code, results, `FROZEN_SPEC.json`, frozen predictions) | Table 2, 2C, Fig. 3; S9, S12 |
| `nonoverlapping_windows/` | Non-overlapping prediction windows and unique-event metrics | 3.2; Tables S6a–S6d |
| `expected_count_and_borrowed_text/` | Expectation-model sensitivity and calibration; borrowed-text draws and positive control | 3.1, 3.2, Fig. 4; S10, S11 |
| `covariate_attenuation/` | Stepwise covariate-attenuation ladder | Table 3; S13 |
| `cross_domain/` | FRA rail replication of the borrowed-text control (code, results, raw FRA download) | 4.1; S14 |
| `data/` | Data README, SHA-256 manifest of every input file, MSHA field definitions, data-access log | 2.1 |
| `CITATION_AUDIT.md` | Check of every reference in the manuscript | — |

## How to reproduce

1. **Get the data.** Download the seven MSHA zip files listed in `data/README.md`. MSHA updates these files, so a fresh download will not match the 8 December 2026 snapshot byte for byte. Compare against `data/DATA_MANIFEST_SHA256.csv`; for an exact match, ask the authors for the snapshot.
2. **Set up Python 3**: `pip install -r code/requirements.txt`. The narrative steps also need a spaCy English model, the sentence-transformer models named in `code/05_embeddings.py`, and, for the language-model check only, local Ollama models listed in `results/model_manifest.json`.
3. **Run the main pipeline** in the order given in `code/README.md`. It writes to `data/processed/` and `results/`.
4. **Run the supplementary-analysis modules** (`forecasting_benchmarks`, `nonoverlapping_windows`, `expected_count_and_borrowed_text`, `covariate_attenuation`, `cross_domain`). These scripts were run in a separate analysis environment and contain absolute paths at the top of each file. `code/README.md` gives the path each one expects and the order to run them.
5. **Check the untouched 2026 check without rerunning anything:**
   ```
   sha256sum forecasting_benchmarks/untouched/FROZEN_SPEC.json
   # expected: 6c0f1f79c2de4d4cddf4e6c732d45d2de40f4769d0008d323221584ac2eab113
   sha256sum forecasting_benchmarks/untouched/predictions_strict.csv forecasting_benchmarks/untouched/predictions_orig.csv
   # expected: the digests under "files" in FROZEN_SPEC.json
   ```
6. **Check the plan time-stamps:** each `prereg/FREEZE_*.sha256` lists the SHA-256 of the plan and code files at the time the plan was fixed, and its `.ots` file is the OpenTimestamps proof (`ots verify prereg/FREEZE_STUDY2_PLAN.sha256.ots`). The files here have Windows line endings; the manifests hash the LF versions, so convert first (for example `tr -d '\r' < code/20_study2.py | sha256sum`). The git history with the plan tags is available from the authors on request.

Every number in the paper can be traced to a file here through the table in Supplement Section S8.

## Data source and license

- **MSHA Open Government Data**, https://arlweb.msha.gov/OpenGovernmentData/DataSets/ (accidents, violations, inspections, mines, quarterly employment and production, 107(a) orders, controller/operator history). Downloaded 8 December 2026. U.S. federal government data, public domain.
- **FRA Rail Equipment Accident/Incident Data (Form 6180.54)**, data.transportation.gov dataset `85tf-25kj`. Downloaded 17 December 2026. U.S. federal government data, public domain.
- **Code and results:** license to be chosen by the authors before public release.

## Contact

Rafiul Azim Jowarder (corresponding author), rjowarder@lamar.edu
James Curry, james.curry@lamar.edu
Department of Industrial and Systems Engineering, Lamar University, Beaumont, Texas, USA
