# Study 3 analysis plan: why the "hidden under-reporting" theory fails

Written 9 December 2026 (UTC), after Study 2, before any Study 3 analysis. Frozen under git tag
`study3-plan` with an OpenTimestamps proof.

## What the authors already knew (disclosure)

**From Study 2,** on both halves of the mines:
- the minor-injury reporting deficit (RDI) has OR ≈ 0.81–0.82 per SD for later serious injury, so excess
  minor reporting marks higher risk;
- the no-injury-accident (degree 00) deficit had OR 0.99 (discovery) and 0.96 (confirmation);
- RDI did not raise AUPRC over the full baseline.

**Not known:** none of the quantities below had been estimated: the split of the minor-injury signal by
severity class, the shape of the injury pyramid, within-mine (fixed-effects) associations, and any Study 2
quantity in the 2024 holdout period.

## Idea

Minor injuries differ in how *discretionary* their reporting is:
- **days-away injuries** (degree 03, 04) are hard to hide, because workers miss shifts and claims follow;
- **no-lost-time and restricted-only injuries** (05, 06) and **no-injury accidents** (00) are easy to
  leave unreported.

If excess minor reporting marks *hazard*, the signal should sit in the hard-to-hide class. If it marks
*reporting culture*, it should sit in the discretionary classes. The under-reporting theory predicts a
specific pyramid shape: a mine that hides discretionary events has a high days-away share among its minor
injuries (a "compressed base"), and should be at higher risk.

## Data, population and split

These are the same as Study 2:
- **Panel and timing:** training-period panel, timing as before.
- **Population:** mine-quarters with ≥10,000 hours in *t*−7..*t*.
- **Split:** the same mine-level discovery/confirmation split (SHA-256 of `"study2" + MINE_ID`).
- **Out-of-period set:** holdout-period origins (2023Q3–2024Q4, outcomes 2024–2025) for all mines with
  ≥10,000 hours. Expected-count models are fitted on discovery mines, training period only. For
  holdout-period rows the year term is set to 2022, the last training year.

## Measures

The **excess index** for a count K is X_K = log((K + 0.5) / (E_K + 0.5)), standardised by its discovery
mean and SD. E_K is the expected count from the Study 2 Poisson model (exposure, structure, state, year),
refitted for each count K on discovery mines. Positive values mean more events than expected (excess).
This is the negative of Study 2's deficit.

- X_DA: days-away injuries (`B_deg0304_w8`).
- X_LS: low-severity injuries (`B_deg0506_w8`).
- X_NI: no-injury accidents (`B_deg00_w8`).
- **Days-away share** S = DA / (DA + LS), defined when DA + LS ≥ 3 and standardised by its discovery mean
  and SD.

All logistic models adjust for the Study 2 covariates (exposure, structure, state, year) and prior
serious injury, with mine-clustered standard errors and dummies without events dropped (Study 2 log,
item 1).

## Hypotheses (tested on confirmation mines, training period; and on all mines, holdout period)

- **H5 (hazard, not culture).** In one model with X_DA, X_LS and X_NI:
  - H5a: OR(X_DA) > 1;
  - H5b: OR(X_DA) > OR(X_LS) (one-sided Wald test on the difference of coefficients).
- **H6 (pyramid shape).** Among mine-quarters with DA + LS ≥ 3, adjusting for the total minor-injury
  excess (Study 2 RDI with its sign reversed), OR per SD of the days-away share S ≠ 1 (two-sided). The
  under-reporting theory predicts OR > 1.
- **H7 (within-mine).** A linear probability model of Y with mine fixed effects and quarter-of-sample
  fixed effects (two-way demeaning), with exposure covariates and prior serious injury, gives a positive
  coefficient on the total minor excess (−RDI). Mine-clustered standard errors.
- **H8 (out-of-period replication).** In the 2024 holdout period, the Study 2 H1 model gives an OR per
  SD of RDI below 1.

Each hypothesis is evaluated separately in the two confirmation sets. "Confirmed" means p < 0.05 in the
predicted direction in both. Holm correction is applied across H5a, H5b, H6 and H7 within each set.

## Exploratory (labelled as such in the paper)

- **Targeting complementarity:** among confirmation-mine origins in 2019–2022, the overlap between the
  top 5% by S&S-citation rate per inspection hour (an enforcement-style flag) and the top 5% by minor
  excess, and the serious-injury rate in each cell.
- **Heterogeneity** by mine size tercile and by commodity.

## What discovery may change before the `study3-frozen` tag

Discovery may change only the handling of convergence problems and the ≥3 threshold for S (to ≥5 if
unstable). Every change is logged in `prereg/STUDY3_DISCOVERY_LOG.md`.
