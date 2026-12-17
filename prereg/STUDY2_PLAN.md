# Study 2 analysis plan: the minor-injury reporting deficit as a marker of serious-injury risk

Written 9 December 2026 (UTC), before any Study 2 outcome analysis, and frozen under git tag
`study2-plan` with an OpenTimestamps proof.

## What the authors already knew when writing this plan (disclosure)

From Study 1 (same data), the authors knew that:
- the number of narratives and the injury counts are positively associated with later serious injury,
  mostly through exposure;
- adding four report-volume features to an exposure-only LightGBM changed practice-year AUPRC by −0.0016
  (95% CI −0.018 to 0.011), in the primary population (≥3 narratives).

The authors had **not** estimated any association between serious-injury risk and reporting
*relative to expectation* (a deficit), in any population, and had not looked at the all-mines
population used here.

## Question

At a fixed level of exposure and mine type, do mines that report **fewer minor injuries than expected**
have a **higher** risk of a fatality or permanent disability in the following 6–12 months?

**Rationale.** A serious injury is hard to leave unreported; a minor one is not. So a shortfall of minor
reports relative to exposure can reflect under-reporting, poor safety management or a reporting climate
that hides hazards. A mine with a true hazard excess produces both more minor and more serious injuries,
which would push the association the other way. The direction is therefore an open empirical question.
We predict OR > 1 for the deficit (under-reporting dominates) and test two-sided.

## Data, unit and timing

These are the same panel and timing as Study 1 (`data/processed/panel.parquet`, training period
origins 2001Q4–2022Q4):
- predictor window *t*−7..*t*;
- gap quarter *t*+1;
- outcome window *t*+2..*t*+4;
- outcome `Y` is ≥1 report with degree 01 or 02.

The 2024–2025 holdout is not used (it was spent in Study 1).

**Population:** all training mine-quarters with at least 10,000 hours worked in *t*−7..*t*. There is no
restriction on narratives.

## Discovery / confirmation split (fixed here)

Mines are split 50/50 at the **mine level**: confirmation = SHA-256(`"study2" + MINE_ID`) mod 2 == 1.
Every analysis is developed on discovery mines only. The confirmation mines are analysed **once**, with
the specification frozen under git tag `study2-frozen` after discovery.

## Measures

- **Minor injuries** M: documents with degree of injury 03, 04, 05 or 06 in *t*−7..*t*
  (`B_deg0304_w8 + B_deg0506_w8`).
- **Expected minor injuries** E: a Poisson GLM of M on:
  - log hours (*t*−7..*t*), log mean employees and their squares;
  - commodity (coal or metal/nonmetal), current mine type, primary canvass;
  - state;
  - calendar year.

  It is fitted on **discovery** mines only and then applied to all mines.
- **Reporting deficit index** RDI = log((E + 0.5) / (M + 0.5)). Positive values mean fewer minor
  injuries than expected. It is standardised by the discovery mean and SD.

## Hypotheses (confirmation mines)

- **H1 (primary).** In a logistic regression of `Y` on standardised RDI, adjusted for the same exposure
  and structure covariates as E plus an indicator of any serious injury in *t*−7..*t*, the odds ratio
  for RDI is greater than 1. Two-sided p < 0.05 with mine-clustered standard errors.
- **H2 (dose-response).** Across RDI quintiles (discovery cut points), the risk of `Y` rises
  monotonically from the quintile with the most minor reports relative to expectation (Q1) to the one
  with the fewest (Q5). Test: trend across quintile scores in the H1 model, p < 0.05, and Q5 vs Q1 OR > 1.
- **H3 (beyond enforcement).** H1 holds after further adjustment for enforcement history: log(1+x) of
  inspections, inspection hours, violations, S&S citations, orders, 104(b), 104(d), 107(a) and penalties
  over *t*−7..*t*, plus prior non-injury accidents (degree 00).
- **H4 (predictive value, secondary).** Adding RDI to a LightGBM model with the full Study 1 baseline B
  raises AUPRC under forward-chaining validation for 2019–2022 within confirmation mines. We report the
  pooled ΔAUPRC with a mine-clustered bootstrap CI. This is reported whatever the result; we expect it to
  be small.

Holm correction across H2–H4.

## Pre-specified robustness (confirmation, descriptive)

1. Coal and metal/nonmetal separately.
2. A deficit of no-injury accidents (degree 00) in place of minor injuries ("near-miss deficit").
3. Fatalities only as the outcome.
4. A threshold of 50,000 hours instead of 10,000.
5. Exclude mine-quarters with zero minor injuries (so the deficit is not just "reports nothing").

## What discovery may change before the freeze

Discovery may change only the following, each recorded in `prereg/STUDY2_DISCOVERY_LOG.md`:
1. The functional form of exposure terms in E (e.g., splines instead of squares).
2. The +0.5 continuity constant.
3. Handling of convergence problems.

It may **not** change the outcome, population, split, direction or hypotheses.

## Reporting

All four hypotheses and all five robustness checks are reported, whatever their results. If H1 fails,
the paper reports a null.
