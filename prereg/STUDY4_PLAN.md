# Study 4 analysis plan: documented concealment and reconciliation with earlier pyramid studies

Written 9 December 2026 (UTC), after Studies 1–3 and a literature check, and before any Study 4
analysis. Frozen under git tag `study4-plan` with an OpenTimestamps proof.

## Why this study

The literature check found that earlier work already shows that reported injuries at a mine predict later
fatal events in MSHA data:
- Yorio and Moore (2018), *Risk Analysis*;
- Moore et al. (2020), *Mining, Metallurgy & Exploration*;
- Yorio et al. (2020), *Journal of Safety Research*. This study also reports a positive association for
  near misses.

The same literature documents real under-reporting in mining (GAO 1987; Almberg et al., 2018, *AJIM*; DOL
OIG 2014). Morantz (2013, *ILR Review*) argues that nonunion mines report fewer minor injuries yet have more
fatalities. Our Studies 2–3 measured reporting only *indirectly*, as a deficit against exposure. A
reviewer can rightly say that this cannot separate concealment from safety.

MSHA cites mines under 30 CFR 50.20 when they fail to report (or file late) an accident, injury or illness
on Form 7000-1. A 50.20 citation is therefore a **documented**, inspector-verified marker of reporting
failure, observable for every mine and quarter. Study 4 uses it.

## What the authors already knew (disclosure)

- All Study 1–3 results, including:
  - minor-injury excess predicts serious injury (deficit OR ≈ 0.82 per SD);
  - the no-injury-accident *excess index* was near null (0.99, 1.03, 0.91);
  - the excess–risk association was larger in small mines.
- The count of Part 50 citations in the raw file (about 60,000 in total; 50.30 employment reports are the
  most common) and the format of `PART_SECTION`.
- **Not known:** any association involving Part 50 citations, the raw (non-exposure-adjusted) near-miss or
  minor-injury count, or any interaction.

## Data, population, split

These are the same as Studies 2–3:
- **Population:** mine-quarters with ≥10,000 hours in *t*−7..*t*.
- **Split:**
  - discovery = discovery mines, training period;
  - confirmation set 1 = confirmation mines, training period;
  - confirmation set 2 = all mines, holdout period (origins 2023Q3–2024Q4).
- **Violations data:** the training file plus the holdout file, de-duplicated on `VIOLATION_NO`.

## Measures

- **P50:** indicator of at least one citation in *t*−7..*t* whose `PART_SECTION` begins with `50.20`
  (failure or lateness in reporting an accident, injury or illness). This is the primary and only
  confirmatory definition.
- **P50_any:** citations in sections 50.10, 50.11, 50.12 or 50.20 (exploratory only).
- **X_TOT:** total minor-injury excess, as in Study 3.
- **NI_raw** and **MI_raw:** log(1 + count) of no-injury accidents (degree 00) and of minor injuries
  (degrees 03–06) in *t*−7..*t*, standardised by their discovery mean and SD.

Every model uses the following:
- **Logistic covariates:** Study 2 exposure and structure terms (log hours, log employees and their
  squares, commodity, mine type, canvass, state, year) and prior serious injury, unless stated otherwise.
- **Standard errors:** clustered by mine.
- **Event-free dummies:** dropped (Study 2 log, item 1).
- **Full enforcement adjustment (ENF):** log(1 + x) of inspections, inspection hours, violations, S&S
  citations, orders, 104(b), 104(d) and 107(a) actions, and no-injury accidents.

## Hypotheses

- **H9 (documented concealment).** In the fully adjusted model (exposure, structure, prior serious,
  ENF), the OR for P50 is not 1 (two-sided). The concealment theory predicts OR > 1.
- **H10 (does verified concealment change what counts mean?).** In the model with X_TOT, P50, X_TOT × P50
  and the H9 covariates, the interaction is not 0 (two-sided). The concealment theory predicts a negative
  interaction: among mines documented as failing to report, a shortfall of minor injuries should be
  *more* dangerous, so the excess slope should be lower.
- **H11 (reconciling with earlier pyramid studies).**
  - H11a: in a model with structure, state, year and prior serious injury but **without** exposure terms,
    the OR per SD of NI_raw is > 1.
  - H11b (descriptive contrast): after adding the exposure terms, the OR per SD of NI_raw is closer to 1
    than in H11a, and its 95% CI includes 1.
  - H11c: with exposure terms, the OR per SD of MI_raw is > 1.

**Confirmed** means p < 0.05 in the same direction in both confirmation sets. H11b is reported as
met or not met in each set. Holm correction is applied across H9, H10, H11a and H11c within each set.

## Exploratory (labelled in the paper)

- The X_TOT OR within mines with P50 = 1 and within mines with P50 = 0.
- H9 using P50_any.
- The share of mine-quarters with P50 = 1, by mine-size tercile.

## What discovery may change before `study4-frozen`

Discovery may change only convergence handling. Any change is logged in `prereg/STUDY4_DISCOVERY_LOG.md`.
