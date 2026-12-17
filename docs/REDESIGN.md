# Redesign without OSF (8 December 2026)

Rafiul decided not to deposit on OSF and asked for the strongest, most novel paper possible, with all
work done by the assistant. Without a formal registry, credibility has to come from design features a
reader can check. The core question, data, leakage rules, baseline B and text block T are unchanged
(frozen at tag `prereg-stage1`). This file adds safeguards and analyses. All of them are fixed now, on
training data only, and are frozen with the final model under tag `stage2-frozen` before the 2024–2025
holdout is opened.

## What replaces pre-registration

1. **Publicly time-stamped plan.** Git tag `prereg-stage1` plus an OpenTimestamps proof of the plan and
   code hashes, made before any MSHA record was downloaded (`prereg/FREEZE.md`). A second time-stamped
   tag, `stage2-frozen`, fixes the final features, gates, search space and model digests before unlock.
2. **Locked temporal holdout.** Records from 2024-01-01 onward were split off at download. Their hashes
   are committed, and the loader refuses to read them until `data/HOLDOUT_UNLOCKED.txt` is committed
   after `stage2-frozen`. The confirmatory analysis runs once.
3. **Full audit trail.** The git history and `data/ACCESS_LOG.csv` (every data read, with hash and
   commit) are published with the paper.

## Added rigor (all decided before the holdout opens)

| # | Addition | What it guards against | How it is reported |
| --- | --- | --- | --- |
| A1 | **Rolling pseudo-holdouts** for validation years 2019, 2020, 2021 and 2022, each run with the frozen pipeline on training data only | One lucky holdout period | Lift per year beside the locked 2024–25 result |
| A2 | **Specification curve** over pre-declared choices: window 4 vs 8 quarters; gap 1 vs 2 quarters; minimum narratives 1, 3 or 5; shrinkage on/off; learner LightGBM vs penalised logit; primary vs 3 secondary outcomes; all mines, coal only, metal/nonmetal only (288 specifications) | Results that depend on one analyst choice | Curve of Δ AUPRC with intervals; share of specifications with Δ > 0; joint permutation test (Simonsohn, Simmons & Nelson, 2020) |
| A3 | **Negative control: donor text.** Each mine-quarter's text features replaced by those of another mine in the same stratum and quarter (1,000 shuffles; this is H4) | Signal that only tracks sector-time shocks | Null distribution of Δ beside the real Δ |
| A4 | **Negative control: within-mine time permutation.** Text-feature histories permuted across quarters within each mine | Signal that only reflects stable mine identity rather than recent change | Null distribution of Δ |
| A5 | **Negative control: scrambled words.** Narratives with words shuffled within each report before features are computed (keeps length and vocabulary, removes meaning) | "Text" effects that are really length or vocabulary artefacts | Δ for scrambled vs real text |
| A6 | **Negative-control outcome.** Same models predicting reportable non-injury accidents (degree 00 with IMMED_NOTIFY) in a window that ends before the predictor window starts (t−11 to t−8) | Reverse-time leakage; the pipeline should show no "lift" for past events beyond B | Δ should be near 0 |
| A7 | **Head-to-head and combination with Rosen et al. (2026).** Block C alone, T alone, and T + C over B | Novelty relative to the closest prior work | H5 plus a combined model |
| A8 | **Decision value.** Precision and recall in the top 1% and 5% of mine-quarters (an inspection-targeting budget), with decision curves | Statistically significant but useless lift | Table plus decision curve |
| A9 | **Writer-turnover check.** Jensen-Shannon writer-shift proxy added to B | Text drift that is only a change of report writer | Rule fixed in Stage 1, Section 5.5 |

## Novelty statement (softened to match)

The paper does not claim to be "pre-registered on OSF". It is described as a **publicly time-stamped
analysis plan with a locked temporal holdout**. The novelty claim is that this is the first test of
whether routine (non-serious) mine injury narratives add forecasting value **over an enforcement and
injury-history baseline**. The test uses leakage-safe timing, open local models, multiple negative
controls, a specification curve and a head-to-head benchmark against the narrative safety-climate score
of Rosen et al. (2026). A null result is reported with the same weight as a positive one.
