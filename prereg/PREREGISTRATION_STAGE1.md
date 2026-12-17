# Pre-registration (Stage 1)

**Title.** Words before harm: do the narratives of routine mine injury reports forecast serious injuries
beyond the enforcement and injury record? A pre-registered, open-model test on U.S. MSHA data.

**Authors.** Rafiul [surname], Department of Industrial and Systems Engineering, Lamar University;
James Curry, Lamar University. *(Author list to be confirmed by the authors before deposit.)*

**Template.** OSF Preregistration, secondary data analysis. Version 1.0, 8 December 2026.

**How this version is frozen.** This document, its lexicons (Appendix A), its extraction prompt and five
paraphrases (Appendix B) and the code in `code/` were frozen before any MSHA record was downloaded, by
the annotated git tag `prereg-stage1` in the project repository. The SHA-256 of this file at the tag is
listed in `prereg/FREEZE.md` and was time-stamped with OpenTimestamps (a public, free time-stamping
service that records only the hash). The OSF deposit of this same file is pending; when it is made, the
OSF record will cite the tag and hash, and any difference will be listed as a deviation.

**Status at drafting.** No MSHA accident, injury, inspection, violation or employment *records* have
been downloaded or analysed by the authors for this project. Only MSHA's public field definition files
(metadata, no records) were read to fix variable names. See Section 6.

---

## 1. Study information

### 1.1 Research question

Do the words in a mine's routine, non-serious injury reports forecast its next serious injury 6 to 12
months ahead better than its exposure, injury, near-miss, inspection and violation record alone?

### 1.2 Background and novelty

Structured MSHA records already forecast serious injury at specific mines. Infraction histories
forecast serious injury in the next 12 months (Gernand, 2014, 2016), and near misses and lagging
injuries predict later fatal events (Yorio et al., 2020). Text studies on MSHA narratives classify the
report they came from (Ganguli et al., 2021; Pothina & Ganguli, 2022, 2023; Yedla et al., 2020), and
much of their apparent accuracy reflects outcome information in the report (Kahraman, 2026).

Rosen, Kilcullen and Zhu (2026) recently showed that a narrative-derived safety-climate score is
associated with later outcomes at U.S. coal mines. Their baseline held only exposure, time trend and
seasonality, their predictor text included serious reports, and the study was not pre-registered.
Their mining severe-injury estimate was null (rate ratio 0.94, 95% CI 0.87 to 1.02).

This study asks the question that remains open: does report language add forecasting value
**incrementally over the enforcement and injury record that already predicts serious injury**, using
only non-serious reports as predictor text and a locked holdout period?

### 1.3 Hypotheses

**Confirmatory (one test).**

- **H1.** On the locked holdout, model **B+T** (baseline plus the pre-specified text block) has a higher
  area under the precision-recall curve (AUPRC) for the primary outcome than model **B** (baseline only).

**Secondary (one family, Holm-corrected, reported without claim of confirmation).**

- **H2. Drift beyond level.** Adding drift features (T-drift) to level features (T-level), on top of B,
  raises holdout AUPRC.
- **H3. Feature family.** Among the rule-based (R), embedding (E) and LLM-fact (F) families, at least one
  family's removal from B+T lowers holdout AUPRC (block ablation). The family with the largest loss is
  reported descriptively.
- **H4. Mine specificity.** The H1 lift is larger than the lift obtained when narratives are shuffled
  across mines within the same state, coal or metal/nonmetal sector and calendar quarter.
- **H5. Beyond narrative climate.** B+C+T has higher holdout AUPRC than B+C, where C is a replication
  of the Rosen et al. (2026) narrative safety-climate score computed on the same non-serious narratives.

---

## 2. Design plan

### 2.1 Study type

Observational, prospective prediction on existing public administrative data, with a
temporally separated, locked holdout. No manipulation, no human participants, no human raters.

### 2.2 Blinding

The holdout is locked by construction (Section 6.3). Analysts develop features, prompts and models on
training-period data only.

### 2.3 Unit of analysis

A **forecast origin** is mine *m* at the end of calendar quarter *t*. One row per eligible mine-quarter.

### 2.4 Timeline of one forecast

| Window | Quarters | Contents |
| --- | --- | --- |
| Predictor window | *t*−7 to *t* (8 quarters) | Non-serious narratives and the structured baseline |
| Gap | *t*+1 | Not used. Absorbs filing lags (Form 7000-1 is due within 10 working days) and late edits |
| Outcome window | *t*+2 to *t*+4 | Serious documents only (6 to 12 months ahead) |

---

## 3. Sampling plan (existing data)

### 3.1 Data source

All data come from MSHA's public Open Government Data files
([index](https://arlweb.msha.gov/OpenGovernmentData/OGIMSHA.asp)), downloaded once by
`code/01_download_and_lock.py`, hashed with SHA-256 and frozen as one vintage:

| File | Role | Key fields (from MSHA definition files, read 8 Dec 2026) |
| --- | --- | --- |
| Accidents (Form 7000-1, from 1 Jan 2000) | Predictor text, injury history, outcome | MINE_ID, DOCUMENT_NO, ACCIDENT_DT, DEGREE_INJURY_CD, NO_INJURIES, CONTRACTOR_ID, OPERATOR_ID, CONTROLLER_ID, SUBUNIT_CD, CLASSIFICATION_CD, ACCIDENT_TYPE_CD, IMMED_NOTIFY_CD, EQUIP_MODEL_NO, NARRATIVE (max 384 characters), COAL_METAL_IND |
| Mines Production Quarterly | Exposure and eligibility | MINE_ID, CAL_YR, CAL_QTR, SUBUNIT_CD, HOURS_WORKED, AVG_EMPLOYEE_CNT, COAL_PRODUCTION |
| Inspections | Baseline | EVENT_NO, MINE_ID, INSPECTION_BEGIN_DT, INSPECTION_END_DT, ACTIVITY_CODE, TOTAL_ON_SITE_HOURS |
| Violations | Baseline | MINE_ID, VIOLATION_ISSUE_DT, SIG_SUB, NEGLIGENCE, LIKELIHOOD, CIT_ORD_SAFE, SECTION_OF_ACT, PROPOSED_PENALTY, CONTRACTOR_ID |
| 107(a) Orders Issued | Baseline | MINE ID, VIOLATION DATE ISSUED |
| Mines | Strata | MINE_ID, COAL_METAL_IND, CURRENT_MINE_TYPE, STATE, PRIMARY_CANVASS, PRIMARY_SIC_CD |
| Controller/Operator History | Ownership change | MINE_ID, OPERATOR_ID, OPERATOR_START_DT, CONTROLLER_ID, CONTROLLER_START_DT |

**Correction to the earlier design.** The Contractor Production Quarterly file is keyed by contractor,
not by mine, so contractor hours cannot be assigned to a mine. Contractor exposure therefore enters
only as the count of contractor-involved reports at the mine (CONTRACTOR_ID not null).

### 3.2 Periods

| Period | Forecast origins *t* | Outcome quarters | Use |
| --- | --- | --- | --- |
| Training | 2001Q4 to 2022Q4 | up to 2023Q4 | Feature development, gates, tuning |
| Buffer (excluded) | 2023Q1 to 2023Q2 | straddle 1 Jan 2024 | Never used, so no training outcome falls in the holdout |
| **Locked holdout** | **2023Q3 to 2024Q4** | **2024Q1 to 2025Q4** | One confirmatory run |

Origins before 2001Q4 lack a full 8-quarter predictor window and are dropped.

### 3.3 Eligibility (uses predictor data only)

- **Primary population:** mine-quarters with HOURS_WORKED > 0 in quarter *t* and at least 3 eligible
  narratives in the predictor window.
- **Secondary population:** every mine-quarter with HOURS_WORKED > 0 in *t*. Text features are set to 0
  and a "no recent text" indicator is added. Reported as a sensitivity analysis on coverage.

The share of all holdout serious events that fall inside the primary population is reported.

### 3.4 Sample size and power

The sample is every eligible mine-quarter in the files. Before unlocking, a simulation on training
data estimates the smallest relative AUPRC lift detectable with 80% power at the expected holdout event
count. If it exceeds 25%, the holdout widens to origins 2023Q3 to 2025Q1, and the change is logged in
git and in the Stage 2 amendment before unlocking.

### 3.5 Stopping rule

Not applicable. The confirmatory analysis runs once, on the full holdout.

---

## 4. Variables

### 4.1 Outcome

**Primary.** Y(m, t) = 1 if mine *m* has at least one Form 7000-1 document with DEGREE_INJURY_CD = 01
(fatality) or 02 (permanent total or partial disability) and ACCIDENT_DT in quarters *t*+2 to *t*+4.
Contractor injuries under the mine's MINE_ID count.

**Secondary outcomes** (sensitivity, not confirmatory):

1. Fatality only (DEGREE_INJURY_CD = 01). Immune to late reclassification to 02.
2. Cluster: 2 or more serious documents on different dates in *t*+1 to *t*+4.
3. Any immediately reportable accident (IMMED_NOTIFY_CD 01 to 12) in *t*+2 to *t*+4.

### 4.2 Predictor text (leakage rules)

1. **Non-serious documents only.** Predictor narratives come from DEGREE_INJURY_CD 00 (accident only),
   03, 04, 05, 06 and 10. Codes 01, 02 and 07 to 09 never enter predictor text.
2. **Same-event siblings removed.** Any document sharing MINE_ID and ACCIDENT_DT with a serious
   document is excluded from predictor text.
3. **Strict time order.** Documents are filtered on ACCIDENT_DT at or before the end of quarter *t*.
4. **Duplicates.** Exact duplicate narratives within a mine and date are counted once.

### 4.3 Baseline block B

Computed on two windows, *t*−7 to *t* and *t*−3 to *t*:

| Group | Variables |
| --- | --- |
| Exposure and mine type | log operator hours; average employees; coal or metal/nonmetal; mine type; commodity group (PRIMARY_CANVASS); subunit mix (share of hours by SUBUNIT_CD); state; mine age proxy (quarters since first positive hours, from 2000); calendar year |
| Injury and near-miss history | counts by degree group (00; 03 and 04; 05 and 06; 10); non-fatal injury rate per 200,000 hours; count of serious documents; quarters since the last serious document (capped at 32); count of contractor-involved documents |
| Enforcement | inspections; inspection on-site hours; violations; violations per inspection; S&S count and rate; high or reckless negligence count; orders (CIT_ORD_SAFE = Order); 104(b) and 104(d) actions (SECTION_OF_ACT); 107(a) orders; log total proposed penalty |
| Ownership | operator change and controller change indicators in *t*−7 to *t* |
| Text volume | number of eligible narratives; mean narrative length in characters |

DAYS_LOST and DAYS_RESTRICT are **not** in the primary baseline. They are completed after the case
closes (Kahraman, 2026), so they are not known at the forecast origin. They enter a sensitivity model.

### 4.4 Text block T

Every feature is computed on narratives pooled within a mine-window, never averaged over single
documents, because narratives hold at most 384 characters. Each feature has a **level** form (full
8-quarter window) and a **drift** form (quarters *t*−3 to *t* minus *t*−7 to *t*−4). Rates and
prevalences are shrunk toward the coal/metal-by-subunit mean with an empirical-Bayes beta-binomial or
gamma-Poisson prior fitted on training origins only. No drift feature is computed when either
half-window has fewer than 2 narratives; it is set to 0 with an indicator.

Every text feature is standardized within calendar quarter across all mines, so a national shift
(for example a form or database change) moves every mine equally.

**Rule-based (spaCy, frozen version; regex):**

| ID | Feature | Definition |
| --- | --- | --- |
| R1 | Hedging | Hedge-lexicon matches per 100 tokens (frozen list in Appendix A) |
| R2 | Specificity | Mean of three z-scores: numeric tokens per 100 tokens; spaCy QUANTITY, CARDINAL, TIME and DATE entities per 100 tokens; equipment or model-number regex matches per narrative |
| R3 | Passive share | Clauses with an nsubjpass or auxpass dependency over all finite clauses |
| R4 | Agency | Share of narratives whose root verb has an explicit human subject (pronoun or frozen role-noun list) |
| R5 | Causal connectives | Frozen list matches per 100 tokens |
| R6 | Normalization markers | Frozen list matches per 100 tokens |
| R7 | Lexical diversity | MTLD on pooled text (McCarthy & Jarvis, 2010) |
| R8 | Readability | Flesch-Kincaid grade on pooled text |
| R9 | Templating | Share of narratives with MinHash Jaccard ≥ 0.8 to another narrative from the same mine in the window |
| R10 | Length | Mean characters per narrative (shallow control) |

**Embedding (bge-large-en-v1.5; robustness model Qwen3-Embedding-0.6B):**

| ID | Feature | Definition |
| --- | --- | --- |
| E1 | Excess centroid drift | Cosine distance between the two half-window centroids minus its mean under 200 random relabelings of the same narratives |
| E2 | Dispersion | Mean cosine distance of narratives to their window centroid, corrected for window size the same way |
| E3 | Distance from peers | Cosine distance from the mine's window centroid to the leave-mine-out centroid of the same coal/metal sector, subunit and year |

**LLM-extracted facts (per narrative, pooled as prevalence or mean):**

| ID | Fact | Output |
| --- | --- | --- |
| F1 | Number of distinct contributing causes stated | 0, 1, 2, or 3 or more |
| F2 | Explicit uncertainty about what happened | yes or no |
| F3 | A specific equipment identifier (unit, model or serial number) | yes or no |
| F4 | A corrective or preventive action is stated | yes or no |

### 4.5 Comparator block C (narrative safety climate)

The Rosen et al. (2026) climate score, computed with their public toolkit
(github.com/dr-rosen-rosen/DynamicNarrativeClimateToolkit, commit hash frozen in Stage 2) on the same
non-serious narratives. One specification is fixed in advance: BAAI/bge-m3 embeddings, the toolkit's
default sentiment model and composite rule, all segments, pooled over the 8-quarter predictor window.
If the toolkit cannot run locally without paid services, block C is dropped and H5 is reported as not
tested.

### 4.6 Gates (decided on training data before the holdout opens)

- **Prevalence gate.** Any binary or lexicon feature with prevalence below 1% of training-period
  narratives is dropped before modelling. Drops are reported.
- **Validity gate.** A feature enters T only if it passes the measurement checks in Section 5.6.
  Failures are dropped and reported.
- **No hand-built composite.** The learner sets the weights.

### 4.7 Models and inference settings

| Role | Model (Ollama tag) | Notes |
| --- | --- | --- |
| Primary extractor, all narratives | qwen3.8:27b (Q4_K_M) | Alibaba Qwen |
| Check model 1, 2,000-narrative sample and metamorphic tests | gemma4:31b | Google |
| Check model 2, same | gpt-oss:20b | OpenAI; lowest reasoning level |
| Optional extra check | qwen4:35b-a3b | Same lab as primary; reported separately |

Settings: Ollama (version and model digests recorded in `results/model_manifest.json`), temperature 0,
fixed seed, thinking off where the model allows, JSON output constrained by a schema, one call returns
F1 to F4 for one narrative. The prompt (Appendix B) and five paraphrases are frozen before any
extraction run.

---

## 5. Analysis plan

### 5.1 Learners

- **Primary:** LightGBM gradient-boosted trees. B and B+T receive the same budget: 60 random
  configurations from one frozen search space, selected by mean AUPRC over forward-chaining folds.
- **Robustness:** penalized logistic regression with natural splines on continuous inputs, same folds.
- **Folds:** forward-chaining by validation origin year 2016 to 2022. Each fold trains on origins whose
  outcome windows end before the validation origins begin, with the same one-quarter gap.
- **Calibration:** isotonic, fitted on out-of-fold training predictions only.

### 5.2 Confirmatory test (H1)

- Statistic: Δ = AUPRC(B+T) − AUPRC(B) on the holdout. Relative lift = Δ / AUPRC(B).
- Inference: one-sided p-value from 2,000 mine-clustered bootstrap resamples of the holdout (whole mines
  resampled with all their quarters).
- **Decision rule:** H1 is supported if p < 0.05. The effect is called practically meaningful only if
  the relative lift is 10% or more.
- The holdout base rate and AUPRC / base rate are printed beside every AUPRC.

### 5.3 Secondary hypotheses

H2 to H5 use the same holdout, statistic and bootstrap, with Holm correction across the four tests at
family-wise α = 0.05. They carry no confirmatory claim. H4 uses 1,000 within-stratum shuffles and asks
whether the real Δ exceeds the 95th percentile of shuffled Δ.

### 5.4 Secondary metrics (descriptive)

AUROC; Brier score; calibration slope and intercept; precision and recall in the top 1% and top 5% of
mine-quarters by predicted risk (an inspection-targeting budget); decision-curve net benefit
(Vickers & Elkin, 2006).

### 5.5 Sensitivity and exploratory analyses

| Tier | Analysis |
| --- | --- |
| Sensitivity | Secondary population (all active mines) |
| Sensitivity | Operator-filed text only (CONTRACTOR_ID null) |
| Sensitivity | Writer-shift proxy added to B: Jensen-Shannon distance between function-word distributions of the two half-windows |
| Sensitivity | Origins within 4 quarters after any serious document dropped (post-event enforcement response; Gowrisankaran et al., 2015) |
| Sensitivity | DAYS_LOST and DAYS_RESTRICT added to B |
| Sensitivity | Alternative embedding model; logistic learner; each secondary outcome; coal and metal/nonmetal separately |
| Exploratory | Block ablations (R, E, F alone) and SHAP attributions |
| Exploratory | Event-study plots of feature trajectories from 8 quarters before to 4 after serious documents. Descriptive only, because they condition on the outcome |

**Writer-turnover decision rule.** If the H1 relative lift falls below 10% once the writer-shift proxy
is added, the paper reports that the signal cannot be separated from changes in who writes reports.

### 5.6 Measurement checks (training-period narratives only)

| Check | Sample | Statistic | Pass gate |
| --- | --- | --- | --- |
| V1. Rule-based reproducibility | 2,000 narratives, stratified by year, coal/metal and degree; seed 20261208 | Lexicon and regex: exact equality between two independent implementations. R3, R4: ICC(2,1) between spaCy and Stanza parses | Exact; ICC ≥ 0.90 |
| V2. Cross-model reliability (F1 to F4) | Same 2,000 | Gwet's AC1 and Fleiss' kappa (binary); Krippendorff's ordinal alpha (F1); prevalence and bias indices printed | AC1 ≥ 0.70 and kappa ≥ 0.60, primary against each check model |
| V3. Prompt robustness | Same 2,000 | AC1 across 5 frozen paraphrases; mine-window prevalence correlation; two identical runs must match | AC1 ≥ 0.70; r ≥ 0.85; exact determinism |
| V4. Metamorphic tests | 200 narratives per fact, edited by script | Insert or delete a corrective-action sentence, an equipment ID, a hedge clause, a second cause | Correct flip ≥ 90%; unrelated facts unchanged ≥ 95% |
| V5. Convergent validity | MSHA coded fields | F3 against EQUIP_MODEL_NO present (AUROC); R2 known-groups test on EQUIP_MODEL_NO present | AUROC ≥ 0.75; difference in expected direction, p < 0.01 |
| V6. Embedding stability | All training mine-windows | Spearman correlation of E1 to E3 between the two embedding models | ≥ 0.80 |

The earlier design also listed convergent validity against ASRS and NTSB analyst codes. That check is
**optional** in this MSHA-only scope and is run only if time allows. It is not a gate.

### 5.7 Missing data

Missing structured fields are coded as their own category for categorical variables and as 0 with an
indicator for counts. LLM outputs that fail the JSON schema after 2 retries are set to missing, and the
missing share is reported. Mine-quarters with no production record are not forecast origins.

### 5.8 Deviations

Any change after the Stage 2 amendment goes into a deviations table with its reason. Results under the
original plan are always reported beside the deviation.

---

## 6. Other

### 6.1 Prior exposure to the data

The authors have browsed MSHA's public web pages and, during design, read the public field definition
files (column names and code lists, no records). No MSHA records have been downloaded, modelled or
summarised for this project. The authors have read published studies that report MSHA statistics,
including Rosen et al. (2026), Kahraman (2026) and Yorio et al. (2020).

### 6.2 Two-stage registration

1. **Stage 1 (this document).** Frozen by git tag and public time-stamp before any MSHA record is
   downloaded; deposited on OSF as soon as the authors can do so (Section 1, "How this version is frozen").
2. **Development on training years.** Features, gates, prompts and hyperparameter ranges may be refined
   on training-period data. Training-period outcomes are visible during this stage, and this is stated
   openly.
3. **Stage 2 amendment, before unlocking.** Posts the frozen git commit, the final feature list after
   gates, the search space, model digests and the power simulation.
4. **Single unlock run.** One script produces every confirmatory number. The raw output is posted to
   OSF before writing begins.

### 6.3 Holdout lock and access log

- One script downloads every file once, records SHA-256 hashes in `data/MANIFEST.csv`, and immediately
  moves every record dated 2024-01-01 or later (by ACCIDENT_DT, VIOLATION_ISSUE_DT,
  INSPECTION_BEGIN_DT, CAL_YR, or the order issue date) to `data/holdout_locked/`.
- The original zip files (which also contain holdout rows) are moved into the same folder. The
  SHA-256 of every holdout file is committed in `results/download_lock_summary.json`, so any later
  change to the holdout is detectable.
- The holdout is locked by code and git, not by encryption, because no independent key holder was
  available. The single analysis loader refuses to read `data/holdout_locked/` unless
  `data/HOLDOUT_UNLOCKED.txt` is committed to git, and that file may be committed only after the
  Stage 2 amendment is committed and the OSF deposit is made. Because the full git history and access
  log are published, a premature read would be visible.
- Every data read appends timestamp, file, file hash and git commit to `data/ACCESS_LOG.csv`, which is
  tracked in git. The full git history is published with the paper.

### 6.4 Use of AI assistance

Study design, literature search, code and drafting were assisted by an AI assistant (Claude, Anthropic).
The authors reviewed every step and are responsible for the content. Feature extraction uses only
local open-weight models listed in Section 4.7.

---

## Appendix A. Frozen lexicons (frozen at tag `prereg-stage1`)

- **R1 hedges:** may, might, possibly, possible, apparently, appears, appeared, seems, seemed,
  believed, believes, unclear, unknown, unsure, not sure, likely, unlikely, probably, perhaps,
  suspected, reportedly, allegedly, assumed, presumably, uncertain, could have, may have, might have.
- **R4 role nouns:** employee, ee, emp, miner, operator, foreman, supervisor, mechanic, electrician,
  helper, laborer, driver, contractor, worker, man, crew, victim, iw, injured worker, he, she, they,
  i, we.
- **R5 causal connectives:** because, due to, caused, causing, resulted in, resulting in, as a result,
  led to, therefore, so that, since, owing to.
- **R6 normalization markers:** as usual, routine, routinely, normal, normally, typical, typically,
  regular, regularly, standard procedure, as always, everyday, every day, usual.
- **R2 equipment regex:** tokens matching `[A-Z]{1,4}-?\d{2,6}[A-Z]?`, `#\s?\d+`, `unit\s?\d+`,
  `s/n|serial`, `model\s?[A-Z0-9-]+` (case-insensitive where marked).

Words appearing in more than one list are kept in the first list only.

## Appendix B. Extraction prompt and five paraphrases (frozen at tag `prereg-stage1`)

> You read one mine injury report written by a mine operator. Answer four questions about what the
> text says. Do not guess beyond the text.
> 1. causes: how many distinct contributing causes does the text state? Answer 0, 1, 2 or 3 (3 means
> three or more).
> 2. uncertainty: does the writer say explicitly that what happened, or why, is unclear, unknown or
> uncertain? true or false.
> 3. equipment_id: does the text name a specific equipment identifier such as a unit number, model
> number or serial number? true or false. A generic name such as "loader" is false.
> 4. corrective_action: does the text state an action taken or planned to prevent recurrence or to
> correct the hazard? Medical treatment of the injured person is false. true or false.
> Report: """{NARRATIVE}"""
> Return JSON only: {"causes": int, "uncertainty": bool, "equipment_id": bool, "corrective_action": bool}

The five paraphrases used for check V3 keep the same four definitions, the same output schema and the
same report delimiter; only the wording changes. They are stored verbatim in `code/prompts.py`:

- **P1 (reordered).** Questions asked in the order corrective_action, equipment_id, uncertainty,
  causes.
- **P2 (plain terms).** "Count the separate reasons the report gives for why this happened (0, 1, 2,
  or 3 for three or more)"; "Does the writer say they are not sure what happened or why?"; "Is a
  particular machine named by a number, such as a unit, model or serial number?"; "Does the report say
  something was fixed or will be done so it does not happen again? Treating the injured person does
  not count."
- **P3 (role framing).** Opens with "You are a mine safety analyst coding a report. Code only what is
  written."
- **P4 (exclusions first).** The two exclusions (a generic equipment name is not an identifier;
  medical treatment is not a corrective action) are stated before the questions instead of inside them.
- **P5 (minimal).** One sentence per field with the definitions only, no preamble.

## References

Campbell, D., & Shang, R. (2022). Tone at the bottom: Measuring corporate misconduct risk from the text
of employee reviews. *Management Science*, 68, 7034-7053. https://doi.org/10.1287/mnsc.2021.4211

Ganguli, R., Miller, P., & Pothina, R. (2021). Effectiveness of natural language processing based
machine learning in analyzing incident narratives at a mine. *Minerals*, 11, 776.
https://doi.org/10.3390/min11070776

Gernand, J. M. (2014). Machine learning classification models for more effective mine safety
inspections. *ASME IMECE 2014*. https://doi.org/10.1115/imece2014-38709

Gernand, J. M. (2016). Evaluating the effectiveness of mine safety enforcement actions in forecasting
the lost-days rate at specific worksites. *ASCE-ASME Journal of Risk and Uncertainty in Engineering
Systems, Part B*, 2, 041002. https://doi.org/10.1115/1.4032929

Gowrisankaran, G., He, C., Lutz, E. A., & Burgess, J. L. (2015). *Productivity, safety, and regulation
in underground coal mining: Evidence from disasters and fatalities* (NBER Working Paper 21129).
https://doi.org/10.3386/w21129

Gwet, K. L. (2008). Computing inter-rater reliability and its variance in the presence of high
agreement. *British Journal of Mathematical and Statistical Psychology*, 61, 29-48.
https://doi.org/10.1348/000711006X126600

Kahraman, A. (2026). What can be known when a mining injury is reported? Temporal availability and
severity prediction in 24 years of MSHA records. *Applied Sciences*, 16, 11851.
https://doi.org/10.3390/app162311851

McCarthy, P. M., & Jarvis, S. (2010). MTLD, vocd-D, and HD-D: A validation study of sophisticated
approaches to lexical diversity assessment. *Behavior Research Methods*, 42, 381-392.
https://doi.org/10.3758/BRM.42.2.381

Pothina, R., & Ganguli, R. (2022). The importance of specific phrases in automatically classifying
mine accident narratives using natural language processing. *Knowledge*, 2, 365-387.

Pothina, R., & Ganguli, R. (2023). Contextual representation in NLP to improve success in accident
classification of mine safety narratives. *Minerals*, 13, 770. https://doi.org/10.3390/min13060770

Rosen, M. A., Kilcullen, M., & Zhu, Y. (2026). *Routine safety narratives reveal dynamic traces of
organisational climate* [Preprint, v3]. PsyArXiv. https://doi.org/10.31234/osf.io/k57zw_v3

Vickers, A. J., & Elkin, E. B. (2006). Decision curve analysis: A novel method for evaluating
prediction models. *Medical Decision Making*, 26, 565-574. https://doi.org/10.1177/0272989X06295361

Yedla, A., Kakhki, F. D., & Jannesari, A. (2020). Predictive modeling for occupational safety outcomes
and days away from work analysis in mining operations. *International Journal of Environmental
Research and Public Health*, 17, 7054. https://doi.org/10.3390/ijerph17197054

Yorio, P. L., Haas, E. J., Bell, J. L., Moore, S. M., & Greenawald, L. A. (2020). Lagging or leading?
Exploring the temporal relationship among lagging indicators in mining establishments 2006-2017.
*Journal of Safety Research*, 74, 179-185. https://doi.org/10.1016/j.jsr.2020.06.018
