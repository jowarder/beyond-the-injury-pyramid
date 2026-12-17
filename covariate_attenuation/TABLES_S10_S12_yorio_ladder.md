# Stepwise covariate attenuation of the count associations (Yorio-style decomposition)

Generated 17 December 2026 by `code/ladder.py` (this folder). Same population and splits as Table 1: mine-quarters with at least 10,000 hours in the eight-quarter window; discovery mines n = 333,541 (3,648 positive), confirmation mines n = 333,255 (3,571), later period n = 42,687 (344). Outcome: any degree 01–02 injury in quarters t+2 to t+4. Each cell is a separate logistic regression; OR per standard deviation of the log(1 + count), standardised on discovery mines; 95% CIs mine-clustered. Groups are added cumulatively, top to bottom. Logistic regression only; no LightGBM model was refitted.

The snapshot version reproduces Table 1 exactly (confirmation mines: minor injuries 2.13 → 1.35; no-injury accidents 1.29 → 1.05).


**Table S10a.** Stepwise attenuation, minor injuries (degrees 03–06), 2026-snapshot descriptors (as Table 1).

| Step | Discovery mines | Confirmation mines | Later period | Share of raw log OR retained (confirmation) |
|---|---|---|---|---|
| Raw (indicator only) | 2.56 (2.46–2.66) | 2.56 (2.46–2.66) | 2.61 (2.37–2.88) | 100% |
| + Size (log employees, squared) | 1.58 (1.46–1.70) | 1.67 (1.54–1.80) | 1.59 (1.28–1.99) | 54% |
| + Commodity (coal/metal), mine type and canvass | 1.42 (1.30–1.54) | 1.48 (1.36–1.60) | 1.49 (1.16–1.89) | 42% |
| + Exposure (log hours worked, squared) | 1.41 (1.30–1.54) | 1.46 (1.34–1.58) | 1.49 (1.16–1.91) | 40% |
| + Year | 1.35 (1.23–1.47) | 1.36 (1.26–1.48) | 1.49 (1.16–1.91) | 33% |
| + State | 1.36 (1.24–1.48) | 1.35 (1.24–1.46) | 1.47 (1.13–1.92) | 32% |
| + Prior serious injury (full model = Table 1) | 1.35 (1.23–1.47) | 1.35 (1.24–1.46) | 1.46 (1.12–1.90) | 32% |
| *Reference specifications* | | | | |
| Full model without size and exposure terms (= Table 1, no exposure terms) | 2.13 (2.01–2.25) | 2.13 (2.02–2.25) | 2.24 (1.95–2.59) | 81% |
| Hours worked only (the control used by Yorio et al., 2020) | 1.56 (1.44–1.69) | 1.64 (1.51–1.77) | 1.59 (1.26–2.01) | 52% |


**Table S10b.** Stepwise attenuation, no-injury accidents (degree 00), 2026-snapshot descriptors (as Table 1).

| Step | Discovery mines | Confirmation mines | Later period | Share of raw log OR retained (confirmation) |
|---|---|---|---|---|
| Raw (indicator only) | 1.50 (1.46–1.54) | 1.52 (1.47–1.56) | 1.57 (1.46–1.68) | 100% |
| + Size (log employees, squared) | 1.10 (1.07–1.13) | 1.15 (1.12–1.18) | 1.05 (0.96–1.15) | 33% |
| + Commodity (coal/metal), mine type and canvass | 1.02 (0.98–1.05) | 1.07 (1.03–1.11) | 0.97 (0.87–1.08) | 17% |
| + Exposure (log hours worked, squared) | 1.02 (0.98–1.05) | 1.07 (1.03–1.10) | 0.97 (0.86–1.08) | 15% |
| + Year | 1.01 (0.97–1.04) | 1.05 (1.02–1.09) | 0.97 (0.86–1.08) | 13% |
| + State | 1.01 (0.97–1.05) | 1.05 (1.01–1.09) | 0.96 (0.85–1.08) | 12% |
| + Prior serious injury (full model = Table 1) | 1.01 (0.97–1.04) | 1.05 (1.01–1.09) | 0.96 (0.85–1.08) | 12% |
| *Reference specifications* | | | | |
| Full model without size and exposure terms (= Table 1, no exposure terms) | 1.23 (1.19–1.27) | 1.29 (1.24–1.33) | 1.26 (1.13–1.41) | 61% |
| Hours worked only (the control used by Yorio et al., 2020) | 1.10 (1.07–1.13) | 1.14 (1.11–1.17) | 1.04 (0.95–1.14) | 31% |


**Table S10c.** Stepwise attenuation, minor injuries, point-in-time counts and descriptors (end of quarter t).

| Step | Discovery mines | Confirmation mines | Later period | Share of raw log OR retained (confirmation) |
|---|---|---|---|---|
| Raw (indicator only) | 2.50 (2.40–2.60) | 2.50 (2.41–2.60) | 2.56 (2.32–2.82) | 100% |
| + Size (log employees, squared) | 1.50 (1.39–1.61) | 1.60 (1.48–1.72) | 1.48 (1.19–1.84) | 51% |
| + Commodity (coal versus metal/nonmetal, production file) | 1.42 (1.32–1.52) | 1.52 (1.41–1.63) | 1.45 (1.16–1.82) | 45% |
| + Exposure (log hours worked, squared) | 1.42 (1.31–1.52) | 1.50 (1.39–1.61) | 1.45 (1.15–1.84) | 44% |
| + Year | 1.37 (1.27–1.48) | 1.42 (1.32–1.54) | 1.45 (1.15–1.84) | 39% |
| + State | 1.37 (1.27–1.49) | 1.38 (1.28–1.49) | 1.40 (1.09–1.80) | 35% |
| + Prior serious injury (full model) | 1.36 (1.26–1.48) | 1.38 (1.28–1.49) | 1.38 (1.08–1.77) | 35% |
| *Reference specifications* | | | | |
| Full model without size and exposure terms  | 2.29 (2.19–2.40) | 2.30 (2.20–2.41) | 2.51 (2.22–2.85) | 91% |
| Hours worked only (the control used by Yorio et al., 2020) | 1.48 (1.38–1.60) | 1.57 (1.45–1.69) | 1.47 (1.17–1.85) | 49% |

Point-in-time version: commodity from the quarterly production file; mine type and canvass are not available point-in-time and are omitted; state from the MINE_ID prefix; minor-injury counts exclude injuries whose closing report had not arrived by the origin.


**Table S10d.** Stepwise attenuation, no-injury accidents, point-in-time counts and descriptors.

| Step | Discovery mines | Confirmation mines | Later period | Share of raw log OR retained (confirmation) |
|---|---|---|---|---|
| Raw (indicator only) | 1.50 (1.46–1.53) | 1.51 (1.47–1.56) | 1.57 (1.46–1.68) | 100% |
| + Size (log employees, squared) | 1.10 (1.07–1.13) | 1.15 (1.12–1.18) | 1.05 (0.96–1.16) | 33% |
| + Commodity (coal versus metal/nonmetal, production file) | 1.06 (1.03–1.09) | 1.11 (1.08–1.14) | 1.03 (0.93–1.14) | 26% |
| + Exposure (log hours worked, squared) | 1.06 (1.03–1.09) | 1.11 (1.08–1.14) | 1.02 (0.92–1.13) | 25% |
| + Year | 1.05 (1.02–1.08) | 1.10 (1.07–1.13) | 1.02 (0.92–1.13) | 23% |
| + State | 1.05 (1.02–1.09) | 1.09 (1.06–1.13) | 1.01 (0.90–1.13) | 21% |
| + Prior serious injury (full model) | 1.05 (1.02–1.08) | 1.09 (1.06–1.12) | 1.00 (0.90–1.12) | 21% |
| *Reference specifications* | | | | |
| Full model without size and exposure terms  | 1.31 (1.28–1.35) | 1.36 (1.32–1.40) | 1.42 (1.28–1.58) | 74% |
| Hours worked only (the control used by Yorio et al., 2020) | 1.10 (1.07–1.13) | 1.14 (1.11–1.17) | 1.04 (0.95–1.14) | 31% |


**Table S11.** Order-free attribution of the attenuation, confirmation mines. The Shapley value averages each group's reduction in the log OR over all 720 orders in which the six groups could be added (64 fitted models per indicator and version). Shares are of the total fall from the raw to the full model. "Alone" is the fall when the group is the only covariate; "last" is the fall when it is added to the other five. Shapley values sum to the total.

| Group | Minor injuries, snapshot | Minor injuries, point-in-time | No-injury accidents, snapshot | No-injury accidents, point-in-time |
|---|---|---|---|---|
| Size (employees) | 34% (alone 0.43; last 0.00) | 40% (alone 0.45; last 0.01) | 34% (alone 0.28; last 0.00) | 39% (alone 0.28; last 0.00) |
| Commodity / operation type | 17% (alone 0.16; last 0.07) | 5% (alone 0.05; last 0.01) | 20% (alone 0.13; last 0.04) | 8% (alone 0.07; last 0.01) |
| Exposure (hours worked) | 36% (alone 0.45; last 0.01) | 41% (alone 0.47; last 0.01) | 35% (alone 0.29; last 0.00) | 40% (alone 0.29; last 0.00) |
| Year | 7% (alone 0.00; last 0.07) | 6% (alone 0.00; last 0.06) | 2% (alone 0.00; last 0.01) | 1% (alone 0.00; last 0.01) |
| State | 5% (alone 0.04; last 0.01) | 7% (alone 0.05; last 0.03) | 5% (alone 0.04; last 0.00) | 6% (alone 0.04; last 0.01) |
| Prior serious injury | 1% (alone 0.02; last -0.00) | 1% (alone 0.02; last 0.00) | 4% (alone 0.05; last 0.00) | 4% (alone 0.04; last 0.00) |
| *Size and exposure together* | 71% | 81% | 69% | 79% |
| *Log OR, raw → full* | 0.94 → 0.30 | 0.92 → 0.32 | 0.42 → 0.05 | 0.42 → 0.09 |

Decompositions of a logistic coefficient mix confounding with rescaling (non-collapsibility of the OR), so shares describe sensitivity to specification, not causal pathways.


**Table S12.** Closer to the Yorio et al. (2020) design: origins in 2006–2017 only, training-period mine-quarters with at least 10,000 window hours (n = 377,714 mine-quarters at 14,384 mines; 4,037 with a serious injury, 1,212 with a fatality in the outcome window). OR (95% CI) per SD of the log count.

| Indicator and outcome | Raw | Hours worked only | Full model (snapshot) | Full model (point-in-time) |
|---|---|---|---|---|
| No-injury accidents → serious injury | 1.51 (1.48–1.55) | 1.12 (1.09–1.14) | 1.04 (1.00–1.07) | 1.08 (1.06–1.11) |
| No-injury accidents → fatality | 1.47 (1.43–1.52) | 1.11 (1.07–1.15) | 1.00 (0.94–1.06) | 1.05 (1.01–1.10) |
| Minor injuries → serious injury | 2.61 (2.53–2.70) | 1.59 (1.47–1.71) | 1.37 (1.26–1.48) | 1.39 (1.29–1.49) |
| Minor injuries → fatality | 2.44 (2.30–2.58) | 1.56 (1.37–1.78) | 1.28 (1.10–1.49) | 1.30 (1.14–1.48) |

Raw and hours-only columns use snapshot counts (point-in-time values are in `yorio_ladder_all_estimates.csv`). The full model contains all six covariate groups. Yorio et al. analysed establishment-years with counts of reported events; we keep the quarterly origins, eight-quarter windows, log counts and 10,000-hour floor, so this is an approximation of their design, not a replication.
