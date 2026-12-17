
## Full eligible population

Adjacent-origin design: 42,687 mine-quarters, 344 positive, 7,795 mines. Phase designs: P1 14,264 rows / 114 positive; P2 14,285 rows / 114 positive; P3 14,138 rows / 116 positive.


### Table 2a (Full eligible population): All 6 adjacent origins (overlapping windows). Estimate (mine-clustered 95% CI)

| Ranking | AUROC | AUPRC | Top-1% lift | Top-1% recall | Top-5% lift | Top-5% recall | Cal. slope | O/E |
|---|---|---|---|---|---|---|---|---|
| Random | 0.500 (0.500–0.500) | 0.008 (0.007–0.009) | 1.0 (1.0–1.0) | 0.01 (0.01–0.01) | 1.0 (1.0–1.0) | 0.05 (0.05–0.05) | n/a | n/a |
| Hours worked | 0.807 (0.766–0.846) | 0.104 (0.061–0.159) | 19.2 (12.8–25.7) | 0.19 (0.13–0.26) | 8.7 (7.2–10.6) | 0.44 (0.36–0.53) | n/a | n/a |
| Minor-injury count | 0.791 (0.751–0.832) | 0.107 (0.056–0.166) | 20.7 (14.2–27.1) | 0.21 (0.14–0.27) | 8.1 (6.6–9.8) | 0.41 (0.33–0.49) | n/a | n/a |
| Exposure-adjusted excess | 0.466 (0.418–0.517) | 0.008 (0.006–0.010) | 1.5 (0.0–3.3) | 0.01 (0.00–0.03) | 0.8 (0.3–1.4) | 0.04 (0.01–0.07) | n/a | n/a |
| Prior serious injuries | 0.573 (0.541–0.608) | 0.024 (0.013–0.046) | 9.5 (5.7–14.0) | 0.10 (0.06–0.14) | 3.8 (2.6–5.2) | 0.19 (0.13–0.26) | n/a | n/a |
| Logistic, 6 count terms | 0.817 (0.777–0.853) | 0.118 (0.065–0.182) | 22.4 (15.8–29.0) | 0.22 (0.16–0.29) | 8.6 (7.1–10.3) | 0.43 (0.35–0.52) | 0.98 (0.88–1.08) | 0.89 (0.75–1.03) |
| Logistic, full B | 0.812 (0.773–0.850) | 0.113 (0.064–0.174) | 23.8 (17.1–30.6) | 0.24 (0.17–0.31) | 8.7 (7.1–10.4) | 0.44 (0.36–0.52) | 0.93 (0.82–1.04) | 1.13 (0.96–1.31) |
| LightGBM B | 0.819 (0.780–0.857) | 0.111 (0.065–0.169) | 23.2 (16.6–29.5) | 0.23 (0.17–0.29) | 8.8 (7.2–10.4) | 0.44 (0.36–0.52) | 0.98 (0.87–1.09) | 0.94 (0.80–1.09) |

### Table 2b (Full eligible population): Non-overlapping (mean of 3 phase designs). Estimate (mine-clustered 95% CI)

| Ranking | AUROC | AUPRC | Top-1% lift | Top-1% recall | Top-5% lift | Top-5% recall | Cal. slope | O/E |
|---|---|---|---|---|---|---|---|---|
| Random | 0.500 (0.500–0.500) | 0.008 (0.007–0.009) | 1.0 (1.0–1.0) | 0.01 (0.01–0.01) | 1.0 (1.0–1.0) | 0.05 (0.05–0.05) | n/a | n/a |
| Hours worked | 0.807 (0.766–0.845) | 0.107 (0.066–0.165) | 19.4 (12.7–25.7) | 0.19 (0.13–0.26) | 8.8 (7.1–10.5) | 0.44 (0.36–0.53) | n/a | n/a |
| Minor-injury count | 0.791 (0.751–0.831) | 0.109 (0.061–0.170) | 20.7 (14.2–27.1) | 0.21 (0.14–0.27) | 8.1 (6.6–9.8) | 0.41 (0.33–0.49) | n/a | n/a |
| Exposure-adjusted excess | 0.466 (0.417–0.517) | 0.008 (0.006–0.011) | 1.5 (0.0–3.3) | 0.01 (0.00–0.03) | 0.8 (0.3–1.4) | 0.04 (0.01–0.07) | n/a | n/a |
| Prior serious injuries | 0.573 (0.542–0.608) | 0.027 (0.014–0.052) | 9.5 (5.7–14.0) | 0.10 (0.06–0.14) | 3.8 (2.6–5.2) | 0.19 (0.13–0.26) | n/a | n/a |
| Logistic, 6 count terms | 0.817 (0.777–0.853) | 0.120 (0.069–0.186) | 22.7 (15.6–28.8) | 0.23 (0.16–0.29) | 8.6 (7.1–10.3) | 0.43 (0.35–0.52) | 0.98 (0.88–1.08) | 0.89 (0.75–1.03) |
| Logistic, full B | 0.812 (0.773–0.850) | 0.117 (0.069–0.181) | 23.9 (17.2–30.6) | 0.24 (0.17–0.31) | 8.8 (7.2–10.5) | 0.44 (0.36–0.52) | 0.93 (0.82–1.04) | 1.13 (0.96–1.31) |
| LightGBM B | 0.819 (0.780–0.857) | 0.115 (0.068–0.177) | 23.3 (16.3–29.6) | 0.23 (0.16–0.30) | 8.7 (7.1–10.5) | 0.44 (0.36–0.52) | 0.98 (0.87–1.09) | 0.94 (0.80–1.09) |

### Table 2c (Full eligible population): unique-event view of the top-1% and top-5% flag lists

Counts are exact for the adjacent-origin design and for each phase design; the non-overlapping column is the mean of the three phases. Recall CIs are mine-clustered.

| Ranking | Design | Unique incidents | k | Rows flagged | Positive rows flagged | Distinct mines flagged | Mines flagged with ≥1 positive | Unique incidents captured | Unique-incident recall (95% CI) |
|---|---|---|---|---|---|---|---|---|---|
| Random | adjacent | 162 | 1% | 427 | 3 | 417 | 3 | 3 | 0.02 (0.00–0.04) |
| Random | adjacent | 162 | 5% | 2135 | 14 | 1916 | 14 | 15 | 0.09 (0.05–0.15) |
| Random | non-overlap | 118.3 | 1% | 142.7 | 1.0 | 142.7 | 1.0 | 1.0 | 0.01 (0.00–0.02) |
| Random | non-overlap | 118.3 | 5% | 712.0 | 5.3 | 700.7 | 5.3 | 5.3 | 0.04 (0.02–0.07) |
| Hours worked | adjacent | 162 | 1% | 427 | 66 | 76 | 25 | 34 | 0.21 (0.14–0.27) |
| Hours worked | adjacent | 162 | 5% | 2135 | 150 | 378 | 62 | 74 | 0.46 (0.38–0.55) |
| Hours worked | non-overlap | 118.3 | 1% | 142.7 | 22.3 | 75.0 | 20.7 | 24.3 | 0.21 (0.13–0.27) |
| Hours worked | non-overlap | 118.3 | 5% | 712.0 | 50.3 | 369.0 | 47.7 | 53.7 | 0.45 (0.37–0.54) |
| Minor-injury count | adjacent | 162 | 1% | 427 | 71 | 93 | 30 | 37 | 0.23 (0.16–0.30) |
| Minor-injury count | adjacent | 162 | 5% | 2135 | 140 | 480 | 60 | 70 | 0.43 (0.35–0.51) |
| Minor-injury count | non-overlap | 118.3 | 1% | 142.7 | 23.7 | 81.0 | 22.0 | 24.3 | 0.21 (0.14–0.27) |
| Minor-injury count | non-overlap | 118.3 | 5% | 712.0 | 46.7 | 428.0 | 44.0 | 48.7 | 0.41 (0.33–0.49) |
| Exposure-adjusted excess | adjacent | 162 | 1% | 427 | 5 | 153 | 3 | 3 | 0.02 (0.00–0.04) |
| Exposure-adjusted excess | adjacent | 162 | 5% | 2135 | 14 | 653 | 8 | 8 | 0.05 (0.02–0.08) |
| Exposure-adjusted excess | non-overlap | 118.3 | 1% | 142.7 | 1.7 | 110.7 | 1.7 | 1.7 | 0.01 (0.00–0.03) |
| Exposure-adjusted excess | non-overlap | 118.3 | 5% | 712.0 | 4.7 | 523.3 | 4.7 | 4.7 | 0.04 (0.01–0.07) |
| Prior serious injuries | adjacent | 162 | 1% | 427 | 31 | 192 | 19 | 24 | 0.15 (0.09–0.21) |
| Prior serious injuries | adjacent | 162 | 5% | 2135 | 63 | 1356 | 30 | 38 | 0.23 (0.17–0.31) |
| Prior serious injuries | non-overlap | 118.3 | 1% | 142.7 | 11.0 | 116.7 | 10.0 | 12.7 | 0.11 (0.07–0.16) |
| Prior serious injuries | non-overlap | 118.3 | 5% | 712.0 | 22.0 | 605.0 | 20.3 | 24.0 | 0.20 (0.14–0.28) |
| Logistic, 6 count terms | adjacent | 162 | 1% | 427 | 77 | 81 | 30 | 37 | 0.23 (0.16–0.30) |
| Logistic, 6 count terms | adjacent | 162 | 5% | 2135 | 148 | 413 | 63 | 75 | 0.46 (0.39–0.55) |
| Logistic, 6 count terms | non-overlap | 118.3 | 1% | 142.7 | 26.0 | 78.7 | 24.7 | 27.7 | 0.23 (0.16–0.30) |
| Logistic, 6 count terms | non-overlap | 118.3 | 5% | 712.0 | 49.3 | 390.3 | 46.7 | 52.7 | 0.44 (0.36–0.53) |
| Logistic, full B | adjacent | 162 | 1% | 427 | 82 | 83 | 31 | 43 | 0.27 (0.20–0.34) |
| Logistic, full B | adjacent | 162 | 5% | 2135 | 150 | 398 | 64 | 76 | 0.47 (0.39–0.55) |
| Logistic, full B | non-overlap | 118.3 | 1% | 142.7 | 27.7 | 78.3 | 25.0 | 31.0 | 0.26 (0.18–0.33) |
| Logistic, full B | non-overlap | 118.3 | 5% | 712.0 | 50.3 | 382.3 | 47.7 | 53.7 | 0.45 (0.37–0.54) |
| LightGBM B | adjacent | 162 | 1% | 427 | 80 | 84 | 31 | 42 | 0.26 (0.19–0.33) |
| LightGBM B | adjacent | 162 | 5% | 2135 | 151 | 415 | 63 | 75 | 0.46 (0.38–0.54) |
| LightGBM B | non-overlap | 118.3 | 1% | 142.7 | 26.7 | 79.0 | 24.7 | 30.0 | 0.25 (0.17–0.32) |
| LightGBM B | non-overlap | 118.3 | 5% | 712.0 | 50.0 | 385.3 | 47.3 | 53.3 | 0.45 (0.37–0.54) |

## Narrative-eligible subset

Adjacent-origin design: 5,088 mine-quarters, 188 positive, 1,131 mines. Phase designs: P1 1,693 rows / 58 positive; P2 1,696 rows / 64 positive; P3 1,699 rows / 66 positive.


### Table 2a (Narrative-eligible subset): All 6 adjacent origins (overlapping windows). Estimate (mine-clustered 95% CI)

| Ranking | AUROC | AUPRC | Top-1% lift | Top-1% recall | Top-5% lift | Top-5% recall | Cal. slope | O/E |
|---|---|---|---|---|---|---|---|---|
| Random | 0.500 (0.500–0.500) | 0.037 (0.029–0.045) | 1.0 (1.0–1.0) | 0.01 (0.01–0.01) | 1.0 (1.0–1.0) | 0.05 (0.05–0.05) | n/a | n/a |
| Hours worked | 0.776 (0.716–0.828) | 0.172 (0.102–0.262) | 8.0 (2.8–12.9) | 0.08 (0.03–0.13) | 5.9 (3.6–7.6) | 0.29 (0.18–0.38) | n/a | n/a |
| Minor-injury count | 0.758 (0.699–0.807) | 0.183 (0.097–0.278) | 9.0 (3.4–15.5) | 0.09 (0.03–0.16) | 5.9 (3.8–7.7) | 0.29 (0.19–0.38) | n/a | n/a |
| Exposure-adjusted excess | 0.490 (0.416–0.564) | 0.038 (0.028–0.060) | 1.1 (0.0–3.4) | 0.01 (0.00–0.03) | 0.9 (0.0–2.2) | 0.04 (0.00–0.11) | n/a | n/a |
| Prior serious injuries | 0.606 (0.549–0.658) | 0.070 (0.044–0.109) | 6.0 (2.7–9.7) | 0.06 (0.03–0.10) | 3.5 (2.2–4.8) | 0.18 (0.11–0.24) | n/a | n/a |
| Logistic, 6 count terms | 0.784 (0.726–0.833) | 0.196 (0.104–0.294) | 8.5 (1.9–15.9) | 0.09 (0.02–0.16) | 5.6 (3.8–7.8) | 0.28 (0.19–0.39) | 1.13 (0.91–1.34) | 0.85 (0.68–1.02) |
| Logistic, full B | 0.775 (0.713–0.828) | 0.182 (0.099–0.274) | 8.5 (1.7–16.0) | 0.09 (0.02–0.16) | 5.1 (3.6–7.0) | 0.26 (0.18–0.35) | 1.03 (0.80–1.27) | 1.10 (0.88–1.33) |
| LightGBM B | 0.777 (0.716–0.830) | 0.177 (0.100–0.261) | 8.0 (2.6–14.0) | 0.08 (0.03–0.14) | 5.4 (3.7–7.3) | 0.27 (0.18–0.37) | 1.00 (0.78–1.23) | 0.84 (0.67–1.02) |
| LightGBM B+T | 0.780 (0.721–0.830) | 0.179 (0.102–0.265) | 8.5 (2.7–15.3) | 0.09 (0.03–0.15) | 5.4 (3.5–7.1) | 0.27 (0.17–0.35) | 1.07 (0.84–1.30) | 0.88 (0.71–1.07) |

### Table 2b (Narrative-eligible subset): Non-overlapping (mean of 3 phase designs). Estimate (mine-clustered 95% CI)

| Ranking | AUROC | AUPRC | Top-1% lift | Top-1% recall | Top-5% lift | Top-5% recall | Cal. slope | O/E |
|---|---|---|---|---|---|---|---|---|
| Random | 0.500 (0.500–0.500) | 0.037 (0.029–0.045) | 1.0 (1.0–1.0) | 0.01 (0.01–0.01) | 1.0 (1.0–1.0) | 0.05 (0.05–0.05) | n/a | n/a |
| Hours worked | 0.775 (0.716–0.828) | 0.177 (0.107–0.271) | 7.9 (2.8–12.9) | 0.08 (0.03–0.13) | 5.8 (3.6–7.6) | 0.29 (0.18–0.38) | n/a | n/a |
| Minor-injury count | 0.758 (0.700–0.808) | 0.187 (0.103–0.282) | 9.0 (3.4–15.4) | 0.09 (0.03–0.15) | 5.8 (3.8–7.6) | 0.29 (0.19–0.38) | n/a | n/a |
| Exposure-adjusted excess | 0.490 (0.417–0.565) | 0.039 (0.029–0.065) | 1.6 (0.0–3.3) | 0.02 (0.00–0.03) | 0.9 (0.0–2.2) | 0.04 (0.00–0.11) | n/a | n/a |
| Prior serious injuries | 0.607 (0.551–0.660) | 0.076 (0.047–0.120) | 6.0 (2.7–9.4) | 0.06 (0.03–0.09) | 3.5 (2.2–4.8) | 0.18 (0.11–0.24) | n/a | n/a |
| Logistic, 6 count terms | 0.784 (0.726–0.832) | 0.201 (0.111–0.300) | 8.5 (2.5–16.1) | 0.09 (0.02–0.16) | 5.6 (3.8–7.7) | 0.28 (0.19–0.39) | 1.13 (0.92–1.34) | 0.85 (0.68–1.02) |
| Logistic, full B | 0.775 (0.715–0.828) | 0.189 (0.107–0.286) | 8.5 (2.1–16.0) | 0.08 (0.02–0.16) | 5.3 (3.6–7.1) | 0.26 (0.18–0.35) | 1.03 (0.80–1.27) | 1.10 (0.88–1.33) |
| LightGBM B | 0.777 (0.718–0.830) | 0.186 (0.108–0.277) | 8.0 (2.5–14.4) | 0.08 (0.03–0.14) | 5.3 (3.6–7.3) | 0.27 (0.18–0.37) | 1.00 (0.78–1.23) | 0.84 (0.67–1.02) |
| LightGBM B+T | 0.779 (0.720–0.830) | 0.188 (0.110–0.283) | 8.0 (2.8–15.4) | 0.08 (0.03–0.15) | 5.4 (3.5–7.1) | 0.27 (0.18–0.36) | 1.07 (0.84–1.31) | 0.88 (0.71–1.07) |

### Table 2c (Narrative-eligible subset): unique-event view of the top-1% and top-5% flag lists

Counts are exact for the adjacent-origin design and for each phase design; the non-overlapping column is the mean of the three phases. Recall CIs are mine-clustered.

| Ranking | Design | Unique incidents | k | Rows flagged | Positive rows flagged | Distinct mines flagged | Mines flagged with ≥1 positive | Unique incidents captured | Unique-incident recall (95% CI) |
|---|---|---|---|---|---|---|---|---|---|
| Random | adjacent | 95 | 1% | 51 | 0 | 51 | 0 | 0 | 0.00 (0.00–0.02) |
| Random | adjacent | 95 | 5% | 255 | 7 | 227 | 7 | 8 | 0.08 (0.03–0.15) |
| Random | non-overlap | 66.0 | 1% | 17.0 | 0.3 | 17.0 | 0.3 | 0.3 | 0.01 (0.00–0.02) |
| Random | non-overlap | 66.0 | 5% | 85.0 | 3.7 | 83.7 | 3.7 | 4.0 | 0.06 (0.03–0.09) |
| Hours worked | adjacent | 95 | 1% | 51 | 15 | 9 | 6 | 8 | 0.08 (0.04–0.15) |
| Hours worked | adjacent | 95 | 5% | 255 | 55 | 48 | 21 | 28 | 0.29 (0.18–0.38) |
| Hours worked | non-overlap | 66.0 | 1% | 17.0 | 5.0 | 9.0 | 4.3 | 5.0 | 0.08 (0.03–0.12) |
| Hours worked | non-overlap | 66.0 | 5% | 85.0 | 18.3 | 44.7 | 17.0 | 20.0 | 0.30 (0.18–0.39) |
| Minor-injury count | adjacent | 95 | 1% | 51 | 17 | 11 | 5 | 8 | 0.08 (0.03–0.15) |
| Minor-injury count | adjacent | 95 | 5% | 255 | 55 | 51 | 21 | 27 | 0.28 (0.19–0.38) |
| Minor-injury count | non-overlap | 66.0 | 1% | 17.0 | 5.7 | 9.7 | 4.3 | 5.7 | 0.09 (0.03–0.15) |
| Minor-injury count | non-overlap | 66.0 | 5% | 85.0 | 18.3 | 46.7 | 17.0 | 19.0 | 0.29 (0.19–0.38) |
| Exposure-adjusted excess | adjacent | 95 | 1% | 51 | 2 | 18 | 2 | 2 | 0.02 (0.00–0.05) |
| Exposure-adjusted excess | adjacent | 95 | 5% | 255 | 8 | 90 | 3 | 4 | 0.04 (0.00–0.10) |
| Exposure-adjusted excess | non-overlap | 66.0 | 1% | 17.0 | 1.0 | 12.7 | 1.0 | 1.0 | 0.02 (0.00–0.03) |
| Exposure-adjusted excess | non-overlap | 66.0 | 5% | 85.0 | 2.7 | 65.0 | 2.0 | 2.7 | 0.04 (0.00–0.10) |
| Prior serious injuries | adjacent | 95 | 1% | 51 | 11 | 16 | 7 | 9 | 0.09 (0.04–0.16) |
| Prior serious injuries | adjacent | 95 | 5% | 255 | 31 | 114 | 15 | 22 | 0.23 (0.12–0.33) |
| Prior serious injuries | non-overlap | 66.0 | 1% | 17.0 | 3.7 | 12.7 | 3.7 | 4.0 | 0.06 (0.03–0.10) |
| Prior serious injuries | non-overlap | 66.0 | 5% | 85.0 | 10.3 | 68.0 | 9.7 | 11.3 | 0.17 (0.10–0.25) |
| Logistic, 6 count terms | adjacent | 95 | 1% | 51 | 16 | 13 | 4 | 7 | 0.07 (0.02–0.15) |
| Logistic, 6 count terms | adjacent | 95 | 5% | 255 | 53 | 48 | 19 | 25 | 0.26 (0.18–0.38) |
| Logistic, 6 count terms | non-overlap | 66.0 | 1% | 17.0 | 5.3 | 9.7 | 4.0 | 5.3 | 0.08 (0.02–0.15) |
| Logistic, 6 count terms | non-overlap | 66.0 | 5% | 85.0 | 17.7 | 46.7 | 16.3 | 18.3 | 0.28 (0.19–0.38) |
| Logistic, full B | adjacent | 95 | 1% | 51 | 16 | 16 | 5 | 8 | 0.08 (0.02–0.16) |
| Logistic, full B | adjacent | 95 | 5% | 255 | 49 | 54 | 21 | 30 | 0.32 (0.21–0.42) |
| Logistic, full B | non-overlap | 66.0 | 1% | 17.0 | 5.3 | 12.7 | 4.0 | 5.3 | 0.08 (0.02–0.15) |
| Logistic, full B | non-overlap | 66.0 | 5% | 85.0 | 16.7 | 49.3 | 15.3 | 19.0 | 0.29 (0.19–0.38) |
| LightGBM B | adjacent | 95 | 1% | 51 | 15 | 12 | 4 | 8 | 0.08 (0.03–0.16) |
| LightGBM B | adjacent | 95 | 5% | 255 | 51 | 54 | 21 | 30 | 0.32 (0.22–0.42) |
| LightGBM B | non-overlap | 66.0 | 1% | 17.0 | 5.0 | 10.0 | 3.7 | 5.3 | 0.08 (0.03–0.14) |
| LightGBM B | non-overlap | 66.0 | 5% | 85.0 | 16.7 | 49.3 | 15.3 | 19.0 | 0.29 (0.19–0.39) |
| LightGBM B+T | adjacent | 95 | 1% | 51 | 16 | 12 | 5 | 9 | 0.09 (0.04–0.17) |
| LightGBM B+T | adjacent | 95 | 5% | 255 | 51 | 51 | 20 | 26 | 0.27 (0.18–0.38) |
| LightGBM B+T | non-overlap | 66.0 | 1% | 17.0 | 5.0 | 10.3 | 3.7 | 5.3 | 0.08 (0.03–0.16) |
| LightGBM B+T | non-overlap | 66.0 | 5% | 85.0 | 17.0 | 49.0 | 15.7 | 17.7 | 0.27 (0.17–0.36) |