
## Full eligible population

Adjacent-origin design: 42,687 mine-quarters, 344 positive, 7,795 mines. Phase designs: P1 14,264 rows / 114 positive; P2 14,285 rows / 114 positive; P3 14,138 rows / 116 positive.


### Table 2a (Full eligible population): All 6 adjacent origins (overlapping windows). Estimate (mine-clustered 95% CI)

| Ranking | AUROC | AUPRC | Top-1% lift | Top-1% recall | Top-5% lift | Top-5% recall | Cal. slope | O/E |
|---|---|---|---|---|---|---|---|---|
| Random | 0.500 (0.500–0.500) | 0.008 (0.007–0.009) | 1.0 (1.0–1.0) | 0.01 (0.01–0.01) | 1.0 (1.0–1.0) | 0.05 (0.05–0.05) | n/a | n/a |
| Hours worked | 0.807 (0.766–0.846) | 0.104 (0.061–0.159) | 19.2 (12.8–25.7) | 0.19 (0.13–0.26) | 8.7 (7.2–10.6) | 0.44 (0.36–0.53) | n/a | n/a |
| Minor-injury count | 0.787 (0.746–0.828) | 0.107 (0.056–0.167) | 20.6 (14.2–27.0) | 0.21 (0.14–0.27) | 8.0 (6.4–9.7) | 0.40 (0.32–0.48) | n/a | n/a |
| Exposure-adjusted excess | 0.478 (0.427–0.530) | 0.008 (0.006–0.010) | 1.2 (0.0–2.5) | 0.01 (0.00–0.03) | 0.6 (0.2–1.2) | 0.03 (0.01–0.06) | n/a | n/a |
| Prior serious injuries | 0.568 (0.538–0.601) | 0.023 (0.012–0.039) | 8.8 (5.6–12.5) | 0.09 (0.06–0.12) | 3.6 (2.5–4.9) | 0.18 (0.12–0.24) | n/a | n/a |
| Logistic, 6 count terms | 0.815 (0.776–0.852) | 0.117 (0.065–0.181) | 22.1 (15.9–29.0) | 0.22 (0.16–0.29) | 8.7 (7.1–10.3) | 0.43 (0.35–0.51) | 0.98 (0.88–1.08) | 0.89 (0.75–1.02) |
| Logistic, full B | 0.811 (0.772–0.849) | 0.108 (0.061–0.166) | 23.0 (16.5–29.7) | 0.23 (0.17–0.30) | 8.8 (7.1–10.4) | 0.44 (0.35–0.52) | 0.92 (0.81–1.02) | 1.15 (0.97–1.33) |
| LightGBM B | 0.818 (0.778–0.856) | 0.107 (0.062–0.164) | 22.7 (16.3–29.0) | 0.23 (0.16–0.29) | 8.8 (7.1–10.4) | 0.44 (0.36–0.52) | 0.98 (0.87–1.08) | 0.94 (0.79–1.08) |

### Table 2b (Full eligible population): Non-overlapping (mean of 3 phase designs). Estimate (mine-clustered 95% CI)

| Ranking | AUROC | AUPRC | Top-1% lift | Top-1% recall | Top-5% lift | Top-5% recall | Cal. slope | O/E |
|---|---|---|---|---|---|---|---|---|
| Random | 0.500 (0.500–0.500) | 0.008 (0.007–0.009) | 1.0 (1.0–1.0) | 0.01 (0.01–0.01) | 1.0 (1.0–1.0) | 0.05 (0.05–0.05) | n/a | n/a |
| Hours worked | 0.807 (0.766–0.845) | 0.107 (0.066–0.165) | 19.4 (12.7–25.7) | 0.19 (0.13–0.26) | 8.8 (7.1–10.5) | 0.44 (0.36–0.53) | n/a | n/a |
| Minor-injury count | 0.787 (0.746–0.828) | 0.110 (0.061–0.171) | 20.4 (14.2–27.0) | 0.20 (0.14–0.27) | 8.0 (6.4–9.7) | 0.40 (0.32–0.48) | n/a | n/a |
| Exposure-adjusted excess | 0.478 (0.427–0.531) | 0.008 (0.007–0.011) | 1.2 (0.0–2.6) | 0.01 (0.00–0.03) | 0.6 (0.1–1.1) | 0.03 (0.01–0.06) | n/a | n/a |
| Prior serious injuries | 0.568 (0.538–0.601) | 0.025 (0.014–0.044) | 8.8 (5.6–12.4) | 0.09 (0.06–0.12) | 3.6 (2.5–4.9) | 0.18 (0.12–0.24) | n/a | n/a |
| Logistic, 6 count terms | 0.815 (0.776–0.852) | 0.120 (0.070–0.186) | 21.8 (15.7–28.8) | 0.22 (0.16–0.29) | 8.6 (7.1–10.3) | 0.43 (0.35–0.51) | 0.98 (0.87–1.08) | 0.89 (0.75–1.02) |
| Logistic, full B | 0.811 (0.772–0.849) | 0.113 (0.066–0.178) | 23.2 (16.6–29.5) | 0.23 (0.17–0.29) | 8.8 (7.1–10.4) | 0.44 (0.35–0.52) | 0.92 (0.81–1.02) | 1.15 (0.97–1.33) |
| LightGBM B | 0.818 (0.778–0.856) | 0.112 (0.066–0.174) | 22.7 (16.2–29.1) | 0.23 (0.16–0.29) | 8.8 (7.1–10.4) | 0.44 (0.35–0.52) | 0.98 (0.87–1.09) | 0.94 (0.79–1.08) |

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
| Minor-injury count | adjacent | 162 | 1% | 427 | 70 | 95 | 29 | 36 | 0.22 (0.16–0.30) |
| Minor-injury count | adjacent | 162 | 5% | 2135 | 138 | 485 | 58 | 68 | 0.42 (0.34–0.51) |
| Minor-injury count | non-overlap | 118.3 | 1% | 142.7 | 23.3 | 83.3 | 21.7 | 24.0 | 0.20 (0.14–0.27) |
| Minor-injury count | non-overlap | 118.3 | 5% | 712.0 | 45.7 | 429.3 | 43.0 | 47.7 | 0.40 (0.32–0.49) |
| Exposure-adjusted excess | adjacent | 162 | 1% | 427 | 4 | 160 | 3 | 3 | 0.02 (0.00–0.04) |
| Exposure-adjusted excess | adjacent | 162 | 5% | 2135 | 11 | 678 | 6 | 6 | 0.04 (0.01–0.06) |
| Exposure-adjusted excess | non-overlap | 118.3 | 1% | 142.7 | 1.3 | 113.7 | 1.3 | 1.3 | 0.01 (0.00–0.03) |
| Exposure-adjusted excess | non-overlap | 118.3 | 5% | 712.0 | 3.3 | 525.3 | 3.3 | 3.3 | 0.03 (0.01–0.06) |
| Prior serious injuries | adjacent | 162 | 1% | 427 | 28 | 193 | 20 | 22 | 0.14 (0.09–0.19) |
| Prior serious injuries | adjacent | 162 | 5% | 2135 | 61 | 1410 | 31 | 37 | 0.23 (0.16–0.30) |
| Prior serious injuries | non-overlap | 118.3 | 1% | 142.7 | 10.7 | 117.7 | 10.0 | 12.0 | 0.10 (0.06–0.15) |
| Prior serious injuries | non-overlap | 118.3 | 5% | 712.0 | 20.7 | 616.7 | 19.0 | 22.3 | 0.19 (0.12–0.27) |
| Logistic, 6 count terms | adjacent | 162 | 1% | 427 | 76 | 81 | 30 | 38 | 0.23 (0.17–0.30) |
| Logistic, 6 count terms | adjacent | 162 | 5% | 2135 | 149 | 414 | 64 | 76 | 0.47 (0.39–0.54) |
| Logistic, 6 count terms | non-overlap | 118.3 | 1% | 142.7 | 25.0 | 78.7 | 23.3 | 26.7 | 0.23 (0.16–0.30) |
| Logistic, 6 count terms | non-overlap | 118.3 | 5% | 712.0 | 49.3 | 389.7 | 46.7 | 52.7 | 0.44 (0.36–0.53) |
| Logistic, full B | adjacent | 162 | 1% | 427 | 79 | 83 | 30 | 42 | 0.26 (0.19–0.33) |
| Logistic, full B | adjacent | 162 | 5% | 2135 | 151 | 400 | 65 | 77 | 0.48 (0.39–0.55) |
| Logistic, full B | non-overlap | 118.3 | 1% | 142.7 | 26.7 | 79.3 | 24.0 | 30.0 | 0.25 (0.18–0.32) |
| Logistic, full B | non-overlap | 118.3 | 5% | 712.0 | 50.3 | 382.0 | 47.7 | 53.7 | 0.45 (0.36–0.54) |
| LightGBM B | adjacent | 162 | 1% | 427 | 78 | 85 | 33 | 43 | 0.27 (0.19–0.33) |
| LightGBM B | adjacent | 162 | 5% | 2135 | 151 | 411 | 64 | 76 | 0.47 (0.38–0.54) |
| LightGBM B | non-overlap | 118.3 | 1% | 142.7 | 26.0 | 80.3 | 24.3 | 28.7 | 0.24 (0.17–0.31) |
| LightGBM B | non-overlap | 118.3 | 5% | 712.0 | 50.3 | 387.7 | 47.7 | 53.7 | 0.45 (0.37–0.54) |

## Narrative-eligible subset

Adjacent-origin design: 5,088 mine-quarters, 188 positive, 1,131 mines. Phase designs: P1 1,693 rows / 58 positive; P2 1,696 rows / 64 positive; P3 1,699 rows / 66 positive.


### Table 2a (Narrative-eligible subset): All 6 adjacent origins (overlapping windows). Estimate (mine-clustered 95% CI)

| Ranking | AUROC | AUPRC | Top-1% lift | Top-1% recall | Top-5% lift | Top-5% recall | Cal. slope | O/E |
|---|---|---|---|---|---|---|---|---|
| Random | 0.500 (0.500–0.500) | 0.037 (0.029–0.045) | 1.0 (1.0–1.0) | 0.01 (0.01–0.01) | 1.0 (1.0–1.0) | 0.05 (0.05–0.05) | n/a | n/a |
| Hours worked | 0.776 (0.716–0.828) | 0.172 (0.102–0.262) | 8.0 (2.8–12.9) | 0.08 (0.03–0.13) | 5.9 (3.6–7.6) | 0.29 (0.18–0.38) | n/a | n/a |
| Minor-injury count | 0.757 (0.700–0.806) | 0.184 (0.096–0.278) | 9.0 (3.2–15.6) | 0.09 (0.03–0.16) | 5.9 (3.9–7.6) | 0.29 (0.19–0.38) | n/a | n/a |
| Exposure-adjusted excess | 0.512 (0.442–0.584) | 0.041 (0.029–0.068) | 2.1 (0.0–5.8) | 0.02 (0.00–0.06) | 1.5 (0.3–2.9) | 0.07 (0.01–0.15) | n/a | n/a |
| Prior serious injuries | 0.598 (0.544–0.649) | 0.069 (0.043–0.101) | 5.5 (2.6–8.1) | 0.05 (0.03–0.08) | 3.3 (2.1–4.5) | 0.17 (0.11–0.23) | n/a | n/a |
| Logistic, 6 count terms | 0.784 (0.727–0.832) | 0.197 (0.105–0.296) | 8.5 (2.2–16.3) | 0.09 (0.02–0.16) | 5.9 (3.8–7.8) | 0.29 (0.19–0.39) | 1.14 (0.92–1.35) | 0.84 (0.67–1.01) |
| Logistic, full B | 0.775 (0.713–0.829) | 0.180 (0.100–0.271) | 9.6 (2.8–15.5) | 0.10 (0.03–0.15) | 5.3 (3.6–7.2) | 0.27 (0.18–0.36) | 1.02 (0.79–1.26) | 1.12 (0.89–1.35) |
| LightGBM B | 0.782 (0.722–0.832) | 0.188 (0.108–0.270) | 8.5 (2.8–15.2) | 0.09 (0.03–0.15) | 6.0 (4.0–7.8) | 0.30 (0.20–0.39) | 1.03 (0.81–1.26) | 0.85 (0.68–1.03) |
| LightGBM B+T | 0.783 (0.723–0.831) | 0.182 (0.103–0.268) | 9.6 (2.9–15.9) | 0.10 (0.03–0.16) | 5.3 (3.5–7.2) | 0.27 (0.18–0.36) | 1.07 (0.85–1.30) | 0.88 (0.70–1.07) |

### Table 2b (Narrative-eligible subset): Non-overlapping (mean of 3 phase designs). Estimate (mine-clustered 95% CI)

| Ranking | AUROC | AUPRC | Top-1% lift | Top-1% recall | Top-5% lift | Top-5% recall | Cal. slope | O/E |
|---|---|---|---|---|---|---|---|---|
| Random | 0.500 (0.500–0.500) | 0.037 (0.029–0.045) | 1.0 (1.0–1.0) | 0.01 (0.01–0.01) | 1.0 (1.0–1.0) | 0.05 (0.05–0.05) | n/a | n/a |
| Hours worked | 0.775 (0.716–0.828) | 0.177 (0.107–0.271) | 7.9 (2.8–12.9) | 0.08 (0.03–0.13) | 5.8 (3.6–7.6) | 0.29 (0.18–0.38) | n/a | n/a |
| Minor-injury count | 0.757 (0.700–0.807) | 0.188 (0.104–0.283) | 9.0 (3.2–15.4) | 0.09 (0.03–0.15) | 5.8 (3.8–7.7) | 0.29 (0.19–0.38) | n/a | n/a |
| Exposure-adjusted excess | 0.512 (0.442–0.584) | 0.044 (0.032–0.078) | 2.1 (0.0–5.4) | 0.02 (0.00–0.05) | 1.5 (0.3–2.9) | 0.07 (0.01–0.14) | n/a | n/a |
| Prior serious injuries | 0.600 (0.546–0.650) | 0.074 (0.048–0.110) | 5.5 (2.6–8.0) | 0.05 (0.03–0.08) | 3.4 (2.2–4.5) | 0.17 (0.11–0.23) | n/a | n/a |
| Logistic, 6 count terms | 0.784 (0.727–0.832) | 0.201 (0.111–0.300) | 8.5 (2.5–16.1) | 0.09 (0.02–0.16) | 5.7 (3.8–7.8) | 0.29 (0.19–0.39) | 1.14 (0.92–1.35) | 0.84 (0.67–1.01) |
| Logistic, full B | 0.775 (0.713–0.829) | 0.186 (0.107–0.284) | 9.5 (2.7–15.9) | 0.10 (0.03–0.16) | 5.2 (3.5–7.2) | 0.26 (0.18–0.36) | 1.02 (0.79–1.27) | 1.12 (0.89–1.35) |
| LightGBM B | 0.782 (0.722–0.833) | 0.196 (0.115–0.288) | 8.5 (2.8–15.4) | 0.09 (0.03–0.15) | 5.9 (4.0–7.7) | 0.30 (0.20–0.39) | 1.03 (0.81–1.26) | 0.85 (0.68–1.03) |
| LightGBM B+T | 0.782 (0.724–0.832) | 0.191 (0.111–0.287) | 9.6 (2.9–15.9) | 0.10 (0.03–0.16) | 5.3 (3.5–7.1) | 0.27 (0.18–0.36) | 1.08 (0.85–1.30) | 0.88 (0.70–1.07) |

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
| Minor-injury count | adjacent | 95 | 1% | 51 | 17 | 11 | 5 | 8 | 0.08 (0.03–0.16) |
| Minor-injury count | adjacent | 95 | 5% | 255 | 55 | 51 | 21 | 27 | 0.28 (0.20–0.39) |
| Minor-injury count | non-overlap | 66.0 | 1% | 17.0 | 5.7 | 10.0 | 4.3 | 5.7 | 0.09 (0.03–0.15) |
| Minor-injury count | non-overlap | 66.0 | 5% | 85.0 | 18.3 | 48.0 | 17.0 | 19.0 | 0.29 (0.19–0.38) |
| Exposure-adjusted excess | adjacent | 95 | 1% | 51 | 4 | 19 | 1 | 2 | 0.02 (0.00–0.06) |
| Exposure-adjusted excess | adjacent | 95 | 5% | 255 | 14 | 89 | 5 | 6 | 0.06 (0.02–0.13) |
| Exposure-adjusted excess | non-overlap | 66.0 | 1% | 17.0 | 1.3 | 13.0 | 0.7 | 1.3 | 0.02 (0.00–0.05) |
| Exposure-adjusted excess | non-overlap | 66.0 | 5% | 85.0 | 4.7 | 66.0 | 4.0 | 4.7 | 0.07 (0.01–0.14) |
| Prior serious injuries | adjacent | 95 | 1% | 51 | 10 | 22 | 7 | 8 | 0.08 (0.03–0.14) |
| Prior serious injuries | adjacent | 95 | 5% | 255 | 29 | 108 | 15 | 21 | 0.22 (0.12–0.32) |
| Prior serious injuries | non-overlap | 66.0 | 1% | 17.0 | 3.3 | 14.7 | 3.3 | 4.0 | 0.06 (0.02–0.10) |
| Prior serious injuries | non-overlap | 66.0 | 5% | 85.0 | 9.3 | 67.7 | 9.3 | 10.0 | 0.15 (0.10–0.22) |
| Logistic, 6 count terms | adjacent | 95 | 1% | 51 | 16 | 12 | 4 | 7 | 0.07 (0.02–0.16) |
| Logistic, 6 count terms | adjacent | 95 | 5% | 255 | 55 | 50 | 20 | 26 | 0.27 (0.18–0.37) |
| Logistic, 6 count terms | non-overlap | 66.0 | 1% | 17.0 | 5.3 | 10.0 | 4.0 | 5.3 | 0.08 (0.02–0.15) |
| Logistic, 6 count terms | non-overlap | 66.0 | 5% | 85.0 | 18.0 | 47.3 | 16.7 | 18.7 | 0.28 (0.18–0.38) |
| Logistic, full B | adjacent | 95 | 1% | 51 | 18 | 14 | 5 | 8 | 0.08 (0.02–0.17) |
| Logistic, full B | adjacent | 95 | 5% | 255 | 50 | 57 | 20 | 29 | 0.31 (0.21–0.42) |
| Logistic, full B | non-overlap | 66.0 | 1% | 17.0 | 6.0 | 11.3 | 4.7 | 6.0 | 0.09 (0.03–0.15) |
| Logistic, full B | non-overlap | 66.0 | 5% | 85.0 | 16.3 | 48.3 | 14.3 | 18.7 | 0.28 (0.19–0.39) |
| LightGBM B | adjacent | 95 | 1% | 51 | 16 | 13 | 6 | 9 | 0.09 (0.04–0.16) |
| LightGBM B | adjacent | 95 | 5% | 255 | 56 | 57 | 24 | 32 | 0.34 (0.23–0.42) |
| LightGBM B | non-overlap | 66.0 | 1% | 17.0 | 5.3 | 10.3 | 4.0 | 5.3 | 0.08 (0.03–0.15) |
| LightGBM B | non-overlap | 66.0 | 5% | 85.0 | 18.7 | 48.7 | 17.3 | 20.7 | 0.31 (0.21–0.41) |
| LightGBM B+T | adjacent | 95 | 1% | 51 | 18 | 12 | 6 | 10 | 0.11 (0.04–0.16) |
| LightGBM B+T | adjacent | 95 | 5% | 255 | 50 | 53 | 19 | 25 | 0.26 (0.18–0.36) |
| LightGBM B+T | non-overlap | 66.0 | 1% | 17.0 | 6.0 | 9.7 | 4.7 | 6.3 | 0.10 (0.03–0.16) |
| LightGBM B+T | non-overlap | 66.0 | 5% | 85.0 | 16.7 | 47.7 | 15.3 | 17.3 | 0.26 (0.17–0.36) |