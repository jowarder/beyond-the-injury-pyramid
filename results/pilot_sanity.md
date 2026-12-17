# Pilot sanity summary (training data only)

Reports: 242,608. Primary-population training origins: 120,469; events: 5,019; base rate 0.0417 (AUPRC of a random score).

## Prevalence gate (>= 1% of reports)

| Feature | Prevalence | Passes |
| --- | --- | --- |
| R1 hedge (share of reports with >=1) | 0.029 | yes |
| R2 numeric token | 0.423 | yes |
| R2 entity | 0.425 | yes |
| R2 equipment regex | 0.117 | yes |
| R3 passive clause | 0.268 | yes |
| R4 human agent subject | 0.656 | yes |
| R5 causal connective | 0.243 | yes |
| R6 normalization marker | 0.013 | yes |

## Univariate association with the primary outcome (descriptive, not a test)

| Feature | AUROC | AUPRC | Spearman with log hours |
| --- | --- | --- | --- |
| B_n_narr_w8 | 0.743 | 0.1412 | 0.66 |
| B_log_hours_w8 | 0.742 | 0.1335 | 1.00 |
| B_ss_w8 | 0.690 | 0.1067 | 0.46 |
| R2_specificity_level | 0.607 | 0.0611 | 0.19 |
| R2a_num_level | 0.602 | 0.0586 | 0.16 |
| R2c_equip_level | 0.598 | 0.0605 | 0.19 |
| R6_normal_level | 0.404 | 0.0398 | -0.23 |
| R2b_ent_level | 0.588 | 0.0592 | 0.14 |
| B_serious_w8 | 0.578 | 0.0657 | 0.27 |
| R1_hedge_level | 0.432 | 0.0396 | -0.16 |
| R10_len_level | 0.545 | 0.0446 | 0.21 |
| R3_passive_level | 0.543 | 0.0530 | 0.13 |
| R4_agency_level | 0.462 | 0.0407 | 0.08 |
| R9_template_level | 0.474 | 0.0451 | -0.11 |
| R9_template_drift | 0.482 | 0.0475 | 0.02 |
| R7_mtld_level | 0.514 | 0.0399 | 0.06 |
| R5_causal_level | 0.489 | 0.0532 | 0.02 |
| R2c_equip_drift | 0.491 | 0.0511 | 0.01 |
| R2a_num_drift | 0.491 | 0.0477 | -0.01 |
| R6_normal_drift | 0.492 | 0.0522 | 0.01 |
| R4_agency_drift | 0.493 | 0.0465 | -0.00 |
| R3_passive_drift | 0.506 | 0.0506 | 0.01 |
| R5_causal_drift | 0.506 | 0.0571 | 0.01 |
| R8_fk_level | 0.506 | 0.0393 | 0.09 |
| R2_specificity_drift | 0.495 | 0.0500 | 0.00 |
| R8_fk_drift | 0.496 | 0.0416 | 0.01 |
| R10_len_drift | 0.496 | 0.0423 | 0.01 |
| R1_hedge_drift | 0.496 | 0.0499 | 0.01 |
| R2b_ent_drift | 0.499 | 0.0511 | 0.01 |
| R7_mtld_drift | 0.499 | 0.0425 | 0.00 |
