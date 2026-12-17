# MSHA data snapshot, 8 December 2026

This folder holds the data behind the paper.

| Files | Contents |
|---|---|
| `*.zip` | The files exactly as downloaded from MSHA Open Government Data on 8 Dec 2026 (all years). |
| `*.parquet` without `_holdout` | Records before 2024, converted to parquet. These are used to build the models. |
| `*_holdout.parquet` | Records from 2024 on, kept apart as the test period. They were unlocked on 8 Dec 2026 at 17:09 CST, after the Study 1 specification was frozen. |

Source: https://arlweb.msha.gov/OpenGovernmentData/DataSets/

## Original downloads

| File | Bytes | SHA-256 | Downloaded (UTC) |
|---|---|---|---|
| Accidents.zip | 52450744 | d1d249fde6f817225442728f73be340ff912fc2e914c35000f3020433b460c67 | 2026-12-08T21:28:14+00:00 |
| Violations.zip | 121335449 | 2fd01b186dd3804b9931adec92b2dffc09da1c917f27c0c6986a1ea5e4a1a51b | 2026-12-08T21:28:24+00:00 |
| Inspections.zip | 73984758 | 1e36b19eb3b494d30ee7e316d124057713ff9dbf1d0bab7c9492ea36b7a297ef | 2026-12-08T21:28:53+00:00 |
| MinesProdQuarterly.zip | 54393406 | 0addb28bfc4806ecc0513136b922116717cd7ce8f3b50c15a7ddbf4c58721c14 | 2026-12-08T21:29:03+00:00 |
| OrdersIssued.zip | 194104 | e026a1a8c5586523da772c0ec2dbbb07c3c47bc8521ef8c4b737ef4a6627a5c8 | 2026-12-08T21:29:10+00:00 |
| ControllerOperatorHistory.zip | 4516598 | dd6aa55758fa9717819142cbf98ad99c804a0d82f9ba570dc5229d1808451be7 | 2026-12-08T21:29:57+00:00 |
| Mines.zip | 7325277 | 4d443654352642049a78da2ed32fbe5922080768d2fedb6eff0acf13ab948267 | 2026-12-08T21:29:59+00:00 |

## Derived parquet files

| File | Bytes | SHA-256 |
|---|---|---|
| accidents.parquet | 44387237 | 84457595b16d7960cea650ba1e58f21dbc6bf4d74d91b1cb2e52c331a1013b30 |
| controller_operator_history.parquet | 6411193 | d350f5321afbfdeba609926241043792f7068ba8599579e0e2ed5a2e1d9db9d5 |
| inspections.parquet | 33875220 | 668ffa203ba3820a963a808ea772922ad821f19dd7567d5e09f697e2a7d2002a |
| mines.parquet | 9139294 | e7c1335e6d24081337a83871d44e0ec8eaacf055d8881d76bb40a7a3fc271a30 |
| mines_prod_quarterly.parquet | 25106678 | b17c0e4ba9158219c9543841f8c823554f36ba14528c6caa40d1444c4107893a |
| orders_107a.parquet | 228392 | aaf7cf132e34b7ded688e51ea09aa2298aed168c3a8d8273c643002eb4cbb761 |
| violations.parquet | 109482064 | 818ad09aab48ded90e31195a150a6b99e2dd5ef768333215147b20b6e3a1e9b1 |
| accidents_holdout.parquet | 3000846 | 6b3e354f2c683b5a6a0c3e5df0d5176d41d48b67f480fc9256456a320bcd6217 |
| inspections_holdout.parquet | 3320480 | 068159a49a0ca2107813dcaffc7181ddb7d5bb7e52329d7965a028750a0c390e |
| mines_prod_quarterly_holdout.parquet | 2684916 | 3b6ecb0cbbcf6782f0080cdc243f289ff69ebd271bd7be77cb2743e81dcf39a8 |
| orders_107a_holdout.parquet | 37464 | 3feea2f9e9ab2618d7eac0502b49108e0784c0e5ad6e9c0e389944e4f2a5a836 |
| violations_holdout.parquet | 9526389 | c5821678b06a5e3613f7c673c0726bbff55dfd5eafc7e69b579044e88817c9ab |

## Split files in the shared folder

The project folder accepts files up to 20 MB, so four training files were split by row into parts. Rows are in their original order. To rebuild a file, concatenate its parts in order, for example `pd.concat([pd.read_parquet(f) for f in sorted(glob('accidents_part*'))])`.

| File | Bytes | SHA-256 | Rows |
|---|---|---|---|
| accidents_part1of4.parquet | 8554535 | 7005ff8e29d4e3a36cbcbb165a0c6776d033ba8002b1d640118782ded37c91fa | 64863 |
| accidents_part2of4.parquet | 8544652 | 081a28d9fb59873cc5b0fef598523f1ae58e84b675be8bc3267423888abc9a7d | 64863 |
| accidents_part3of4.parquet | 8540536 | 6bd74fb91f947c109746eccda229f2adfbb7c61c31c97b25af5789425be2257c | 64863 |
| accidents_part4of4.parquet | 8546740 | 21a480babf86933ae54a468bf349e1bdf4e2d4119f48148be60d914d32e9d92d | 64860 |
| inspections_part1of3.parquet | 9794779 | e7189c077905b868c1b6ebeea6dc0945b1197b16f0ba7fcf9ed12172188940ae | 353257 |
| inspections_part2of3.parquet | 9744375 | 8e35af9cba4914c2220633cd83b39c773109c7ab3cb5a2411adac546e9692c85 | 353257 |
| inspections_part3of3.parquet | 9806981 | 9aace1938a29d7202c74fc2ad124ee7a52592b93896a10ba9e5f36e60d26e919 | 353257 |
| violations_part1of10.parquet | 9372581 | 563d9b75699b4868ee46d5917847e8abd07e2ca48fb6eee7cb68230a512abea0 | 286446 |
| violations_part2of10.parquet | 9484414 | 857f7cbe66c830abc32ee5a411afd2f38a6c42c7b563c9c49390e7299279c33c | 286446 |
| violations_part3of10.parquet | 8870952 | 7010ecb4a51e504ef26e89bf61766e99534002a7f7d50e8d8a339b0d9ffed11c | 286446 |
| violations_part4of10.parquet | 8653330 | 0cf6e58028504e2f0e61b876394c46099d747303e8501241e24eb8d2c3c3fc20 | 286446 |
| violations_part5of10.parquet | 9432953 | fff83b96663f2771f6831f3f95107cc5ad1039064f949f7996236f355d55fdba | 286446 |
| violations_part6of10.parquet | 9992053 | 042f01be8c2318aea803705a326d3304a42aafe634f0767038788c6d68b52564 | 286446 |
| violations_part7of10.parquet | 9907920 | 380f6ea59588527cd308f0ac4b398c0837c75b881c43e717fc97b8af990eec8f | 286446 |
| violations_part8of10.parquet | 9401273 | 1e2a1ac20a1a667bd99d465b5da22c0d0aa0c143b462bbf1fe2217578b5f93c8 | 286446 |
| violations_part9of10.parquet | 8888586 | 7c9116d328f0e78a360df3f9d59200ae9711c9b87184b87d39c5164560b34668 | 286446 |
| violations_part10of10.parquet | 9322205 | 78fd53cb577cc7e26e3765157f5bedcb9c6c01e1fb72dab3ed75082c5a3f8611 | 286439 |
| mines_prod_quarterly_part1of3.parquet | 6328309 | ac1f38896805cf575d509ca6d1e50c0ea1ffe5e1184079bc78901604f0b7b9e3 | 843022 |
| mines_prod_quarterly_part2of3.parquet | 7491060 | deabedb6528d9237774a6719dbcf2211b63c96367f815e49018bca6efeb24fcc | 843022 |
| mines_prod_quarterly_part3of3.parquet | 7405472 | da92acefcf91ed246da461aaf5470f0813eda36e5b8a2fdc5c44f490474586fe | 843020 |

## Excel (.xlsx) copies

Every table is also provided as .xlsx for readers without Python. These are convenience copies of the parquet files above:
- The stray double quotes MSHA puts around values were removed.
- A column is stored as numbers only when every value is numeric and none has a leading zero, so IDs such as MINE_ID keep their leading zeros as text.
- Large tables are split by row into parts under 20 MB, in original row order. Each part has its own header row.

Files ending in `_holdout` hold records from 2024 on; all others hold training records.

| File | Rows | Bytes | Source parquet |
|---|---|---|---|
| accidents_holdout.xlsx | 16714 | 5419401 | accidents_holdout.parquet |
| accidents_part1of6.xlsx | 51040 | 16648475 | accidents.parquet |
| accidents_part2of6.xlsx | 51040 | 16610485 | accidents.parquet |
| accidents_part3of6.xlsx | 51040 | 16622037 | accidents.parquet |
| accidents_part4of6.xlsx | 51040 | 16640311 | accidents.parquet |
| accidents_part5of6.xlsx | 51040 | 16628870 | accidents.parquet |
| accidents_part6of6.xlsx | 4249 | 1425442 | accidents.parquet |
| controller_operator_history.xlsx | 170645 | 11268921 | controller_operator_history.parquet |
| inspections_holdout_part1of2.xlsx | 91742 | 15964033 | inspections_holdout.parquet |
| inspections_holdout_part2of2.xlsx | 15295 | 2741963 | inspections_holdout.parquet |
| inspections_part10of13.xlsx | 86632 | 15889895 | inspections.parquet |
| inspections_part11of13.xlsx | 86632 | 15880959 | inspections.parquet |
| inspections_part12of13.xlsx | 86632 | 15903138 | inspections.parquet |
| inspections_part13of13.xlsx | 20187 | 3803879 | inspections.parquet |
| inspections_part1of13.xlsx | 86632 | 15898037 | inspections.parquet |
| inspections_part2of13.xlsx | 86632 | 15887942 | inspections.parquet |
| inspections_part3of13.xlsx | 86632 | 15901602 | inspections.parquet |
| inspections_part4of13.xlsx | 86632 | 15911373 | inspections.parquet |
| inspections_part5of13.xlsx | 86632 | 15866754 | inspections.parquet |
| inspections_part6of13.xlsx | 86632 | 15875690 | inspections.parquet |
| inspections_part7of13.xlsx | 86632 | 15894151 | inspections.parquet |
| inspections_part8of13.xlsx | 86632 | 15875943 | inspections.parquet |
| inspections_part9of13.xlsx | 86632 | 15903765 | inspections.parquet |
| mines_part1of2.xlsx | 78679 | 17368382 | mines.parquet |
| mines_part2of2.xlsx | 13465 | 2870826 | mines.parquet |
| mines_prod_quarterly_holdout.xlsx | 255586 | 14203881 | mines_prod_quarterly_holdout.parquet |
| mines_prod_quarterly_part10of14.xlsx | 180648 | 10211395 | mines_prod_quarterly.parquet |
| mines_prod_quarterly_part11of14.xlsx | 180648 | 10200983 | mines_prod_quarterly.parquet |
| mines_prod_quarterly_part12of14.xlsx | 180648 | 10206708 | mines_prod_quarterly.parquet |
| mines_prod_quarterly_part13of14.xlsx | 180648 | 10220477 | mines_prod_quarterly.parquet |
| mines_prod_quarterly_part14of14.xlsx | 180640 | 10222378 | mines_prod_quarterly.parquet |
| mines_prod_quarterly_part1of14.xlsx | 180648 | 8055754 | mines_prod_quarterly.parquet |
| mines_prod_quarterly_part2of14.xlsx | 180648 | 8956829 | mines_prod_quarterly.parquet |
| mines_prod_quarterly_part3of14.xlsx | 180648 | 10212703 | mines_prod_quarterly.parquet |
| mines_prod_quarterly_part4of14.xlsx | 180648 | 10215214 | mines_prod_quarterly.parquet |
| mines_prod_quarterly_part5of14.xlsx | 180648 | 10220843 | mines_prod_quarterly.parquet |
| mines_prod_quarterly_part6of14.xlsx | 180648 | 10220820 | mines_prod_quarterly.parquet |
| mines_prod_quarterly_part7of14.xlsx | 180648 | 10196934 | mines_prod_quarterly.parquet |
| mines_prod_quarterly_part8of14.xlsx | 180648 | 10216715 | mines_prod_quarterly.parquet |
| mines_prod_quarterly_part9of14.xlsx | 180648 | 10217826 | mines_prod_quarterly.parquet |
| orders_107a.xlsx | 3557 | 313338 | orders_107a.parquet |
| orders_107a_holdout.xlsx | 328 | 38281 | orders_107a_holdout.parquet |
| violations_holdout_part1of3.xlsx | 90156 | 17668264 | violations_holdout.parquet |
| violations_holdout_part2of3.xlsx | 90156 | 17780626 | violations_holdout.parquet |
| violations_holdout_part3of3.xlsx | 73291 | 14189732 | violations_holdout.parquet |
| violations_part10of33.xlsx | 88343 | 16696751 | violations.parquet |
| violations_part11of33.xlsx | 88343 | 16847925 | violations.parquet |
| violations_part12of33.xlsx | 88343 | 17181565 | violations.parquet |
| violations_part13of33.xlsx | 88343 | 17182466 | violations.parquet |
| violations_part14of33.xlsx | 88343 | 17281998 | violations.parquet |
| violations_part15of33.xlsx | 88343 | 17035247 | violations.parquet |
| violations_part16of33.xlsx | 88343 | 17390401 | violations.parquet |
| violations_part17of33.xlsx | 88343 | 17207849 | violations.parquet |
| violations_part18of33.xlsx | 88343 | 17477648 | violations.parquet |
| violations_part19of33.xlsx | 88343 | 17403937 | violations.parquet |
| violations_part1of33.xlsx | 88343 | 17189233 | violations.parquet |
| violations_part20of33.xlsx | 88343 | 17358466 | violations.parquet |
| violations_part21of33.xlsx | 88343 | 17644114 | violations.parquet |
| violations_part22of33.xlsx | 88343 | 17466999 | violations.parquet |
| violations_part23of33.xlsx | 88343 | 17348609 | violations.parquet |
| violations_part24of33.xlsx | 88343 | 17288371 | violations.parquet |
| violations_part25of33.xlsx | 88343 | 17011247 | violations.parquet |
| violations_part26of33.xlsx | 88343 | 17376212 | violations.parquet |
| violations_part27of33.xlsx | 88343 | 17123932 | violations.parquet |
| violations_part28of33.xlsx | 88343 | 17198524 | violations.parquet |
| violations_part29of33.xlsx | 88343 | 16903737 | violations.parquet |
| violations_part2of33.xlsx | 88343 | 17109919 | violations.parquet |
| violations_part30of33.xlsx | 88343 | 17142501 | violations.parquet |
| violations_part31of33.xlsx | 88343 | 17237957 | violations.parquet |
| violations_part32of33.xlsx | 88343 | 17325044 | violations.parquet |
| violations_part33of33.xlsx | 37477 | 7409447 | violations.parquet |
| violations_part3of33.xlsx | 88343 | 17181544 | violations.parquet |
| violations_part4of33.xlsx | 88343 | 17252173 | violations.parquet |
| violations_part5of33.xlsx | 88343 | 17269816 | violations.parquet |
| violations_part6of33.xlsx | 88343 | 17039814 | violations.parquet |
| violations_part7of33.xlsx | 88343 | 17197479 | violations.parquet |
| violations_part8of33.xlsx | 88343 | 17043819 | violations.parquet |
| violations_part9of33.xlsx | 88343 | 16795243 | violations.parquet |
