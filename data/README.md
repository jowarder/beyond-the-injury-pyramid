# Data

The raw data are public and large (about 320 MB zipped), so they are not copied here. This folder lists every input file with its size and SHA-256 so a replicator can confirm they hold the same snapshot the paper used.

| File | Contents |
|---|---|
| `DATA_MANIFEST_SHA256.csv` | Every input file: the seven MSHA zips as downloaded, the parquet files the pipeline derives from them, and the FRA rail file, with bytes, SHA-256 and source |
| `MANIFEST.csv` | The download record written by `code/01_download_and_lock.py` on 8 December 2026 (zip hashes, times, URLs) |
| `ACCESS_LOG.csv` | Every data read by the main pipeline: UTC time, file, SHA-256, git commit |
| `HOLDOUT_UNLOCKED.txt` | When and why the 2024+ holdout was unlocked (after tag `stage2-frozen`) |
| `definitions/` | MSHA field definition files for each table, as published with the data |
| `README_MSHA_DATA.md` | The original snapshot note. Its sections on split parts and .xlsx copies describe working copies that are not part of this package |

## Sources

**MSHA Open Government Data.** https://arlweb.msha.gov/OpenGovernmentData/DataSets/

| Zip | Contents |
|---|---|
| `Accidents.zip` | Accident and injury reports, including narratives |
| `MinesProdQuarterly.zip` | Hours worked and employees per mine-quarter |
| `Violations.zip` | Citations and orders |
| `Inspections.zip` | Inspection records |
| `Mines.zip` | Mine type, state, commodity |
| `OrdersIssued.zip` | 107(a) imminent-danger orders |
| `ControllerOperatorHistory.zip` | Operator and controller changes |

**FRA Rail Equipment Accident/Incident Data (Form 6180.54).** data.transportation.gov, dataset `85tf-25kj`, downloaded 17 December 2026, 48,546 rows for 2008 to September 2026. This one file (21 MB) is included at `cross_domain/data/` because the online dataset keeps changing.

Both sources are U.S. federal government data and are in the public domain.

## Snapshot caveat

MSHA updates these files regularly, so a fresh download will have a different SHA-256 from the manifest and slightly different 2024–2026 records. The pipeline will still run, but numbers may move a little. To reproduce the paper exactly, use the 8 December 2026 snapshot, which the authors can provide.

## Getting the files into place

`code/01_download_and_lock.py` downloads the zips, checks hashes, converts to parquet and splits off the holdout into `data/raw/` and `data/holdout_locked/`. To check files you already have:

```
sha256sum Accidents.zip            # Linux / macOS
certutil -hashfile Accidents.zip SHA256   # Windows
```
