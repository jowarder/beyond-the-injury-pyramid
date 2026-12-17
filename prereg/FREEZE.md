# Stage 1 freeze record

Frozen 2026-12-08T21:28:02+00:00 by the annotated git tag `prereg-stage1`, before any MSHA record was downloaded.

SHA-256 of each frozen file (also in `FREEZE_MANIFEST.sha256`):

| File | SHA-256 |
| --- | --- |
| `prereg/PREREGISTRATION_STAGE1.md` | `97e1705f9ffcc67051f20bf382f84ef72e38c9d27f91bfe597200bde2df50eee` |
| `code/prompts.py` | `d744afec2bd3e85cde5dd5e9c9daa2b3082e12621309a2a337bb3fc922c83126` |
| `code/loader.py` | `c7cdee2cd7047ff039d392354dd5f13fc1653445a11d5fc5276f13b67be48e8d` |
| `code/01_download_and_lock.py` | `12408cd8f056c03b1cbf88fe44dd385966240bcd0d4c9a647cfcbf924c7406c8` |
| `code/02_build_panel.py` | `f20d3e50cb824737e8ee70a9eb0dd3b28d7d9cd7e8218c1feaa1729742f869a3` |
| `code/03_rule_primitives.py` | `b50dd816562c4c9c89f7d492b8272bf7cdfda5004312d67db39f806609ee3b91` |
| `code/06_text_window_features.py` | `b81013c6f2fb8d02bbb038823e83d6bb0361bb5aee3d490bbce52dd235bb1280` |

SHA-256 of `FREEZE_MANIFEST.sha256`: `65fc45602733ede151d56542e6bb54a519376be545b3dc533c662915860b3304`

**Public time-stamp.** That digest was submitted on 2026-12-08T21:28:02+00:00 to 3 OpenTimestamps calendar
server(s) (https://a.pool.opentimestamps.org, https://b.pool.opentimestamps.org, https://a.pool.eternitywall.com). The pending proof is `FREEZE_MANIFEST.sha256.ots`.
Calendars anchor submissions in the Bitcoin blockchain within hours; anyone can then run
`ots upgrade` and `ots verify FREEZE_MANIFEST.sha256.ots` (or use opentimestamps.org) to confirm the
manifest existed at that time. Only the hash leaves this computer.

**OSF deposit.** Pending; it needs the first author's OSF account. The deposit will upload the
same `PREREGISTRATION_STAGE1.md` (hash above) and cite this tag. Any difference is a deviation.

**Holdout lock.** Code and git (prereg Section 6.3). No encryption key exists.

Hashes are of the files exactly as stored in git (LF line endings). Reproduce with
`git show prereg-stage1:<file> | sha256sum`; a Windows working copy may show CRLF and a different hash.
