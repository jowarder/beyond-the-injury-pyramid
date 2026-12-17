"""Freeze the final specification under a git tag and time-stamp it publicly (OpenTimestamps), as for Stage 1.

Usage: python code/12_freeze.py <tag> <manifest-name>
Hashes are of the files as stored in git at HEAD (commit first). Writes prereg/<manifest-name>.sha256 and
.ots; the caller commits them and creates the annotated tag.
"""
import hashlib
import subprocess
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
CALENDARS = ["https://a.pool.opentimestamps.org", "https://b.pool.opentimestamps.org",
             "https://a.pool.eternitywall.com"]
MAGIC = b"\x00OpenTimestamps\x00\x00Proof\x00\xbf\x89\xe2\xe8\x84\xe8\x92\x94"


def main():
    tag, name = sys.argv[1], sys.argv[2]
    files = subprocess.check_output(["git", "-C", str(ROOT), "ls-files", "code", "prereg", "docs/REDESIGN.md"],
                                    text=True).split()
    files = [f for f in files if not f.endswith(".ots")]
    h = {f: hashlib.sha256(subprocess.check_output(["git", "-C", str(ROOT), "show", f"HEAD:{f}"])).hexdigest()
         for f in files}
    manifest = "".join(f"{h[f]}  {f}\n" for f in files)
    mpath = ROOT / "prereg" / f"{name}.sha256"
    mpath.write_bytes(manifest.encode())
    d = hashlib.sha256(manifest.encode()).digest()
    resp = []
    for cal in CALENDARS:
        try:
            r = requests.post(cal + "/digest", data=d, timeout=30,
                              headers={"Accept": "application/vnd.opentimestamps.v1", "User-Agent": "ots-client"})
            if r.ok:
                resp.append(r.content)
            print(cal, r.status_code)
        except requests.RequestException as e:
            print(cal, "error", e)
    body = b"".join((b"\xff" if i < len(resp) - 1 else b"") + c for i, c in enumerate(resp))
    (ROOT / "prereg" / f"{name}.sha256.ots").write_bytes(MAGIC + b"\x01\x08" + d + body)
    print(tag, "manifest sha256", d.hex(), "calendars", len(resp))


if __name__ == "__main__":
    main()
