"""Download the public manuals the evaluation was run on (docs/RESULTS.md) into data/raw/.

    python scripts/download_manuals.py            # DOE sourcebooks + demo SOP/logs, verified
    python scripts/download_manuals.py --dest DIR

Only official U.S. Department of Energy URLs are used. Every file is checked: it must start
with %PDF and match the expected size and SHA-256 (the exact editions the golden set was
labelled on). A mismatch deletes the download and exits with code 1, so a Docker build never
indexes an unexpected file.

The OSHA 3120 booklet (lockout/tagout) cannot be fetched automatically: osha.gov refuses
scripted downloads. The script verifies it if present and otherwise prints how to add it.
The defect SOP and synthetic maintenance logs are copied from data/sample_docs, as in the
evaluated corpus.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Manual:
    name: str
    url: str
    size: int
    sha256: str


MANUALS = [
    Manual("doe_motors.pdf",
           "https://www.energy.gov/sites/prod/files/2014/04/f15/amo_motors_sourcebook_web.pdf",
           2084385, "d4b8cf6ee742935767d5c902f68b10c94de7b74a74cc8d34da1938b8c0948369"),
    Manual("doe_pumps.pdf",
           "https://www.energy.gov/sites/prod/files/2014/05/f16/pump.pdf",
           3229105, "e8975ae00a5d74bfb9f1512f8b2cd85a56359f61d8109bbb18bfdc6d3eb52eb4"),
    Manual("doe_compressed_air.pdf",
           "https://www.energy.gov/sites/prod/files/2016/03/f30/Improving%20Compressed%20Air%20Sourcebook%20version%203.pdf",
           2740595, "3280284235b8daef10f7d9e6a21aada90d7b804b805cc9ef842903aeca009c22"),
]
OSHA = Manual("osha_3120_lockout.pdf", "https://www.osha.gov/sites/default/files/publications/OSHA3120.pdf",
              492525, "3ea7380fa10860417ed30720eaf8beb7a85d106e3dafb97b880001df6552767b")
SAMPLE_FILES = ["surface_defects_sop.md", "maintenance_logs.csv"]


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check(path: Path, m: Manual) -> str | None:
    """None if the file is the expected edition, else the reason it is not."""
    with path.open("rb") as f:
        if f.read(4) != b"%PDF":
            return "not a PDF"
    if path.stat().st_size != m.size:
        return f"size {path.stat().st_size} != {m.size}"
    digest = sha256_of(path)
    return None if digest == m.sha256 else f"sha256 {digest} != {m.sha256}"


def download(m: Manual, dest: Path, client: httpx.Client) -> bool:
    target = dest / m.name
    if target.exists() and check(target, m) is None:
        print(f"ok        {m.name} (already present, sha256 {m.sha256})")
        return True
    tmp = target.with_suffix(".part")
    try:
        with client.stream("GET", m.url) as resp:
            resp.raise_for_status()
            with tmp.open("wb") as f:
                for block in resp.iter_bytes():
                    f.write(block)
    except httpx.HTTPError as exc:
        tmp.unlink(missing_ok=True)
        print(f"FAILED    {m.name}: {exc}")
        return False
    problem = check(tmp, m)
    if problem:
        tmp.unlink()
        print(f"REJECTED  {m.name}: {problem} (not the edition the evaluation used)")
        return False
    tmp.replace(target)
    print(f"verified  {m.name} ({m.size} bytes, sha256 {m.sha256})")
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dest", type=Path, default=ROOT / "data" / "raw")
    ap.add_argument("--no-samples", action="store_true", help="do not copy the demo SOP and logs")
    args = ap.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)

    with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(120.0, connect=15.0),
                      headers={"User-Agent": "forgemind-manual-downloader/1.0"}) as client:
        ok = all([download(m, args.dest, client) for m in MANUALS])

    if not args.no_samples:
        for name in SAMPLE_FILES:
            if not (args.dest / name).exists():
                shutil.copy2(ROOT / "data" / "sample_docs" / name, args.dest / name)
            print(f"ok        {name} (demo file from data/sample_docs)")

    osha = args.dest / OSHA.name
    if osha.exists():
        problem = check(osha, OSHA)
        print(f"ok        {OSHA.name} (verified)" if problem is None else f"WARNING   {OSHA.name}: {problem}")
    else:
        print(f"\nMISSING   {OSHA.name}: osha.gov blocks scripted downloads, so add it by hand:\n"
              f"  1. open {OSHA.url} in a browser and save it as {osha}\n"
              f"  2. expected size {OSHA.size} bytes, sha256 {OSHA.sha256}\n"
              f"  3. for a Hugging Face Space, commit it to the Space repo at data/raw/{OSHA.name} (git lfs);\n"
              f"     the Docker build copies data/raw and verifies it\n"
              f"  Without it the 6 lockout/tagout questions in eval/golden_real.jsonl cannot be answered.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
