"""Download the data and trained networks from Zenodo and unpack them into this repository.

    python scripts/download_data.py                 # models.zip + data.zip
    python scripts/download_data.py --only models   # networks only (~0.14 GB)
    python scripts/download_data.py --keep-zip      # keep the archives after unpacking

After this, models/ and data/ are in place and all notebooks in notebooks/ run without further setup
(no wandb account needed). Each archive is checked against the MD5 checksum listed by Zenodo before unpacking.
"""
import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request
import zipfile

ZENODO_RECORD = "24715757"       # https://doi.org/10.5281/zenodo.24715757
ARCHIVES = ("models.zip", "data.zip")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HEADERS = {"User-Agent": "qucombrl-download/1.0"}
RETRIES, TIMEOUT = 6, 120                     # attempts per request, seconds per network operation


def _open(url, start=0):
    """urlopen with retries (Zenodo connections occasionally drop); start > 0 resumes via an HTTP Range request."""
    headers = dict(HEADERS, **({"Range": f"bytes={start}-"} if start else {}))
    for attempt in range(1, RETRIES + 1):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=TIMEOUT)
        except OSError as e:                  # URLError, SSL and socket errors
            if attempt == RETRIES:
                raise
            wait = 5 * attempt
            print(f"  connection problem ({e}); retrying in {wait} s ({attempt}/{RETRIES - 1})")
            time.sleep(wait)


def record_files(record):
    """{filename: (download url, md5, size)} of a published Zenodo record."""
    with _open(f"https://zenodo.org/api/records/{record}") as r:
        meta = json.load(r)
    files = meta["files"]
    if isinstance(files, dict):                       # newer API: {"entries": {...}} or {name: {...}}
        files = list(files.get("entries", files).values())
    out = {}
    for f in files:
        name = f.get("key") or f.get("filename")
        md5 = (f.get("checksum") or "").replace("md5:", "")
        links = f.get("links", {})
        url = links.get("content") or links.get("self") or f"https://zenodo.org/records/{record}/files/{name}?download=1"
        out[name] = (url, md5, int(f.get("size") or 0))
    return out


def download(url, path, size=0):
    """Download url to path; an interrupted download is resumed from where it stopped."""
    for attempt in range(1, RETRIES + 1):
        done = os.path.getsize(path) if os.path.exists(path) else 0
        if size and done >= size:
            break
        try:
            with _open(url, start=done) as r, open(path, "ab" if done else "wb") as fh:
                if done and r.status != 206:      # server ignored the Range request: start over
                    fh.truncate(0); done = 0
                while chunk := r.read(1 << 22):
                    fh.write(chunk)
                    done += len(chunk)
                    if size:
                        print(f"\r  {os.path.basename(path)}: {done / 1e9:5.2f} / {size / 1e9:.2f} GB", end="", flush=True)
            if not size or done >= size:
                break
        except OSError as e:
            if attempt == RETRIES:
                raise
            print(f"\n  download interrupted ({e}); resuming ({attempt}/{RETRIES - 1})")
            time.sleep(5 * attempt)
    print()


def md5sum(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--record", default=ZENODO_RECORD, help="Zenodo record id")
    ap.add_argument("--only", choices=("models", "data"), help="download just one of the two archives")
    ap.add_argument("--keep-zip", action="store_true", help="keep the downloaded archives")
    args = ap.parse_args()

    files = record_files(args.record)
    wanted = [a for a in ARCHIVES if args.only is None or a.startswith(args.only)]
    for name in wanted:
        if name not in files:
            sys.exit(f"{name} not found in Zenodo record {args.record} (files: {', '.join(files)})")
        url, md5, size = files[name]
        path = os.path.join(ROOT, name)
        if not (os.path.exists(path) and md5 and md5sum(path) == md5):
            print(f"downloading {name}")
            download(url, path, size)
        if md5 and md5sum(path) != md5:
            sys.exit(f"{name}: MD5 mismatch (download incomplete or corrupted); delete it and run again")
        print(f"unpacking {name} into {ROOT}")
        with zipfile.ZipFile(path) as z:
            for member in z.namelist():                # only the expected folders, never outside the repo
                if not member.startswith(("models/", "data/")) or ".." in member.split("/"):
                    sys.exit(f"{name}: unexpected path {member!r}, not unpacking")
            z.extractall(ROOT)
        if not args.keep_zip:
            os.remove(path)
    print("done: models/ and data/ are in place")


if __name__ == "__main__":
    main()
