#!/usr/bin/env python3
"""Download the project dataset: PTB-XL v1.0.3 + PTB-XL+ v1.0.1 (PhysioNet, CC BY 4.0).

What is downloaded (only the parts the project uses, about 0.8 GB on disk):

    dataset/ptb-xl/
        ptbxl_database.csv      one row per ECG: patient details, labels, official folds
        scp_statements.csv      meaning of every diagnosis / rhythm code
        LICENSE.txt
        records100/             21,799 ECG signals, 12 leads, 10 s, 100 Hz (WFDB .hea + .dat)

    dataset/ptb-xl-plus/
        features/12sl_features.csv       machine measurements (GE 12SL algorithm)
        features/unig_features.csv       machine measurements (Philips Uni-G algorithm)
        features/ecgdeli_features.csv    machine measurements (open-source ECGDeli)
        features/feature_description.csv meaning of every feature column
        LICENSE.txt

How it works:
- PTB-XL is published as one 1.8 GB zip. The 100 Hz signals sit together in one part
  of it, so the script reads only that part (about 0.4 GB) straight from the zip on
  PhysioNet's server, without downloading the 500 Hz signals or saving the zip.
- Every file is checked against the SHA-256 hash published by PhysioNet.
- Files that already exist and are valid are skipped, so the script can be stopped
  and re-run safely; it continues where it stopped.

Usage (no extra packages needed; Python 3.9+):

    python3 download_dataset.py                       # into ./dataset
    python3 download_dataset.py --output /content/drive/MyDrive/ECG-cardioAI/dataset   # Colab + Drive

Please cite when using the data:
    Wagner, P., et al. (2020). PTB-XL, a large publicly available electrocardiography
    dataset. Scientific Data, 7, 154. https://doi.org/10.1038/s41597-020-0495-6
    Strodthoff, N., et al. (2023). PTB-XL+, a comprehensive electrocardiographic feature
    dataset. Scientific Data, 10, 279. https://doi.org/10.1038/s41597-023-02153-8
"""

import argparse
import hashlib
import io
import sys
import time
import urllib.error
import urllib.request
import zipfile
from collections import OrderedDict
from pathlib import Path

# PhysioNet serves its open datasets from this AWS S3 mirror (physionet.org redirects here).
S3 = "https://physionet-open.s3.amazonaws.com"

PTBXL_VERSION = "1.0.3"
PTBXL_ZIP_URL = f"{S3}/ptb-xl/ptb-xl-{PTBXL_VERSION}.zip"
PTBXL_SUMS_URL = f"{S3}/ptb-xl/{PTBXL_VERSION}/SHA256SUMS.txt"
PTBXL_TOP_FILES = ("ptbxl_database.csv", "scp_statements.csv", "LICENSE.txt")
PTBXL_RECORDS = "records100/"

PLUS_VERSION = "1.0.1"
PLUS_BASE_URL = f"{S3}/ptb-xl-plus/{PLUS_VERSION}"
# SHA-256 hashes from PhysioNet's SHA256SUMS.txt for PTB-XL+ v1.0.1 (that file is very
# large because of the fiducial-point files we do not need, so the hashes are kept here).
PLUS_FILES = {
    "LICENSE.txt": "9a78e7f22742dde9f66ae235ec793ba2212019dc4d0ced75c4da09ced0b35fb2",
    "features/12sl_features.csv": "cd805ec672c305d0d5079bb87c83d629b91cf3534ce18d3717a960998d5e8b29",
    "features/unig_features.csv": "f95ab01df5c9ed329485fd811578f0c39eabb0667a36ec37c7dda427d9d8f5a5",
    "features/ecgdeli_features.csv": "84143735682f727201cc7f2825c047f98898f9756c6a21729af993b516221556",
    "features/feature_description.csv": "5d8358c3b1ec7315adadc4b6dfe9f25a6f9a7c1a870e8ccb911bc59c662eed3b",
}

USER_AGENT = "ecg-cardioai-dataset-downloader"
RETRIES = 6
CHUNK = 16 * 1024 * 1024  # bytes fetched per request when reading the remote zip


# --------------------------------------------------------------------------- helpers

def open_url(url, start=None, end=None):
    """Open a URL (optionally a byte range), retrying with a growing pause on errors."""
    headers = {"User-Agent": USER_AGENT}
    if start is not None:
        headers["Range"] = f"bytes={start}-" if end is None else f"bytes={start}-{end}"
    for attempt in range(1, RETRIES + 1):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as err:
            if isinstance(err, urllib.error.HTTPError) and err.code in (403, 404, 416):
                raise
            if attempt == RETRIES:
                raise
            wait = 2 ** attempt
            print(f"    network error ({err}); retrying in {wait} s ...")
            time.sleep(wait)


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def is_valid(path, expected_sha):
    return path.is_file() and sha256_of(path) == expected_sha


def write_atomic(path, data):
    """Write to a temporary file first, so a half-written file never looks finished."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)


def download_file(url, path, expected_sha):
    """Download one file with resume support (.part file) and verify its hash."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    for attempt in range(1, RETRIES + 1):
        have = part.stat().st_size if part.exists() else 0
        try:
            with open_url(url, start=have if have else None) as resp:
                if have and resp.status != 206:  # server ignored the range: start again
                    have = 0
                with open(part, "ab" if have else "wb") as out:
                    while block := resp.read(1024 * 1024):
                        out.write(block)
            break
        except urllib.error.HTTPError as err:
            if err.code == 416:  # .part is already complete (or corrupt): check below
                break
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError) as err:
            if attempt == RETRIES:
                raise
            print(f"    connection dropped ({err}); resuming ...")
            time.sleep(2 ** attempt)
    if sha256_of(part) != expected_sha:
        part.unlink()
        raise RuntimeError(f"hash mismatch for {path.name}; the bad copy was removed, please re-run")
    part.replace(path)


class RemoteZipFile(io.RawIOBase):
    """Read-only, seekable view of a file on a web server, fetched in large chunks.

    zipfile can read individual members through it, so only the needed parts of the
    zip are downloaded. Recently used chunks are cached in memory.
    """

    def __init__(self, url, cache_chunks=4):
        super().__init__()
        self.url = url
        with open_url(url, start=0, end=0) as resp:
            self.size = int(resp.headers["Content-Range"].split("/")[1])
        self.pos = 0
        self.cache = OrderedDict()
        self.cache_chunks = cache_chunks
        self.bytes_fetched = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def _chunk(self, index):
        if index in self.cache:
            self.cache.move_to_end(index)
            return self.cache[index]
        start = index * CHUNK
        end = min(start + CHUNK, self.size) - 1
        for attempt in range(1, RETRIES + 1):
            try:
                with open_url(self.url, start=start, end=end) as resp:
                    data = resp.read()
                if len(data) == end - start + 1:
                    break
                raise ConnectionError("incomplete chunk")
            except (urllib.error.URLError, TimeoutError, ConnectionError) as err:
                if attempt == RETRIES:
                    raise
                print(f"    network error ({err}); retrying ...")
                time.sleep(2 ** attempt)
        self.bytes_fetched += len(data)
        self.cache[index] = data
        if len(self.cache) > self.cache_chunks:
            self.cache.popitem(last=False)
        return data

    def read(self, n=-1):
        if n is None or n < 0 or n > self.size - self.pos:
            n = self.size - self.pos
        parts = []
        while n > 0:
            chunk = self._chunk(self.pos // CHUNK)
            offset = self.pos % CHUNK
            piece = chunk[offset:offset + n]
            parts.append(piece)
            self.pos += len(piece)
            n -= len(piece)
        return b"".join(parts)

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)


# --------------------------------------------------------------------------- PTB-XL

def download_ptbxl(out_dir):
    print(f"\n[PTB-XL v{PTBXL_VERSION}] -> {out_dir}")

    print("  Fetching the official SHA-256 list ...")
    with open_url(PTBXL_SUMS_URL) as resp:
        sums = {}
        for line in resp.read().decode().splitlines():
            digest, name = line.split(maxsplit=1)
            sums[name] = digest
    wanted = sorted(n for n in sums if n in PTBXL_TOP_FILES or n.startswith(PTBXL_RECORDS))
    print(f"  {len(wanted):,} files needed (3 tables + {len(wanted) - 3:,} signal files)")

    print("  Checking files already on disk ...")
    missing = [n for n in wanted if not is_valid(out_dir / n, sums[n])]
    if not missing:
        print("  All files present and valid - nothing to download.")
        return len(wanted), 0
    print(f"  {len(wanted) - len(missing):,} already valid, {len(missing):,} to download")

    remote = RemoteZipFile(PTBXL_ZIP_URL)
    with zipfile.ZipFile(remote) as zf:
        # Zip members look like "<top folder>/records100/00000/00001_lr.dat".
        members = {}
        for info in zf.infolist():
            _, _, rel = info.filename.partition("/")
            members[rel] = info
        # Read in zip order, so the chunked reader moves forward through the file.
        missing.sort(key=lambda n: members[n].header_offset)
        bad = []
        for i, name in enumerate(missing, 1):
            data = zf.read(members[name])  # zipfile also checks the CRC
            if hashlib.sha256(data).hexdigest() != sums[name]:
                bad.append(name)
                continue
            write_atomic(out_dir / name, data)
            if i % 2000 == 0 or i == len(missing):
                print(f"    {i:,}/{len(missing):,} files  ({remote.bytes_fetched / 1e6:,.0f} MB downloaded)")
    if bad:
        raise RuntimeError(f"{len(bad)} files failed the hash check, e.g. {bad[:3]}; please re-run")
    return len(wanted), len(missing)


# --------------------------------------------------------------------------- PTB-XL+

def download_ptbxl_plus(out_dir):
    print(f"\n[PTB-XL+ v{PLUS_VERSION}] -> {out_dir}")
    fetched = 0
    for name, digest in PLUS_FILES.items():
        path = out_dir / name
        if is_valid(path, digest):
            print(f"  {name}: already valid")
            continue
        print(f"  {name}: downloading ...")
        download_file(f"{PLUS_BASE_URL}/{name}", path, digest)
        fetched += 1
    return len(PLUS_FILES), fetched


# --------------------------------------------------------------------------- main

def folder_size_mb(folder):
    return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()) / 1e6


def main():
    parser = argparse.ArgumentParser(description="Download PTB-XL + PTB-XL+ (only the parts this project uses).")
    parser.add_argument("--output", default="dataset", help="target folder (default: ./dataset)")
    parser.add_argument("--skip-ptbxl", action="store_true", help="do not download PTB-XL")
    parser.add_argument("--skip-plus", action="store_true", help="do not download PTB-XL+")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # show progress immediately (e.g. in Colab logs)

    out = Path(args.output).expanduser().resolve()
    start = time.time()
    results = {}
    try:
        if not args.skip_ptbxl:
            results["PTB-XL"] = (download_ptbxl(out / "ptb-xl"), out / "ptb-xl")
        if not args.skip_plus:
            results["PTB-XL+"] = (download_ptbxl_plus(out / "ptb-xl-plus"), out / "ptb-xl-plus")
    except KeyboardInterrupt:
        print("\nStopped. Run the script again to continue where it stopped.")
        sys.exit(1)
    except Exception as err:  # noqa: BLE001 - show a short, readable message
        print(f"\nERROR: {err}\nRun the script again to retry; finished files are kept.")
        sys.exit(1)

    print("\nSummary")
    for label, ((total, fetched), folder) in results.items():
        print(f"  {label:8} {total:>6,} files verified ({fetched:,} downloaded now), "
              f"{folder_size_mb(folder):,.0f} MB in {folder}")
    print(f"  Done in {(time.time() - start) / 60:.1f} min. All files match PhysioNet's SHA-256 hashes.")


if __name__ == "__main__":
    main()
