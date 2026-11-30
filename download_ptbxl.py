#!/usr/bin/env python3
"""
Download PTB-XL version 1.0.3 from the official PhysioNet repository.

Requirements:
    - Python 3.9+
    - boto3

Install the project dependencies:
    uv sync

Run:
    uv run python download_ptbxl.py

Optional:
    python download_ptbxl.py --output data/ptb-xl
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import shutil
import sys
import time
from pathlib import Path

import boto3
from botocore import UNSIGNED
from botocore.config import Config
from botocore.exceptions import BotoCoreError

S3_BUCKET = "physionet-open"
S3_PREFIX = "ptb-xl/1.0.3/"
VERSION_DIR = "1.0.3"
MAX_WORKERS = 32


def download_ptbxl(output_dir: Path) -> None:
    output_dir = output_dir.expanduser().resolve()
    dataset_dir = output_dir / VERSION_DIR
    dataset_dir.mkdir(parents=True, exist_ok=True)
    print("PTB-XL dataset downloader")
    print(f"Source : PhysioNet S3 ({S3_BUCKET}/{S3_PREFIX})")
    print(f"Version: {VERSION_DIR}")
    print(f"Target : {dataset_dir}")

    client = boto3.client(
        "s3",
        region_name="us-east-1",
        config=Config(
            signature_version=UNSIGNED,
            max_pool_connections=MAX_WORKERS,
            connect_timeout=20,
            read_timeout=120,
            retries={"max_attempts": 8, "mode": "adaptive"},
        ),
    )
    paginator = client.get_paginator("list_objects_v2")
    objects = [
        item
        for page in paginator.paginate(Bucket=S3_BUCKET, Prefix=S3_PREFIX)
        for item in page.get("Contents", [])
        if not item["Key"].endswith("/")
    ]
    if not objects:
        raise RuntimeError("PhysioNet returned no PTB-XL files.")

    def download_object(item: dict) -> bool:
        relative_path = item["Key"][len(S3_PREFIX):]
        destination = dataset_dir / relative_path
        if destination.is_file() and destination.stat().st_size == item["Size"]:
            return False

        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = destination.with_name(destination.name + ".part")
        for attempt in range(5):
            try:
                response = client.get_object(Bucket=S3_BUCKET, Key=item["Key"])
                with response["Body"] as body, temporary_path.open("wb") as file:
                    shutil.copyfileobj(body, file)
                if temporary_path.stat().st_size != item["Size"]:
                    raise IOError(f"Downloaded size mismatch for {item['Key']}")
                temporary_path.replace(destination)
                return True
            except (BotoCoreError, OSError) as error:
                temporary_path.unlink(missing_ok=True)
                if attempt == 4:
                    raise RuntimeError(f"Unable to download {item['Key']}") from error
                time.sleep(min(2**attempt, 30))
        raise RuntimeError(f"Unable to download {item['Key']}")

    print(f"\nChecking {len(objects)} files and downloading missing files...")
    downloaded = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(download_object, item) for item in objects]
        for completed, future in enumerate(as_completed(futures), start=1):
            downloaded += future.result()
            if completed % 1000 == 0 or completed == len(futures):
                print(
                    f"Checked {completed}/{len(futures)} files "
                    f"({downloaded} downloaded this run)."
                )

    required_files = [
        dataset_dir / "ptbxl_database.csv",
        dataset_dir / "scp_statements.csv",
    ]
    missing = [str(path) for path in required_files if not path.is_file()]

    if missing:
        raise RuntimeError(
            "The download command finished, but required metadata files "
            "were not found:\n  " + "\n  ".join(missing)
            + "\nCheck the download output and run the script again; "
              "wget's continue option can resume an interrupted download."
        )

    print("\nDownload completed and metadata files verified.")
    print(f"Dataset directory: {dataset_dir}")
    print(f"100 Hz signals   : {dataset_dir / 'records100'}")
    print(f"500 Hz signals   : {dataset_dir / 'records500'}")
    print("\nKeep the dataset version (1.0.3) and cite PhysioNet when using it.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download PTB-XL v1.0.3 from PhysioNet."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/ptb-xl"),
        help="Download directory (default: data/ptb-xl)",
    )
    args = parser.parse_args()

    try:
        download_ptbxl(args.output)
    except Exception as exc:
        print(f"\nError: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
