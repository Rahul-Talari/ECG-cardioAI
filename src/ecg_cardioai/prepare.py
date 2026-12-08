"""Prepare the training data once.

What this file makes (in one folder):
    ecg_table.csv    one row per ECG: its class, train/val/test split and patient details
    ecg_images/      one ECG report picture (PNG) per ECG
    ecg_images.zip   the same pictures packed in one file, easy to copy to Google Drive

At the start of each Colab session, `unpack_images` copies the zip to the Colab machine
and unpacks it there, because reading thousands of small files straight from Drive is slow.
"""

import os
import shutil
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .ecg_image import image_path, render_record
from .labels import build_table

TABLE_FILE = "ecg_table.csv"
IMAGES_ZIP = "ecg_images.zip"


def prepare(raw_dir, work_dir, workers=None):
    """Build the table, draw all images and zip them.

    raw_dir  : folder with ptb-xl/ and ptb-xl-plus/ (made by download_dataset.py)
    work_dir : folder where the results are written
    workers  : how many images to draw at the same time (default: up to 8)

    Safe to run again: images that already exist are not drawn again.
    """
    raw_dir = Path(raw_dir)
    work_dir = Path(work_dir)
    image_dir = work_dir / "ecg_images"
    image_dir.mkdir(parents=True, exist_ok=True)

    # Step 1 – the table: which ECGs we use, their class and patient details.
    table = build_table(raw_dir / "ptb-xl", raw_dir / "ptb-xl-plus")
    table.to_csv(work_dir / TABLE_FILE)
    print(f"Table: {len(table):,} ECGs -> {work_dir / TABLE_FILE}")

    # Step 2 – the images: one picture per ECG.
    image_files = [image_path(image_dir, ecg_id) for ecg_id in table.index]
    record_files = [raw_dir / "ptb-xl" / name for name in table["filename"]]
    draw_images(record_files, image_files, workers)

    # Step 3 – the zip: all pictures in one file.
    zip_images(image_files, work_dir / IMAGES_ZIP)
    return table


def draw_images(record_files, image_files, workers=None):
    """Draw a picture for every ECG recording that does not have one yet."""
    to_draw = [(record, image)
               for record, image in zip(record_files, image_files)
               if not image.exists()]
    print(f"Images: {len(image_files) - len(to_draw):,} already drawn, {len(to_draw):,} to draw ...")

    # Draw several images at once (one per CPU core) to save time.
    workers = workers or min(8, os.cpu_count() or 2)
    with ProcessPoolExecutor(workers) as pool:
        for done, _ in enumerate(pool.map(_draw_one, to_draw, chunksize=64), start=1):
            if done % 2000 == 0 or done == len(to_draw):
                print(f"  {done:,}/{len(to_draw):,}")


def _draw_one(record_and_image):
    """Draw one ECG picture. Written under a temporary name first, so a crash never leaves half a file."""
    record_file, image_file = record_and_image
    if not image_file.exists():
        temp_file = Path(f"{image_file}.tmp.png")
        render_record(record_file).save(temp_file, optimize=True)
        temp_file.replace(image_file)


def zip_images(image_files, zip_path):
    """Pack all pictures into one zip file (no extra compression: PNGs are already compressed)."""
    temp_zip = Path(f"{zip_path}.part")
    with zipfile.ZipFile(temp_zip, "w", zipfile.ZIP_STORED) as zip_file:
        for image_file in image_files:
            zip_file.write(image_file, f"ecg_images/{image_file.name}")
    temp_zip.replace(zip_path)
    print(f"Zip: {zip_path} ({zip_path.stat().st_size / 1e6:,.0f} MB)")


def unpack_images(prepared_dir, local_dir):
    """Copy the images zip (e.g. from Google Drive) to a local folder and unpack it there.

    Returns the folder with the images. Does nothing if they are already unpacked.
    """
    prepared_dir = Path(prepared_dir)
    local_dir = Path(local_dir)
    image_dir = local_dir / "ecg_images"
    already_unpacked = image_dir.exists() and any(image_dir.iterdir())
    if already_unpacked:
        return image_dir

    local_dir.mkdir(parents=True, exist_ok=True)
    local_zip = local_dir / IMAGES_ZIP
    shutil.copy(prepared_dir / IMAGES_ZIP, local_zip)
    with zipfile.ZipFile(local_zip) as zip_file:
        zip_file.extractall(local_dir)
    local_zip.unlink()  # the zip is no longer needed once unpacked
    return image_dir
