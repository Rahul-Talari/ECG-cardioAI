"""Prepare the training data once: labelled table + one report image per ECG, packed in a zip."""

import os
import shutil
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .ecg_image import image_path, render_record
from .labels import build_table

TABLE_FILE = "ecg_table.csv"
IMAGES_ZIP = "ecg_images.zip"


def _render_one(args):
    record_path, out_path = args
    if not Path(out_path).exists():
        tmp = Path(str(out_path) + ".tmp.png")
        render_record(record_path).save(tmp, optimize=True)
        tmp.replace(out_path)
    return out_path


def prepare(raw_dir, work_dir, workers=None):
    """raw_dir holds ptb-xl/ and ptb-xl-plus/ (from download_dataset.py).

    Writes to work_dir: ecg_table.csv, ecg_images/ (PNG files) and ecg_images.zip.
    Safe to re-run: images that already exist are kept.
    """
    raw_dir, work_dir = Path(raw_dir), Path(work_dir)
    image_dir = work_dir / "ecg_images"
    image_dir.mkdir(parents=True, exist_ok=True)

    table = build_table(raw_dir / "ptb-xl", raw_dir / "ptb-xl-plus")
    table.to_csv(work_dir / TABLE_FILE)
    print(f"Table: {len(table):,} ECGs -> {work_dir / TABLE_FILE}")

    jobs = [(raw_dir / "ptb-xl" / fn, image_path(image_dir, ecg_id))
            for ecg_id, fn in table["filename"].items()]
    todo = [j for j in jobs if not j[1].exists()]
    print(f"Images: {len(jobs) - len(todo):,} already drawn, {len(todo):,} to draw ...")
    workers = workers or min(8, os.cpu_count() or 2)
    with ProcessPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(_render_one, todo, chunksize=64), 1):
            if i % 2000 == 0 or i == len(todo):
                print(f"  {i:,}/{len(todo):,}")

    zip_path = work_dir / IMAGES_ZIP
    tmp_zip = Path(str(zip_path) + ".part")
    with zipfile.ZipFile(tmp_zip, "w", zipfile.ZIP_STORED) as zf:  # PNGs are already compressed
        for _, out in jobs:
            zf.write(out, f"ecg_images/{out.name}")
    tmp_zip.replace(zip_path)
    print(f"Zip: {zip_path} ({zip_path.stat().st_size / 1e6:,.0f} MB)")
    return table


def unpack_images(prepared_dir, local_dir):
    """Copy the images zip from Drive and unpack it on the fast local disk (start of each session)."""
    prepared_dir, local_dir = Path(prepared_dir), Path(local_dir)
    image_dir = local_dir / "ecg_images"
    if image_dir.exists() and any(image_dir.iterdir()):
        return image_dir
    local_dir.mkdir(parents=True, exist_ok=True)
    local_zip = local_dir / IMAGES_ZIP
    shutil.copy(prepared_dir / IMAGES_ZIP, local_zip)
    with zipfile.ZipFile(local_zip) as zf:
        zf.extractall(local_dir)
    local_zip.unlink()
    return image_dir

