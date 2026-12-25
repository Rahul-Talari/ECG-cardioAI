"""Download the trained models from the project's Google Drive folder.

The app calls this when models are missing in runs/, so nobody has to copy them by hand.
The Drive folder must stay shared as "Anyone with the link".

Can also be run on its own, from the project folder:
    python project_web_app/download_models.py
"""

import html
import re
import shutil
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# The folder MyDrive/ECG-cardioAI/runs
DRIVE_RUNS_FOLDER = "1qlx32Qp9Spbp-2VHp0ff4k18RUru5z_L"

# The files the app uses. Drive also holds bigger training files, which are not needed here.
WANTED = {"best_model.pt", "config.json", "feature_scaler.json", "history.csv", "test_metrics.json", "DONE"}

# Test scores that were calculated on the laptop and are not in Drive (EfficientNet-B0)
EXTRA_SCORES = Path(__file__).resolve().parent / "extra_test_scores"


def list_folder(folder_id):
    """{name: (kind, id)} for everything in a shared Drive folder; kind is "folder" or "file"."""
    url = f"https://drive.google.com/embeddedfolderview?id={folder_id}#list"
    with urllib.request.urlopen(url, timeout=30) as reply:
        page = reply.read().decode()
    items = {}
    for link, name in re.findall(r'href="(https://[^"]+)".*?flip-entry-title">([^<]+)<', page, flags=re.S):
        found = re.search(r"/(folders|file/d)/([\w-]+)", link)
        if found:
            items[html.unescape(name)] = ("folder" if found[1] == "folders" else "file", found[2])
    return items


def download_file(file_id, path):
    url = f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
    with urllib.request.urlopen(url, timeout=60) as reply:
        # Drive sends a web page instead of the file when the file is not shared or the limit is reached
        if "attachment" not in reply.headers.get("Content-Disposition", ""):
            raise OSError(f"Google Drive did not send {path.name}")
        with open(path, "wb") as f:
            shutil.copyfileobj(reply, f)
        size = reply.headers.get("Content-Length")
    if size and int(size) != path.stat().st_size:
        raise OSError(f"The download of {path.name} was cut off")


def download_run(name, folder_id, runs_dir):
    """Download one run. It appears in runs_dir only when all its files are complete."""
    files = {n: i for n, (kind, i) in list_folder(folder_id).items() if kind == "file" and n in WANTED}
    with tempfile.TemporaryDirectory(dir=runs_dir, prefix=".download_") as temp:
        run = Path(temp) / name
        run.mkdir()
        for file_name, file_id in files.items():
            download_file(file_id, run / file_name)
        scores = EXTRA_SCORES / f"{name}.json"
        if scores.exists() and "test_metrics.json" not in files:
            shutil.copy(scores, run / "test_metrics.json")
        run.rename(runs_dir / name)


def download_missing(runs_dir, progress=print):
    """Download every run that is in Drive but not in runs_dir. Runs already there are never changed."""
    runs_dir = Path(runs_dir)
    folders = {n: i for n, (kind, i) in list_folder(DRIVE_RUNS_FOLDER).items() if kind == "folder"}
    if not folders:
        raise OSError("The Google Drive folder is empty or no longer shared")
    runs_dir.mkdir(parents=True, exist_ok=True)
    missing = {n: i for n, i in folders.items() if not (runs_dir / n).exists()}
    with ThreadPoolExecutor(4) as pool:
        jobs = {n: pool.submit(download_run, n, i, runs_dir) for n, i in missing.items()}
        for k, (name, job) in enumerate(jobs.items(), 1):
            job.result()
            progress(f"{k} of {len(jobs)} downloaded: {name}")


if __name__ == "__main__":
    download_missing(Path(__file__).resolve().parent.parent / "runs")
    print("All models are ready.")
