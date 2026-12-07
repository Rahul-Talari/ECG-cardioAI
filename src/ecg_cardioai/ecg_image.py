"""Read PTB-XL signals and draw them as 12-lead ECG report images.

Layout (standard printed ECG report, 25 mm/s and 10 mm/mV on ECG grid paper):

    I    | aVR | V1 | V4      each box shows 2.5 s
    II   | aVL | V2 | V5
    III  | aVF | V3 | V6
    II (rhythm strip, full 10 s)
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import config

LAYOUT = [["I", "aVR", "V1", "V4"], ["II", "aVL", "V2", "V5"], ["III", "aVF", "V3", "V6"]]
RHYTHM_LEAD = "II"
# Palette image: 0 = paper, 1 = small grid, 2 = big grid, 3 = ECG trace and text
PALETTE = [255, 255, 255, 250, 215, 215, 235, 150, 150, 0, 0, 0]


# ----------------------------------------------------------------------------- reading signals

def image_path(image_dir, ecg_id):
    """Where the report image of one ECG is stored, e.g. ecg_images/00042.png."""
    return Path(image_dir) / f"{int(ecg_id):05d}.png"


def read_record(record_path):
    """Read one WFDB record (path without extension). Returns (samples, 12) in millivolts."""
    record_path = Path(record_path)
    lines = [l for l in record_path.with_suffix(".hea").read_text().splitlines()
             if l.strip() and not l.startswith("#")]
    n_signals, n_samples = int(lines[0].split()[1]), int(lines[0].split()[3])
    gains, baselines = [], []
    for line in lines[1:1 + n_signals]:
        parts = line.split()
        if parts[1] != "16":
            raise ValueError(f"unsupported WFDB format {parts[1]} in {record_path}")
        gain_field = parts[2].split("/")[0]
        if "(" in gain_field:
            gain, baseline = gain_field.rstrip(")").split("(")
        else:
            gain, baseline = gain_field, parts[4]
        gains.append(float(gain) or 200.0)
        baselines.append(float(baseline))
    raw = np.fromfile(record_path.with_suffix(".dat"), dtype="<i2")
    raw = raw[: n_samples * n_signals].reshape(n_samples, n_signals).astype(np.float32)
    return (raw - np.array(baselines, np.float32)) / np.array(gains, np.float32)


# ----------------------------------------------------------------------------- drawing

@lru_cache(maxsize=4)
def _paper(height, width):
    """Empty ECG grid paper (cached)."""
    img = Image.new("P", (width, height), 0)
    img.putpalette(PALETTE)
    draw = ImageDraw.Draw(img)
    px_per_mm = width / 250.0  # 10 s x 25 mm/s = 250 mm across
    for i in range(int(width / px_per_mm) + 1):
        x = round(i * px_per_mm)
        draw.line([(x, 0), (x, height)], fill=2 if i % 5 == 0 else 1)
    for i in range(int(height / px_per_mm) + 1):
        y = round(i * px_per_mm)
        draw.line([(0, y), (width, y)], fill=2 if i % 5 == 0 else 1)
    return img


def _trace(draw, signal, x0, x1, y_mid, px_per_mv, half_height):
    signal = signal - np.median(signal)
    xs = np.linspace(x0, x1, len(signal))
    ys = np.clip(y_mid - signal * px_per_mv, y_mid - half_height, y_mid + half_height)
    draw.line(list(zip(xs.tolist(), ys.tolist())), fill=3, width=2, joint="curve")


def render(signal, size=config.RENDER_SIZE, fs=config.SAMPLING_RATE):
    """Draw a (samples, 12) signal in mV as a report image. Returns a PIL image (mode "P")."""
    height, width = size
    img = _paper(height, width).copy()
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    px_per_mm = width / 250.0
    px_per_mv = 10 * px_per_mm
    row_h = height / 4
    seg = signal.shape[0] // 4  # samples per 2.5 s box
    col_w = width / 4
    lead_index = {name: i for i, name in enumerate(config.LEADS)}

    for r, row in enumerate(LAYOUT):
        y_mid = (r + 0.5) * row_h
        for c, lead in enumerate(row):
            part = signal[c * seg:(c + 1) * seg, lead_index[lead]]
            _trace(draw, part, c * col_w + 2, (c + 1) * col_w - 2, y_mid, px_per_mv, row_h / 2 - 2)
            draw.text((c * col_w + 6, r * row_h + 4), lead, fill=3, font=font)
            if c:
                draw.line([(c * col_w, y_mid - 12), (c * col_w, y_mid + 12)], fill=3, width=2)
    y_mid = 3.5 * row_h
    _trace(draw, signal[:, lead_index[RHYTHM_LEAD]], 2, width - 2, y_mid, px_per_mv, row_h / 2 - 2)
    draw.text((6, 3 * row_h + 4), RHYTHM_LEAD, fill=3, font=font)
    return img


def render_record(record_path, size=config.RENDER_SIZE):
    return render(read_record(record_path), size=size)
