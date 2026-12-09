"""Read PTB-XL signals and draw them as 12-lead ECG report images.

The picture looks like a standard printed ECG report on grid paper
(paper speed 25 mm per second, 10 mm per millivolt):

    I    | aVR | V1 | V4      each box shows 2.5 seconds
    II   | aVL | V2 | V5
    III  | aVF | V3 | V6
    II (rhythm strip: the full 10 seconds)
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import config

LAYOUT = [["I", "aVR", "V1", "V4"],
          ["II", "aVL", "V2", "V5"],
          ["III", "aVF", "V3", "V6"]]
RHYTHM_LEAD = "II"    # the long strip at the bottom

# The image stores only 4 colours, given by number (keeps the files small):
#   0 = paper (white), 1 = small grid (light pink), 2 = big grid (pink), 3 = trace and text (black)
PAPER, SMALL_GRID, BIG_GRID, INK = 0, 1, 2, 3
PALETTE = [255, 255, 255, 250, 215, 215, 235, 150, 150, 0, 0, 0]   # R,G,B for colours 0..3

PAPER_WIDTH_MM = 250.0   # 10 seconds x 25 mm per second


# ----------------------------------------------------------------------------- reading signals

def image_path(image_dir, ecg_id):
    """Where the picture of one ECG is stored, e.g. ecg_images/00042.png."""
    return Path(image_dir) / f"{int(ecg_id):05d}.png"


def read_record(record_path):
    """Read one PTB-XL recording (path without extension). Returns an array (samples, 12) in millivolts.

    A recording is two files in the WFDB format:
      .hea  a small text header: number of leads and samples, and how to turn numbers into millivolts
      .dat  the raw numbers (16-bit integers, all 12 leads side by side)
    """
    record_path = Path(record_path)
    header = [line for line in record_path.with_suffix(".hea").read_text().splitlines()
              if line.strip() and not line.startswith("#")]
    first = header[0].split()
    n_leads, n_samples = int(first[1]), int(first[3])

    # One header line per lead, e.g. "00001_lr.dat 16 1000.0(0)/mV 16 0 ...":
    # format "16", then gain (numbers per millivolt) and, in brackets, the baseline (zero level).
    gains, baselines = [], []
    for line in header[1:1 + n_leads]:
        parts = line.split()
        if parts[1] != "16":
            raise ValueError(f"unsupported WFDB format {parts[1]} in {record_path}")
        gain_text = parts[2].split("/")[0]            # "1000.0(0)/mV" -> "1000.0(0)"
        if "(" in gain_text:
            gain, baseline = gain_text.rstrip(")").split("(")
        else:
            gain, baseline = gain_text, parts[4]
        gains.append(float(gain) or 200.0)            # gain 0 means "use the default of 200"
        baselines.append(float(baseline))

    raw = np.fromfile(record_path.with_suffix(".dat"), dtype="<i2")
    raw = raw[: n_samples * n_leads].reshape(n_samples, n_leads).astype(np.float32)
    return (raw - np.array(baselines, np.float32)) / np.array(gains, np.float32)


# ----------------------------------------------------------------------------- drawing

@lru_cache(maxsize=4)
def _grid_paper(height, width):
    """Empty ECG grid paper: a thin line every 1 mm, a thicker one every 5 mm. Made once, then reused."""
    img = Image.new("P", (width, height), PAPER)
    img.putpalette(PALETTE)
    draw = ImageDraw.Draw(img)
    px_per_mm = width / PAPER_WIDTH_MM
    for i in range(int(width / px_per_mm) + 1):       # vertical lines
        x = round(i * px_per_mm)
        draw.line([(x, 0), (x, height)], fill=BIG_GRID if i % 5 == 0 else SMALL_GRID)
    for i in range(int(height / px_per_mm) + 1):      # horizontal lines
        y = round(i * px_per_mm)
        draw.line([(0, y), (width, y)], fill=BIG_GRID if i % 5 == 0 else SMALL_GRID)
    return img


def _draw_trace(draw, signal, x_start, x_end, y_middle, px_per_mv, max_height):
    """Draw one piece of signal as a black line between x_start and x_end, centred on y_middle."""
    signal = signal - np.median(signal)                # centre the wave on its own resting level
    xs = np.linspace(x_start, x_end, len(signal))
    ys = y_middle - signal * px_per_mv                 # higher voltage = higher on the page
    ys = np.clip(ys, y_middle - max_height, y_middle + max_height)   # stay inside its row
    draw.line(list(zip(xs.tolist(), ys.tolist())), fill=INK, width=2, joint="curve")


def render(signal, size=config.RENDER_SIZE, fs=config.SAMPLING_RATE):
    """Draw a (samples, 12) signal in millivolts as a report picture (PIL image)."""
    height, width = size
    img = _grid_paper(height, width).copy()
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    px_per_mm = width / PAPER_WIDTH_MM
    px_per_mv = 10 * px_per_mm                         # 10 mm per millivolt
    row_height = height / 4                            # 3 rows of boxes + 1 rhythm strip
    column_width = width / 4
    box_samples = signal.shape[0] // 4                 # 2.5 seconds of signal per box
    lead_number = {name: i for i, name in enumerate(config.LEADS)}
    max_height = row_height / 2 - 2

    # The 3 x 4 boxes: each column shows the next 2.5 seconds.
    for row, leads in enumerate(LAYOUT):
        y_middle = (row + 0.5) * row_height
        for col, lead in enumerate(leads):
            piece = signal[col * box_samples:(col + 1) * box_samples, lead_number[lead]]
            _draw_trace(draw, piece, col * column_width + 2, (col + 1) * column_width - 2,
                        y_middle, px_per_mv, max_height)
            draw.text((col * column_width + 6, row * row_height + 4), lead, fill=INK, font=font)
            if col > 0:                                # short divider line between boxes
                draw.line([(col * column_width, y_middle - 12), (col * column_width, y_middle + 12)],
                          fill=INK, width=2)

    # The rhythm strip: lead II for the full 10 seconds across the bottom.
    y_middle = 3.5 * row_height
    _draw_trace(draw, signal[:, lead_number[RHYTHM_LEAD]], 2, width - 2, y_middle, px_per_mv, max_height)
    draw.text((6, 3 * row_height + 4), RHYTHM_LEAD, fill=INK, font=font)
    return img


def render_record(record_path, size=config.RENDER_SIZE):
    """Read a recording and draw it in one step."""
    return render(read_record(record_path), size=size)
