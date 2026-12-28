"""Download, index and preprocess the Gravity Spy spectrograms (same steps as the notebooks)."""
import csv
import glob
import os
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

DATASET = "tentotheminus9/gravity-spy-gravitational-waves"
DURATIONS = ("0.5", "1.0", "2.0", "4.0")
SPLITS = ("train", "val", "test")
IMG_SIZE = 224
OVERLAP_SECONDS = 4.0  # the widest window: closer glitches share part of their spectrograms
NAME_RE = re.compile(r"^(.*?)[_-]?(0\.5|1\.0|2\.0|4\.0)\.png$", re.I)
SPLIT_NAMES = {"train": "train", "training": "train", "val": "val", "valid": "val",
               "validation": "val", "test": "test"}


def split_of(path):
    for part in reversed(path.lower().split(os.sep)):
        if part in SPLIT_NAMES:
            return SPLIT_NAMES[part]
    return None


def index_files(data_dir):
    """Sorted list of (split, class, glitch_id, [4 paths]) for glitches that have all 4 durations."""
    groups = defaultdict(dict)
    for path in glob.glob(os.path.join(data_dir, "**", "*.png"), recursive=True):
        m = NAME_RE.match(os.path.basename(path))
        if m:
            cls = os.path.basename(os.path.dirname(path))
            groups[(split_of(path), cls, m.group(1))][m.group(2)] = path
    out = [(s, c, gid, [d[k] for k in DURATIONS])
           for (s, c, gid), d in groups.items() if all(k in d for k in DURATIONS)]
    if not out:
        raise FileNotFoundError(f"no complete glitches found under {data_dir}")
    if any(s is None for s, *_ in out):
        raise ValueError("some files are not inside a train/validation/test folder")
    return sorted(out)


def find_plot_box(rgb):
    """(left, top, right, bottom) of the coloured spectrogram, ignoring margins, text and colour bar."""
    sat = np.asarray(Image.fromarray(rgb).convert("HSV"))[..., 1] > 80

    def longest_run(frac, thresh=0.4):
        frac = np.convolve(frac, np.ones(9) / 9, mode="same")  # bridge thin grid lines
        best, start = (0, 0), None
        for i, g in enumerate(np.append(frac > thresh, False)):
            if g and start is None:
                start = i
            if not g and start is not None:
                if i - start > best[1] - best[0]:
                    best = (start, i)
                start = None
        return best

    c0, c1 = longest_run(sat.mean(0))
    r0, r1 = longest_run(sat[:, c0:c1].mean(1)) if c1 > c0 else (0, 0)
    h, w = sat.shape
    if (c1 - c0) < 0.3 * w or (r1 - r0) < 0.3 * h:  # detection failed: use the whole image
        return (0, 0, w, h)
    m = 3  # trim axis lines
    return (int(c0 + m), int(r0 + m), int(c1 - m), int(r1 - m))


def load_sample(paths, boxes):
    """4 PNG paths -> (4, H, W) uint8. `boxes` caches the crop box per image size."""
    chans = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        if im.size not in boxes:
            boxes[im.size] = find_plot_box(np.asarray(im))
        im = im.crop(boxes[im.size]).convert("L").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        chans.append(np.asarray(im))
    return np.stack(chans)


def load_metadata(data_dir):
    """{glitch id: (detector, GPS time)} from the CSV shipped with the images."""
    paths = glob.glob(os.path.join(data_dir, "**", "*metadata.csv"), recursive=True)
    if not paths:
        raise FileNotFoundError(f"no metadata CSV under {data_dir}")
    with open(paths[0], newline="") as f:
        return {r["gravityspy_id"]: (r["ifo"], float(r["event_time"])) for r in csv.DictReader(f)}


def overlap_groups(ifo, time):
    """Group number per glitch; glitches chained together by gaps under OVERLAP_SECONDS share one."""
    order = np.lexsort((time, ifo))
    ifo, time = np.asarray(ifo)[order], np.asarray(time)[order]
    new = np.r_[True, (ifo[1:] != ifo[:-1]) | (np.diff(time) >= OVERLAP_SECONDS)]
    groups = np.empty(len(order), int)
    groups[order] = np.cumsum(new) - 1
    return groups


def overlaps(ifo, time, ref_ifo, ref_time):
    """True for each glitch within OVERLAP_SECONDS of any reference glitch on the same detector."""
    out = np.zeros(len(time), bool)
    for name in np.unique(ifo):
        ref = np.sort(ref_time[ref_ifo == name])
        t = time[ifo == name]
        lo = np.searchsorted(ref, t - OVERLAP_SECONDS, side="right")
        out[ifo == name] = np.searchsorted(ref, t + OVERLAP_SECONDS, side="left") > lo
    return out


def add_quality_flags(data, meta):
    """Per split: `usable` (has a picture, and is not a second copy of another glitch) and `clean`
    (usable, and does not overlap a glitch from an earlier split, so it is a fair evaluation sample)."""
    seen_ifo, seen_time = np.array([], "<U2"), np.array([])
    for s in SPLITS:
        name = [i.split("_")[:2] for i in data[f"ids_{s}"].tolist()]  # H1_abc_spectrogram -> H1, abc
        ifo = np.array([meta[g][0] for _, g in name])
        time = np.array([meta[g][1] for _, g in name])
        flat = data[f"X_{s}"].reshape(len(ifo), -1)
        blank = flat.min(1) == flat.max(1)
        copy = np.array([d != meta[g][0] for d, g in name])  # file from a detector the metadata does not list
        data[f"ifo_{s}"], data[f"time_{s}"], data[f"blank_{s}"] = ifo, time, blank
        data[f"usable_{s}"] = ~blank & ~copy
        data[f"clean_{s}"] = data[f"usable_{s}"] & ~overlaps(ifo, time, seen_ifo, seen_time)
        seen_ifo, seen_time = np.r_[seen_ifo, ifo], np.r_[seen_time, time]


def load_data(cache, data_dir=None, workers=16):
    """Dict with X, y, ids and quality flags per split plus `classes`; built once, then read from `cache` (.npz)."""
    if not os.path.exists(cache):
        if data_dir is None:
            import kagglehub
            data_dir = kagglehub.dataset_download(DATASET)
        samples = index_files(data_dir)
        classes = sorted({c for _, c, _, _ in samples})
        arrays, boxes = {"classes": np.array(classes)}, {}
        load_sample(samples[0][3], boxes)  # detect the crop box before threads share it
        for split in SPLITS:
            items = [s for s in samples if s[0] == split]
            with ThreadPoolExecutor(workers) as ex:
                arrays[f"X_{split}"] = np.stack(list(ex.map(lambda s: load_sample(s[3], boxes), items)))
            arrays[f"y_{split}"] = np.array([classes.index(s[1]) for s in items])
            arrays[f"ids_{split}"] = np.array([s[2] for s in items])
        add_quality_flags(arrays, load_metadata(data_dir))
        os.makedirs(os.path.dirname(os.path.abspath(cache)), exist_ok=True)
        tmp = f"{cache}.tmp.npz"
        np.savez(tmp, **arrays)
        os.replace(tmp, cache)
    with np.load(cache) as d:
        return {k: d[k] for k in d.files}


def audit_splits(data):
    """Problems per split: blank pictures, and glitches overlapping one from an earlier split."""
    out = {}
    for s in SPLITS:
        blank, usable, clean = (data[f"{k}_{s}"] for k in ("blank", "usable", "clean"))
        per_class = {str(c): int((data[f"y_{s}"][blank] == i).sum()) for i, c in enumerate(data["classes"])}
        out[s] = {"glitches": len(blank), "blank": int(blank.sum()), "clean": int(clean.sum()),
                  "overlap_earlier_split": int((usable & ~clean).sum()),
                  "blank_per_class": {c: n for c, n in per_class.items() if n}}
    return out
