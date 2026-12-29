"""Build the data behind the demo page in docs/ from saved cross-validation predictions.

python -m gravityspy.demo --cache X.npz --data-dir <extracted Kaggle dataset>

Every prediction comes from the baseline fold that did not train on that glitch. Nothing is run live.
"""
import argparse
import csv
import glob
import json
import os
from datetime import datetime, timedelta

import numpy as np
from PIL import Image
from sklearn.metrics import f1_score

from .data import DURATIONS, SPLITS, index_files, load_data
from .report import load_runs

PER_CLASS = 4       # random glitches shown for each type
EXTRA_WRONG = 30    # plus this many random mistakes, because random picks are nearly all correct
LEAP_2017 = 1167264018   # GPS time of the last leap second: GPS is 17 s ahead of UTC before it, 18 s after


def held_out_predictions(data, results):
    """(ids, y, class log-probabilities) for every usable glitch, predicted by the fold that held it out."""
    ids, y = (np.concatenate([data[f"{k}_{s}"] for s in SPLITS]) for k in ("ids", "y"))
    folder = os.path.join(results, "cv")
    runs = load_runs(folder, "baseline")
    idx = np.concatenate([np.load(os.path.join(folder, f"fold{r['seed']}_idx.npy")) for r, _ in runs])
    if not np.array_equal(np.concatenate([a["held_out_y"] for _, a in runs]), y[idx]):
        raise ValueError("saved predictions do not match this dataset cache")
    return ids[idx], y[idx], np.concatenate([a["held_out_logp"] for _, a in runs])


def pick(y, wrong, rng):
    chosen = [i for c in range(y.max() + 1) for i in rng.choice(np.flatnonzero(y == c), PER_CLASS, replace=False)]
    rest = np.setdiff1d(np.flatnonzero(wrong), chosen)
    return sorted([*chosen, *rng.choice(rest, EXTRA_WRONG, replace=False)], key=lambda i: y[i])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="docs")
    a = p.parse_args()
    data = load_data(a.cache, a.data_dir)
    classes = [str(c) for c in data["classes"]]
    ids, y, logp = held_out_predictions(data, a.results)
    pred = logp.argmax(1)
    paths = {gid: files for _, _, gid, files in index_files(a.data_dir)}
    with open(glob.glob(os.path.join(a.data_dir, "**", "*metadata*.csv"), recursive=True)[0], newline="") as f:
        meta = {f"{r['ifo']}_{r['gravityspy_id']}": r for r in csv.DictReader(f)}

    os.makedirs(os.path.join(a.out, "img"), exist_ok=True)
    glitches = []
    for i in pick(y, pred != y, np.random.default_rng(0)):
        name = str(ids[i]).removesuffix("_spectrogram")
        m = meta[name]
        for width, path in zip(DURATIONS, paths[ids[i]]):
            im = Image.open(path).convert("RGB")
            im.crop((3, 3, im.width - 3, im.height - 3)).save(
                os.path.join(a.out, "img", f"{name}_{width}.webp"), quality=70, method=4)
        gps = float(m["event_time"])
        utc = datetime(1980, 1, 6) + timedelta(seconds=gps - (18 if gps >= LEAP_2017 else 17))
        top = np.argsort(-logp[i])[:5]
        glitches.append({"id": name, "label": int(y[i]), "utc": utc.strftime("%Y-%m-%d %H:%M:%S"),
                         "snr": round(float(m["snr"]), 1), "hz": round(float(m["peak_frequency"])),
                         "top": [[int(c), round(float(np.exp(logp[i, c])), 4)] for c in top]})
    f1 = f1_score(y, pred, average=None)
    out = {"total": len(y), "correct": int((pred == y).sum()), "macroF1": round(float(f1.mean()), 4),
           "classes": [{"name": c.replace("_", " "), "n": int((y == k).sum()), "f1": round(float(f1[k]), 3)}
                       for k, c in enumerate(classes)],
           "glitches": glitches}
    with open(os.path.join(a.out, "data.js"), "w") as f:   # a script, so the page also opens straight from disk
        f.write("const DATA = " + json.dumps(out).replace('{"id"', '\n{"id"').replace('{"name"', '\n{"name"') + ";\n")
    print(f"{len(glitches)} glitches, {sum(g['top'][0][0] != g['label'] for g in glitches)} of them wrong")


if __name__ == "__main__":
    main()
