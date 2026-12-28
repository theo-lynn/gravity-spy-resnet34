"""The experiment suite.  python -m gravityspy.experiments --out results --cache /content/gs.npz

Stages (each skips runs that already have results, so an interrupted session can just be re-run):
  screen  every method below, 3 seeds each
  final   best imbalance method + every accuracy trick that helped, chosen on VALIDATION macro-F1 only
  cv      5-fold cross-validation of baseline vs final over all 7,967 glitches, so that rare classes are
          scored on every example they have instead of a handful of test images
"""
import argparse
import json
import os
from dataclasses import asdict, replace

import numpy as np
from sklearn.model_selection import StratifiedKFold

from .data import SPLITS, audit_splits, load_data
from .train import Config, train_run

BASE = Config()
IMBALANCE = [
    Config("weight_sqrt", weights="sqrt"),
    Config("weight_effective", weights="effective"),
    Config("weight_balanced", weights="balanced"),
    Config("weight_deferred", weights="balanced", drw_epoch=20),
    Config("oversample_sqrt", sampler="sqrt"),
    Config("oversample_balanced", sampler="balanced"),
    Config("focal", focal_gamma=2.0),
    Config("logit_adjust", logit_adjust=1.0),
]
ACCURACY = [
    Config("physical_shift", shift="physical"),
    Config("spec_mask", spec_mask=0.15),
    Config("mixup", mixup=0.2),
    Config("ema", ema=0.998),
]
BACKBONE = [Config("convnext_tiny", arch="convnext_tiny", lr=2e-4)]  # reference point, never in `final`
SCREEN = [BASE, *IMBALANCE, *ACCURACY, *BACKBONE]
SEEDS = (0, 1, 2)
FOLDS = 5


def screen_scores(out_dir, seeds=SEEDS):
    """{method: mean validation macro-F1}; methods missing a seed are left out."""
    scores = {}
    for cfg in SCREEN:
        paths = [os.path.join(out_dir, "screen", f"{cfg.name}_s{s}.json") for s in seeds]
        if all(os.path.exists(p) for p in paths):
            vals = []
            for p in paths:
                with open(p) as f:
                    vals.append(json.load(f)["val"]["macro_f1"])
            scores[cfg.name] = float(np.mean(vals))
    return scores


def choose_final(scores):
    """Combine the winners. Uses validation scores only; the test set plays no part."""
    missing = [c.name for c in [BASE, *IMBALANCE, *ACCURACY] if c.name not in scores]
    if missing:
        raise RuntimeError(f"finish the screen stage first; missing {missing}")
    best = max([BASE, *IMBALANCE], key=lambda c: scores[c.name])
    changes, parts = {}, []
    for cfg in [best] + [c for c in ACCURACY if scores[c.name] > scores["baseline"]]:
        diff = {k: v for k, v in asdict(cfg).items() if k != "name" and v != asdict(BASE)[k]}
        if diff:
            changes.update(diff)
            parts.append(cfg.name)
    return replace(BASE, name="final", **changes), parts


def run(stage, data, out_dir, seeds=SEEDS, log=print):
    train = (data["X_train"], data["y_train"])
    evals = {s: (data[f"X_{s}"], data[f"y_{s}"]) for s in ("val", "test")}
    if stage == "screen":
        for seed in seeds:                       # seed by seed, so a partial session is still a fair table
            for cfg in SCREEN:
                train_run(cfg, seed, train, evals, os.path.join(out_dir, "screen"), log=log)
        return
    choice = os.path.join(out_dir, "final_config.json")
    if os.path.exists(choice):                   # fixed once chosen
        with open(choice) as f:
            final = Config(**json.load(f)["config"])
    else:
        scores = screen_scores(out_dir, seeds)
        final, parts = choose_final(scores)
        with open(choice, "w") as f:
            json.dump({"parts": parts, "config": asdict(final), "val_macro_f1": scores}, f, indent=1)
        log(f"final = baseline + {parts}")
    if stage == "final":
        for seed in seeds:
            train_run(final, seed, train, evals, os.path.join(out_dir, "final"), save_weights=True, log=log)
        return
    X = np.concatenate([data[f"X_{s}"] for s in SPLITS])
    y = np.concatenate([data[f"y_{s}"] for s in SPLITS])
    folds = StratifiedKFold(FOLDS, shuffle=True, random_state=0).split(np.zeros(len(y)), y)
    for k, (tr, te) in enumerate(folds):
        for cfg in (BASE, final):
            train_run(cfg, k, (X[tr], y[tr]), {"held_out": (X[te], y[te])},
                      os.path.join(out_dir, "cv"), select="last", log=log)
        np.save(os.path.join(out_dir, "cv", f"fold{k}_idx.npy"), te)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=["screen", "final", "cv", "all"], default="all")
    p.add_argument("--out", default="results")
    p.add_argument("--cache", default="gravityspy_224.npz")
    p.add_argument("--data-dir", help="folder with the extracted PNGs; downloaded from Kaggle if omitted")
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    a = p.parse_args()
    data = load_data(a.cache, a.data_dir)
    os.makedirs(a.out, exist_ok=True)
    info = {"classes": data["classes"].tolist(), "splits": {s: len(data[f"y_{s}"]) for s in SPLITS},
            "leakage": audit_splits(data)}
    with open(os.path.join(a.out, "data_info.json"), "w") as f:
        json.dump(info, f, indent=1)
    np.savez_compressed(os.path.join(a.out, "glitch_ids.npz"),
                        ids=np.concatenate([data[f"ids_{s}"] for s in SPLITS]),
                        y=np.concatenate([data[f"y_{s}"] for s in SPLITS]))
    print(info["splits"], info["leakage"], flush=True)
    for stage in ("screen", "final", "cv") if a.stage == "all" else (a.stage,):
        run(stage, data, a.out, a.seeds, log=lambda s: print(s, flush=True))


if __name__ == "__main__":
    main()
