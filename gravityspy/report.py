"""Turn saved runs into results/summary.md, figures and a list of glitches where both models disagree with the label.

python -m gravityspy.report --out results      (CPU only, needs no images)
"""
import argparse
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import confusion_matrix

from .experiments import ACCURACY, FOLDS, IMBALANCE, SCREEN
from .train import RARE_MAX_TRAIN, metrics

BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK, "axes.edgecolor": "#c2c2c2", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False, "axes.axisbelow": True,
                     "ytick.major.size": 0, "savefig.dpi": 200, "savefig.bbox": "tight"})


def load_runs(folder, name):
    """[(json result, npz arrays)] for every seed or fold of one method, in seed order."""
    runs = []
    for f in os.listdir(folder) if os.path.isdir(folder) else []:
        if f.endswith(".json") and f.rsplit("_s", 1)[0] == name:
            with open(os.path.join(folder, f)) as fh:
                r = json.load(fh)
            with np.load(os.path.join(folder, f[:-5] + ".npz")) as d:
                runs.append((r, {k: d[k].astype(np.float32) if "logp" in k else d[k] for k in d.files}))
    return sorted(runs, key=lambda r: r[0]["seed"])


def pm(values, scale=1.0, digits=4):
    v = np.asarray(values) * scale
    return f"{v.mean():.{digits}f}" + (f" ± {v.std(ddof=1):.{digits}f}" if len(v) > 1 else "")


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def ensemble(runs, split):
    """Average the probabilities of all seeds."""
    return np.log(np.mean([np.exp(a[f"{split}_logp"][a[f"{split}_clean"]]) for _, a in runs], 0) + 1e-9)


def macro_f1_from_cm(cm):
    tp = np.einsum("...ii->...i", cm)
    return (2 * tp / np.maximum(cm.sum(-1) + cm.sum(-2), 1)).mean(-1)


def paired_bootstrap(y, p_a, p_b, n=2000, seed=0):
    """95% interval of macro-F1(b) - macro-F1(a), resampling glitches."""
    rng, k = np.random.default_rng(seed), int(y.max()) + 1
    diffs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        cms = [np.bincount(y[i] * k + p[i], minlength=k * k).reshape(k, k) for p in (p_a, p_b)]
        diffs.append(macro_f1_from_cm(cms[1]) - macro_f1_from_cm(cms[0]))
    return np.percentile(diffs, [2.5, 97.5])


def screen_table(folder):
    rows, points = [], []
    base = load_runs(folder, "baseline")
    kinds = {**{c.name: "imbalance" for c in IMBALANCE}, **{c.name: "accuracy" for c in ACCURACY}}
    for cfg in SCREEN:
        runs = load_runs(folder, cfg.name)
        if not runs:
            continue
        get = lambda split, key: [r[split][key] for r, _ in runs]
        points.append((cfg.name, get("test_clean", "macro_f1")))
        rows.append([cfg.name, kinds.get(cfg.name, "reference"), len(runs), pm(get("val_clean", "macro_f1")),
                     pm(get("test_clean", "acc"), 100, 2) + "%", pm(get("test_clean", "macro_f1")),
                     pm(get("test_clean", "rare_f1")), pm(get("test", "macro_f1"))])
    return rows, points, base


def plot_screen(points, path):
    fig, ax = plt.subplots(figsize=(8, 0.36 * len(points) + 1.2))
    base = np.mean(dict(points)["baseline"])
    order = sorted(points, key=lambda p: np.mean(p[1]))
    ax.axvline(base, color=INK2, lw=1.5, ls=(0, (6, 4)), zorder=1)
    ax.text(base, len(order) - 0.35, f"baseline {base:.3f}", ha="center", va="bottom", color=INK2)
    for i, (_, v) in enumerate(order):
        ax.scatter(v, [i] * len(v), s=22, color="#9dc8f7", zorder=2)
        ax.scatter(np.mean(v), i, s=75, color=BLUE, edgecolor="white", lw=1.5, zorder=3)
    ax.set_yticks(range(len(order)), [n for n, _ in order])
    ax.set_xlabel("Clean test macro-F1 (large dot: mean, small dots: individual seeds)")
    ax.grid(axis="x", color=GRID, lw=0.8)
    fig.savefig(path)
    plt.close(fig)


def plot_per_class(classes, n, f_a, f_b, path):
    order = np.argsort(f_a)
    fig, ax = plt.subplots(figsize=(8, 7))
    for row, i in enumerate(order[::-1]):
        ax.plot([f_a[i], f_b[i]], [row, row], color="#c2c2c2", lw=2, zorder=1, solid_capstyle="round")
    rows = np.arange(len(order))
    ax.scatter(f_a[order[::-1]], rows, s=60, color=ORANGE, edgecolor="white", lw=1.5, label="baseline", zorder=2)
    ax.scatter(f_b[order[::-1]], rows, s=60, color=BLUE, edgecolor="white", lw=1.5, label="final", zorder=3)
    ax.set_yticks(rows, [f"{classes[i]} ({n[i]})" for i in order[::-1]])
    ax.set_xlabel("F1, cross-validation (number of glitches in brackets)")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 1.07), ncol=2)
    fig.savefig(path)
    plt.close(fig)


def plot_confusion(y, pred, classes, path):
    cm = confusion_matrix(y, pred, labels=range(len(classes)), normalize="true") * 100
    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(cm, cmap=LinearSegmentedColormap.from_list("b", ["#ffffff", "#84b9f3", BLUE, "#0e3d7e"]),
                   vmin=0, vmax=100)
    for i, j in zip(*np.where(cm >= 1)):
        ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center", fontsize=7,
                color="white" if cm[i, j] > 45 else INK)
    ax.set_xticks(range(len(classes)), classes, rotation=90)
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    fig.colorbar(im, shrink=0.6, label="% of the true class").outline.set_visible(False)
    fig.savefig(path)
    plt.close(fig)


def cv_section(out, classes, fig_dir):
    """Pool the held-out folds: every glitch is predicted once by a model that never saw it."""
    folder = os.path.join(out, "cv")
    a, b = load_runs(folder, "baseline"), load_runs(folder, "final")
    folds = sorted({x["seed"] for x, _ in a} & {x["seed"] for x, _ in b})
    if not folds:
        return ["Cross-validation has not been run.\n"]
    a, b = ([run for run in runs if run[0]["seed"] in folds] for runs in (a, b))
    idx = np.concatenate([np.load(os.path.join(folder, f"fold{k}_idx.npy")) for k in folds])
    y = np.concatenate([x["held_out_y"] for _, x in a])
    la, lb = (np.concatenate([x["held_out_logp"] for _, x in r]) for r in (a, b))
    pa, pb = la.argmax(1), lb.argmax(1)
    counts = np.bincount(y)
    ma, mb = metrics(la, y, counts * 0.7), metrics(lb, y, counts * 0.7)
    only_a, only_b = int(((pa == y) & (pb != y)).sum()), int(((pa != y) & (pb == y)).sum())
    lo, hi = paired_bootstrap(y, pa, pb)
    rows = [[n, f"{m['n_correct']} / {len(y)}", f"{m['acc']:.2%}", f"{m['macro_f1']:.4f}", f"{m['rare_f1']:.4f}"]
            for n, m in (("baseline", ma), ("final", mb))]
    fa, fb = np.array(ma["per_class_f1"]), np.array(mb["per_class_f1"])
    plot_per_class(classes, counts, fa, fb, os.path.join(fig_dir, "per_class_f1.png"))
    plot_confusion(y, pb, classes, os.path.join(fig_dir, "confusion.png"))

    with np.load(os.path.join(out, "glitch_ids.npz")) as d:
        if not np.array_equal(d["y"][idx], y):
            raise ValueError("cross-validation folds do not match glitch_ids.npz")
        ids = d["ids"][idx]
    conf = np.exp(lb.max(1))
    disagreements = [i for i in np.argsort(-conf) if pb[i] != y[i] and pa[i] == pb[i]][:100]
    with open(os.path.join(out, "disagreements.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["glitch_id", "dataset_label", "both_models_predict", "final_confidence"])
        w.writerows([ids[i], classes[y[i]], classes[pb[i]], f"{conf[i]:.3f}"] for i in disagreements)
    done = f"{len(folds)} of {FOLDS} folds finished, so {len(y)} glitches are scored." if len(folds) < FOLDS else \
        f"All {len(y)} usable glitches, each scored once by a model that never saw it."
    return [done, "", md_table(["", "Correct", "Accuracy", "Macro-F1", "Rare-class F1"], rows), "",
            f"- Macro-F1 change: {mb['macro_f1'] - ma['macro_f1']:+.4f} (95% bootstrap interval {lo:+.4f} to {hi:+.4f}).",
            f"- Final fixes {only_b} glitches the baseline gets wrong and breaks {only_a} it gets right.", "",
            md_table(["Class", "Glitches", "Baseline F1", "Final F1", "Change"],
                     [[classes[i], counts[i], f"{fa[i]:.3f}", f"{fb[i]:.3f}", f"{fb[i] - fa[i]:+.3f}"]
                      for i in np.argsort(counts)]), ""]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results")
    out = p.parse_args().out
    fig_dir = os.path.join(out, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    with open(os.path.join(out, "data_info.json")) as f:
        info = json.load(f)
    rows, points, base = screen_table(os.path.join(out, "screen"))
    if not base:
        raise SystemExit("no baseline runs yet")
    plot_screen(points, os.path.join(fig_dir, "screen.png"))
    text = ["# Experiment results", "", "Generated by `python -m gravityspy.report`. Values are mean ± standard "
            f"deviation over seeds. Rare classes have fewer than {RARE_MAX_TRAIN} training glitches.", "",
            "Scores use *clean* glitches unless marked all-test: not blank, and at least 4 s away from any glitch "
            "in an earlier split. `original` is the notebooks' recipe; every other method also drops blank "
            "training images. The clean test set has no Paired_Doves and only 2 Helix, so judge rare classes by the "
            "cross-validation.", "",
            md_table(["Split", "Glitches", "Blank", "Overlap an earlier split", "Clean"],
                     [[s, d["glitches"], d["blank"], d["overlap_earlier_split"], d["clean"]]
                      for s, d in info["splits"].items()]), "",
            "## Screening", "", md_table(["Method", "Type", "Seeds", "Val macro-F1", "Test accuracy",
                                          "Test macro-F1", "Test rare-class F1", "All-test macro-F1"], rows), "",
            "## Baseline vs final on the test set", ""]
    if os.path.exists(os.path.join(out, "final_config.json")):
        with open(os.path.join(out, "final_config.json")) as f:
            text += [f"`final` = baseline + {', '.join(json.load(f)['parts']) or 'nothing'}, chosen on validation "
                     "macro-F1 only.", ""]
    rows = []
    for name, runs in (("baseline", base), ("final", load_runs(os.path.join(out, "final"), "final"))):
        if not runs:
            continue
        counts = np.array(runs[0][0]["train_counts"])
        ens = metrics(ensemble(runs, "test"), runs[0][1]["test_y"][runs[0][1]["test_clean"]], counts)
        for label, ms in ((name, [r["test_clean"] for r, _ in runs]),
                          (f"{name}, {len(runs)}-seed ensemble", [ens])):
            rows.append([label, pm([m["acc"] for m in ms], 100, 2) + "%", pm([m["macro_f1"] for m in ms]),
                         pm([m["rare_f1"] for m in ms])])
    text += [md_table(["", "Test accuracy", "Test macro-F1", "Test rare-class F1"], rows), "",
             "## 5-fold cross-validation", "", *cv_section(out, info["classes"], fig_dir)]
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(text))
    print("\n".join(text))


if __name__ == "__main__":
    main()
