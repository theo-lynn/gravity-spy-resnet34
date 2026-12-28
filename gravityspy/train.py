"""One training run. `Config()` with no arguments reproduces the baseline notebook's recipe.

Images live on the GPU as uint8 and are augmented there in batches, so the 2-core Colab CPU is not a
bottleneck. Every run saves its validation and test logits, so ensembles, test-time augmentation and
post-hoc logit adjustment can be studied afterwards without retraining.
"""
import json
import os
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from sklearn.metrics import f1_score

MEAN, STD = 0.449, 0.226  # ImageNet statistics averaged over RGB
MAX_SHIFT = 0.1           # time-shift augmentation, fraction of the image width
WINDOW_SECONDS = (0.5, 1.0, 2.0, 4.0)
TTA_SHIFTS = (-0.05, 0.0, 0.05)
RARE_MAX_TRAIN = 60       # a class is "rare" if it has fewer training glitches than this


@dataclass(frozen=True)
class Config:
    name: str = "baseline"
    # class imbalance
    weights: str = "none"        # loss weights: none | sqrt | balanced | effective
    sampler: str = "none"        # oversampling: none | sqrt | balanced
    drw_epoch: int = 0           # >0: apply `weights` only from this epoch on (deferred re-weighting)
    focal_gamma: float = 0.0
    logit_adjust: float = 0.0    # tau of the logit-adjusted loss (Menon et al. 2021)
    # general accuracy
    shift: str = "pixel"         # pixel: same pixel shift in all 4 windows | physical: same shift in seconds
    spec_mask: float = 0.0       # max width of one time and one frequency mask, as a fraction
    mixup: float = 0.0           # Beta(a, a) parameter
    ema: float = 0.0             # decay of the weight average
    arch: str = "resnet34"
    # recipe shared by every run
    epochs: int = 25
    lr: float = 1e-3
    weight_decay: float = 0.05
    label_smoothing: float = 0.1
    batch: int = 64
    pretrained: bool = True


def build_model(cfg, n_classes, in_chans=4):
    m = torchvision.models.get_model(cfg.arch, weights="DEFAULT" if cfg.pretrained else None)
    if hasattr(m, "conv1"):                      # ResNets
        parent, key, old = m, "conv1", m.conv1
        m.fc = nn.Linear(m.fc.in_features, n_classes)
    else:                                        # ConvNeXt
        parent, key, old = m.features[0], 0, m.features[0][0]
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n_classes)
    new = nn.Conv2d(in_chans, old.out_channels, old.kernel_size, old.stride, old.padding,
                    bias=old.bias is not None)
    with torch.no_grad():                        # averaged RGB filters, rescaled to keep activation size
        new.weight.copy_(old.weight.mean(1, keepdim=True).repeat(1, in_chans, 1, 1) * 3 / in_chans)
        if old.bias is not None:
            new.bias.copy_(old.bias)
    if key == 0:
        parent[0] = new
    else:
        setattr(parent, key, new)
    return m


def class_scheme(counts, scheme):
    """Per-class factor with training-set mean 1, used as a loss weight or a sampling weight."""
    counts = np.asarray(counts, dtype=np.float64)
    if scheme == "none":
        w = np.ones_like(counts)
    elif scheme == "balanced":                   # sklearn's class_weight="balanced"
        w = 1 / counts
    elif scheme == "sqrt":
        w = 1 / np.sqrt(counts)
    elif scheme == "effective":                  # effective number of samples (Cui et al. 2019)
        w = (1 - 0.999) / (1 - 0.999 ** counts)
    else:
        raise ValueError(f"unknown class scheme {scheme!r}")
    return torch.tensor(w * counts.sum() / (w * counts).sum(), dtype=torch.float32)


def shift_images(x, dx):
    """Shift each (C, H, W) image right by dx pixels, filling with 0. dx is (B,) or (B, C)."""
    b, c, h, w = x.shape
    dx = dx.view(b, -1, 1).expand(b, c, 1)
    src = torch.arange(w, device=x.device).view(1, 1, w) - dx
    valid = (src >= 0) & (src < w)
    out = x.gather(3, src.clamp(0, w - 1).unsqueeze(2).expand(b, c, h, w))
    return out * valid.unsqueeze(2)


def augment(x, cfg):
    """Time shift, plus optional masking. No flips or frequency shifts: they change what a glitch means."""
    b, c, h, w = x.shape
    frac = (torch.rand(b, 1, device=x.device) * 2 - 1) * MAX_SHIFT
    if cfg.shift == "physical":                  # one shift in seconds: 10% of 0.5 s is 1.25% of 4 s
        frac = frac * WINDOW_SECONDS[0] / torch.tensor(WINDOW_SECONDS, device=x.device)
    elif cfg.shift != "pixel":
        raise ValueError(f"unknown shift {cfg.shift!r}")
    x = shift_images(x, (frac * w).round().long())
    if cfg.spec_mask:
        fill = x.float().mean((2, 3), keepdim=True).to(x.dtype)
        for dim, size in ((3, w), (2, h)):
            width = torch.rand(b, 1, device=x.device) * cfg.spec_mask * size
            start = torch.rand(b, 1, device=x.device) * (size - width)
            pos = torch.arange(size, device=x.device).view(1, -1)
            mask = (pos >= start) & (pos < start + width)
            x = torch.where(mask.view(b, 1, 1, w) if dim == 3 else mask.view(b, 1, h, 1), fill, x)
    return x


def prep(x):
    x = x.float().div_(255).sub_(MEAN).div_(STD)
    return x.contiguous(memory_format=torch.channels_last)


def make_loss(cfg, weight, log_prior):
    def loss_fn(logits, y):
        logits = logits.float()
        if cfg.logit_adjust:
            logits = logits + cfg.logit_adjust * log_prior
        if not cfg.focal_gamma:
            return F.cross_entropy(logits, y, weight=weight, label_smoothing=cfg.label_smoothing)
        ce = F.cross_entropy(logits, y, weight=weight, label_smoothing=cfg.label_smoothing, reduction="none")
        pt = logits.softmax(1).gather(1, y[:, None])[:, 0]
        return ((1 - pt) ** cfg.focal_gamma * ce).sum() / weight[y].sum()
    return loss_fn


@torch.no_grad()
def predict(model, X, device, shifts=(0.0,), batch=256):
    """Mean log-probabilities over time shifts, as a (N, classes) float32 array."""
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        x = X[i:i + batch].to(device)
        total = 0
        for s in shifts:
            dx = torch.full((len(x),), round(s * x.shape[-1]), device=device)
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                logits = model(prep(shift_images(x, dx) if s else x))
            total = total + logits.float().log_softmax(1)
        out.append((total / len(shifts)).cpu())
    return torch.cat(out).numpy()


def metrics(logp, y, train_counts):
    pred, labels = logp.argmax(1), np.arange(len(train_counts))
    f1 = f1_score(y, pred, average=None, labels=labels, zero_division=0)
    rare = np.asarray(train_counts) < RARE_MAX_TRAIN
    return {"acc": float((pred == y).mean()), "macro_f1": float(f1.mean()),
            "rare_f1": float(f1[rare].mean()) if rare.any() else float("nan"),
            "n_correct": int((pred == y).sum()), "per_class_f1": [float(v) for v in f1]}


def train_run(cfg, seed, train, evals, out_dir, select="best", save_weights=False, device=None, log=print):
    """Train once and save metrics (.json) and predictions (.npz) to out_dir. Skips finished runs.

    train: (X, y). evals: {name: (X, y)}.
    select="best" keeps the epoch with the best accuracy on evals["val"], as the notebooks do.
    select="last" keeps the final epoch, for cross-validation, where no split is free to choose with.
    """
    run = f"{cfg.name}_s{seed}"
    path = os.path.join(out_dir, f"{run}.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    if select == "best" and "val" not in evals:
        raise ValueError('select="best" needs a "val" set')
    os.makedirs(out_dir, exist_ok=True)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)

    X, y = torch.as_tensor(train[0]).to(device), torch.as_tensor(train[1]).long().to(device)
    evals = {k: (torch.as_tensor(v[0]).to(device), np.asarray(v[1])) for k, v in evals.items()}
    n_classes = int(max(int(y.max()), *(v[1].max() for v in evals.values()))) + 1
    counts = np.bincount(np.asarray(train[1]), minlength=n_classes)
    if (counts == 0).any():
        raise ValueError("a class has no training samples")
    log_prior = torch.tensor(np.log(counts / counts.sum()), dtype=torch.float32, device=device)
    weight = class_scheme(counts, cfg.weights).to(device)
    flat = torch.ones_like(weight)

    model = build_model(cfg, n_classes).to(device).to(memory_format=torch.channels_last)
    ema = None
    if cfg.ema:
        ema = torch.optim.swa_utils.AveragedModel(
            model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(cfg.ema), use_buffers=True)
    steps = len(y) // cfg.batch
    if steps == 0:
        raise ValueError("fewer training samples than one batch")
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=cfg.epochs * steps, pct_start=0.15)
    amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    sample_w = class_scheme(counts, cfg.sampler).to(device)[y] if cfg.sampler != "none" else None

    history, best, best_state, t0 = [], None, None, time.time()
    for epoch in range(cfg.epochs):
        model.train()
        loss_fn = make_loss(cfg, weight if epoch >= cfg.drw_epoch else flat, log_prior)
        order = (torch.randperm(len(y), device=device) if sample_w is None
                 else torch.multinomial(sample_w, len(y), replacement=True))
        total = torch.zeros((), device=device)
        for i in range(steps):
            idx = order[i * cfg.batch:(i + 1) * cfg.batch]
            xb, yb = prep(augment(X[idx], cfg)), y[idx]
            if cfg.mixup:
                lam = float(np.random.default_rng([seed, epoch, i]).beta(cfg.mixup, cfg.mixup))
                perm = torch.randperm(len(yb), device=device)
                xb = lam * xb + (1 - lam) * xb[perm]
            with torch.autocast(device, dtype=torch.float16, enabled=amp):
                logits = model(xb)
            loss = loss_fn(logits, yb)
            if cfg.mixup:
                loss = lam * loss + (1 - lam) * loss_fn(logits, yb[perm])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            if ema:
                ema.update_parameters(model)
            total += loss.detach()
        final = ema.module if ema else model
        row = {"loss": total.item() / steps}
        if "val" in evals:
            m = metrics(predict(final, evals["val"][0], device), evals["val"][1], counts)
            row.update(val_acc=m["acc"], val_macro_f1=m["macro_f1"])
        history.append(row)
        if select == "last" or best is None or row["val_acc"] > best["val_acc"]:
            best = {"epoch": epoch + 1, **row}
            best_state = {k: v.detach().clone() for k, v in final.state_dict().items()}
        log(f"{run} epoch {epoch + 1:2d}/{cfg.epochs} " + " ".join(f"{k} {v:.4f}" for k, v in row.items()))

    model.load_state_dict(best_state)
    result = {"config": asdict(cfg), "seed": seed, "select": select, "best_epoch": best["epoch"],
              "seconds": round(time.time() - t0, 1), "train_counts": counts.tolist(), "history": history}
    arrays = {}
    for k, (Xe, ye) in evals.items():
        logp, tta = predict(model, Xe, device), predict(model, Xe, device, TTA_SHIFTS)
        result[k], result[f"{k}_tta"] = metrics(logp, ye, counts), metrics(tta, ye, counts)
        arrays.update({f"{k}_logp": logp.astype(np.float16), f"{k}_tta_logp": tta.astype(np.float16), f"{k}_y": ye})
    np.savez_compressed(os.path.join(out_dir, f"{run}.npz"), **arrays)
    if save_weights:
        torch.save({k: v.half() if v.is_floating_point() else v for k, v in best_state.items()},
                   os.path.join(out_dir, f"{run}.pt"))
    with open(path + ".tmp", "w") as f:          # the json marks the run as finished, so write it last
        json.dump(result, f, indent=1)
    os.replace(path + ".tmp", path)
    return result
