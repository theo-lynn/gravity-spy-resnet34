"""Fast CPU checks on synthetic data: no download, no pretrained weights."""
import json
from dataclasses import replace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from gravityspy import data as D
from gravityspy import experiments as E
from gravityspy import report as R
from gravityspy import train as T

FAST = dict(arch="resnet18", pretrained=False, epochs=1, batch=8)


def toy(n=(20, 8, 4), size=32, seed=0):
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(len(n)), n)
    X = rng.integers(0, 60, (len(y), 4, size, size), dtype=np.uint8)
    for i, c in enumerate(y):
        X[i, :, 8 * c:8 * c + 8] += 150            # each class has its own bright frequency band
    return X, y


def test_index_and_load(tmp_path):
    for split in ("train", "validation", "test"):
        for cls in ("Blip", "Whistle"):
            d = tmp_path / split / split / cls
            d.mkdir(parents=True)
            for g in ("H1_abc", "L1_def"):
                for dur in D.DURATIONS:
                    im = Image.fromarray(np.full((48, 60, 3), (68, 1, 84), np.uint8))
                    im.save(d / f"{g}{split}_spectrogram_{dur}.png")
    (tmp_path / "train" / "train" / "Blip" / "H1_partial_spectrogram_0.5.png").write_bytes(b"")
    data = D.load_data(str(tmp_path / "cache.npz"), str(tmp_path))
    assert data["classes"].tolist() == ["Blip", "Whistle"]
    assert data["X_train"].shape == (4, 4, 224, 224)
    assert data["y_test"].tolist() == [0, 0, 1, 1]
    audit = D.audit_splits(data)
    assert audit["train/test"] == {"same_id": 0, "same_pixels": 1}


def test_shift_moves_time_axis_only():
    x = torch.zeros(1, 4, 5, 10, dtype=torch.uint8)
    x[..., 2, 4] = 9
    out = T.shift_images(x, torch.tensor([[3]]))
    assert (out[0, :, 2, 7] == 9).all() and out.sum() == 36
    out = T.shift_images(x, torch.tensor([[-4, 0, 1, 5]]))
    assert [int(out[0, c, 2].argmax()) for c in range(4)] == [0, 4, 5, 9]


def test_physical_shift_scales_with_window():
    x = torch.zeros(64, 4, 1, 400, dtype=torch.uint8)
    x[..., 200] = 1
    moved = T.augment(x, T.Config(shift="physical"))[:, :, 0].float().argmax(-1) - 200
    assert moved[:, 0].abs().max() > 20 and moved[:, 0].abs().max() <= 40
    assert ((moved[:, 0] / 8 - moved[:, 3]).abs() <= 0.6).all()


def test_spec_mask_stays_within_limit():
    x = torch.randint(100, 200, (8, 4, 40, 40), dtype=torch.uint8)
    torch.manual_seed(0)
    plain = T.augment(x, T.Config())
    torch.manual_seed(0)
    masked = T.augment(x, T.Config(spec_mask=0.25))
    changed = (plain != masked).float().mean((1, 2, 3))
    assert changed.max() > 0 and changed.max() <= 1 - 0.7 ** 2


@pytest.mark.parametrize("scheme", ["sqrt", "balanced", "effective"])
def test_class_scheme(scheme):
    counts = np.array([1000, 100, 10])
    w = T.class_scheme(counts, scheme).numpy()
    assert w[0] < w[1] < w[2]
    assert (w * counts).sum() / counts.sum() == pytest.approx(1, rel=1e-5)


def test_balanced_weights_match_sklearn():
    from sklearn.utils.class_weight import compute_class_weight
    y = np.repeat([0, 1, 2], [50, 20, 5])
    want = compute_class_weight("balanced", classes=np.arange(3), y=y)
    np.testing.assert_allclose(T.class_scheme(np.bincount(y), "balanced"), want, rtol=1e-5)


def test_focal_with_gamma_near_zero_is_cross_entropy():
    logits, y, w = torch.randn(16, 3), torch.randint(0, 3, (16,)), torch.tensor([1.0, 2.0, 0.5])
    focal = T.make_loss(T.Config(focal_gamma=1e-9), w, None)(logits, y)
    assert torch.allclose(focal, F.cross_entropy(logits, y, weight=w, label_smoothing=0.1), atol=1e-5)


@pytest.mark.parametrize("arch", ["resnet34", "convnext_tiny"])
def test_model_takes_four_channels(arch):
    m = T.build_model(T.Config(arch=arch, pretrained=False), 22).eval()
    assert m(torch.zeros(1, 4, 64, 64)).shape == (1, 22)


def test_every_screen_config_trains(tmp_path):
    X, y = toy()
    ev = {"val": (X, y), "test": (X, y)}
    for cfg in E.SCREEN:
        cfg = replace(cfg, **FAST)
        r = T.train_run(cfg, 0, (X, y), ev, str(tmp_path), device="cpu", log=lambda s: None)
        assert np.isfinite(r["history"][0]["loss"]), cfg.name


def test_training_learns_and_resumes(tmp_path):
    X, y = toy()
    cfg = T.Config("t", **{**FAST, "epochs": 12})
    args = (cfg, 0, (X, y), {"val": (X, y), "test": toy(seed=1)}, str(tmp_path))
    r = T.train_run(*args, device="cpu", log=lambda s: None)
    assert r["test"]["acc"] > 0.9
    assert T.train_run(*args, device="cpu", log=lambda s: pytest.fail("should not retrain")) == r


def test_final_choice_uses_validation_only():
    scores = {c.name: 0.90 for c in E.SCREEN}
    scores.update(oversample_sqrt=0.95, mixup=0.91, ema=0.89, convnext_tiny=0.99)
    final, parts = E.choose_final(scores)
    assert parts == ["oversample_sqrt", "mixup"]
    assert (final.sampler, final.mixup, final.ema, final.arch) == ("sqrt", 0.2, 0.0, "resnet34")
    del scores["focal"]
    with pytest.raises(RuntimeError, match="focal"):
        E.choose_final(scores)


def test_bootstrap_f1_matches_sklearn():
    from sklearn.metrics import confusion_matrix, f1_score
    rng = np.random.default_rng(0)
    y, p = rng.integers(0, 4, 200), rng.integers(0, 4, 200)
    assert R.macro_f1_from_cm(confusion_matrix(y, p)) == pytest.approx(f1_score(y, p, average="macro"))
    lo, hi = R.paired_bootstrap(y, p, y, n=50)
    assert 0 < lo < hi


def test_whole_suite_and_report(tmp_path, monkeypatch, capsys):
    X, y = toy((20, 10, 6))
    data = {"classes": np.array(["a", "b", "c"])}
    for s in D.SPLITS:
        data[f"X_{s}"], data[f"y_{s}"] = X, y
        data[f"ids_{s}"] = np.array([f"{s}{i}" for i in range(len(y))])
    monkeypatch.setattr(E, "load_data", lambda *a: data)
    monkeypatch.setattr(E, "BASE", replace(E.BASE, **FAST))
    for name in ("IMBALANCE", "ACCURACY"):
        monkeypatch.setattr(E, name, [replace(c, **FAST) for c in getattr(E, name)][:2])
    screen = [E.BASE, *E.IMBALANCE, *E.ACCURACY]
    monkeypatch.setattr(E, "SCREEN", screen)
    monkeypatch.setattr(R, "SCREEN", screen)
    monkeypatch.setattr("sys.argv", ["x", "--out", str(tmp_path), "--seeds", "0", "1"])
    E.main()
    monkeypatch.setattr("sys.argv", ["x", "--out", str(tmp_path)])
    R.main()
    text = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "McNemar" in text and "| 0 |" not in text.split("## Baseline vs final")[0]
    assert (tmp_path / "label_suspects.csv").exists()
    assert {p.name for p in (tmp_path / "figures").iterdir()} == {"screen.png", "per_class_f1.png", "confusion.png"}
    assert json.loads((tmp_path / "final_config.json").read_text())["config"]["name"] == "final"
