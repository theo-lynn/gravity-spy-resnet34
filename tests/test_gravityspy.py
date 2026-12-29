"""Fast CPU checks on synthetic data: no download, no pretrained weights."""
import json
from dataclasses import replace
from pathlib import Path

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
    (tmp_path / "metadata.csv").write_text("gravityspy_id,ifo,event_time\n" + "".join(
        f"{g}{s},{i},{t}\n" for s, t in (("train", 100), ("validation", 103), ("test", 200))
        for i, g in (("H1", "abc"), ("L1", "def"))))
    data = D.load_data(str(tmp_path / "cache.npz"), str(tmp_path))
    assert data["classes"].tolist() == ["Blip", "Whistle"]
    assert data["X_train"].shape == (4, 4, 224, 224)
    assert data["y_test"].tolist() == [0, 0, 1, 1]
    assert D.audit_splits(data)["val"]["blank"] == 4


def test_quality_flags():
    ramp = np.arange(16, dtype=np.uint8).reshape(1, 1, 4, 4).repeat(4, 1)
    data = {"classes": np.array(["a"])}
    for s, ids in (("train", ["H1_a_s", "H1_b_s"]), ("val", ["H1_c_s", "L1_d_s"]), ("test", ["H1_e_s", "L1_e_s"])):
        data[f"ids_{s}"], data[f"y_{s}"] = np.array(ids), np.zeros(2, int)
        data[f"X_{s}"] = ramp.repeat(2, 0)
    data["X_train"][1] = 30
    meta = {"a": ("H1", 0.0), "b": ("H1", 50.0), "c": ("H1", 3.9), "d": ("L1", 0.0), "e": ("H1", 7.0)}
    D.add_quality_flags(data, meta)
    assert data["usable_train"].tolist() == [True, False]                 # second one is blank
    assert data["clean_val"].tolist() == [False, True]                    # c overlaps a; d is on the other detector
    assert data["clean_test"].tolist() == [False, False]                  # e overlaps c; its L1 file is a copy
    audit = D.audit_splits(data)
    assert audit["train"]["blank_per_class"] == {"a": 1} and audit["val"]["overlap_earlier_split"] == 1


def test_overlap_groups_chain_per_detector():
    g = D.overlap_groups(np.array(["H1", "L1", "H1", "H1", "H1"]), np.array([6.0, 3.0, 0.0, 3.0, 10.0]))
    assert g[0] == g[2] == g[3] and len({g[0], g[1], g[4]}) == 3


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


@pytest.mark.parametrize("scheme", ["sqrt", "balanced"])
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
    focal = T.make_loss(T.Config(focal_gamma=1e-9), w)(logits, y)
    assert torch.allclose(focal, F.cross_entropy(logits, y, weight=w, label_smoothing=0.1), atol=1e-5)


def test_model_takes_four_channels():
    m = T.build_model(T.Config(pretrained=False), 22).eval()
    assert m(torch.zeros(1, 4, 64, 64)).shape == (1, 22)


def test_every_screen_config_trains(tmp_path):
    X, y = toy()
    ok = np.ones(len(y), bool)
    ev = {"val": (X, y, ok), "test": (X, y, ok)}
    for cfg in E.SCREEN:
        cfg = replace(cfg, **FAST)
        r = T.train_run(cfg, 0, (X, y), ev, str(tmp_path), device="cpu", log=lambda s: None)
        assert np.isfinite(r["history"][0]["loss"]), cfg.name


def test_training_learns_and_resumes(tmp_path):
    X, y = toy()
    cfg = T.Config("t", **{**FAST, "epochs": 12})
    ok = np.ones(len(y), bool)
    args = (cfg, 0, (X, y), {"val": (X, y, ok), "test": (*toy(seed=1), ok)}, str(tmp_path))
    r = T.train_run(*args, device="cpu", log=lambda s: None)
    assert r["test"]["acc"] > 0.9
    assert T.train_run(*args, device="cpu", log=lambda s: pytest.fail("should not retrain")) == r


def test_final_choice_uses_validation_only():
    scores = {c.name: 0.90 for c in E.SCREEN}
    scores.update(oversample_sqrt=0.95, mixup=0.91, spec_mask=0.89)
    final, parts = E.choose_final(scores)
    assert parts == ["oversample_sqrt", "mixup"]
    assert (final.sampler, final.mixup, final.spec_mask) == ("sqrt", 0.2, 0.0)
    del scores["focal"]
    with pytest.raises(RuntimeError, match="focal"):
        E.choose_final(scores)


def test_metrics_skip_absent_classes():
    logp = np.log(np.full((4, 3), 0.1) + 0.7 * np.eye(3)[[0, 0, 1, 1]])
    m = T.metrics(logp, np.array([0, 0, 1, 1]), [100, 10, 5])
    assert m["macro_f1"] == m["rare_f1"] == m["acc"] == 1 and m["per_class_f1"] == [1, 1, None]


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
        data[f"ids_{s}"] = np.array([f"H1_{s}{i}_x" for i in range(len(y))])
    D.add_quality_flags(data, {f"{s}{i}": ("H1", 10.0 * i + 1000 * j)
                               for j, s in enumerate(D.SPLITS) for i in range(len(y))})
    monkeypatch.setattr(E, "load_data", lambda *a: data)
    monkeypatch.setattr(E, "BASE", replace(E.BASE, **FAST))
    for name in ("IMBALANCE", "ACCURACY"):
        monkeypatch.setattr(E, name, [replace(c, **FAST) for c in getattr(E, name)][:2])
    screen = [replace(E.ORIGINAL, **FAST), E.BASE, *E.IMBALANCE, *E.ACCURACY]
    monkeypatch.setattr(E, "SCREEN", screen)
    monkeypatch.setattr(R, "SCREEN", screen)
    monkeypatch.setattr("sys.argv", ["x", "--out", str(tmp_path), "--seeds", "0", "1"])
    E.main()
    monkeypatch.setattr("sys.argv", ["x", "--out", str(tmp_path)])
    R.main()
    text = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "95% bootstrap interval" in text
    for cfg in screen:
        assert any(line.startswith(f"| {cfg.name} |") and "| 2 |" in line for line in text.splitlines())
    assert (tmp_path / "disagreements.csv").exists()
    assert {p.name for p in (tmp_path / "figures").iterdir()} == {"screen.png", "per_class_f1.png", "confusion.png"}
    assert json.loads((tmp_path / "final_config.json").read_text())["config"]["name"] == "final"


def test_demo_page_data():
    docs = Path(__file__).parent.parent / "docs"
    page = json.loads((docs / "data.js").read_text().removeprefix("const DATA = ").rstrip().rstrip(";"))
    assert sum(c["n"] for c in page["classes"]) == page["total"]
    text = (docs / "index.html").read_text(encoding="utf-8")
    for c in page["classes"]:
        assert f'"{c["name"]}": ' in text                      # every type has a description
    for g in page["glitches"]:
        assert [p for _, p in g["top"]] == sorted((p for _, p in g["top"]), reverse=True)
        assert all((docs / "img" / f"{g['id']}_{w}.webp").exists() for w in ("0.5", "1.0", "2.0", "4.0"))
