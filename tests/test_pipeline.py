import json

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from triyaj import calibrate as C
from triyaj.config import PROCESSED, TASKS
from triyaj.data import eval_transform, sample_weights, to_float, train_transform
from triyaj.gradcam import gradcam, risk_score
from triyaj.prepare import merge_groups, near_duplicates, rsna_patient, split_groups
from triyaj.preprocess import preprocess


def test_near_duplicates_and_merge():
    rng = np.random.default_rng(0)
    b = rng.random((50, 256)) > 0.5
    b[7] = b[3]
    b[7, :4] ^= True
    pairs = near_duplicates(b)
    assert pairs.tolist() == [[3, 7]]
    g = merge_groups([f"g{i}" for i in range(50)], pairs)
    assert g[3] == g[7] and len(set(g)) == 49


def test_split_keeps_groups_together():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(dict(source="a", label=rng.integers(0, 2, 2000), group=rng.integers(0, 700, 2000)))
    df["split"] = split_groups(df)
    assert df.groupby("group").split.nunique().max() == 1
    assert 0.65 < (df.split == "train").mean() < 0.75


def test_chest_sampler_decouples_source_and_label():
    df = pd.DataFrame(dict(source=["a"] * 100 + ["b"] * 100, label=[1] * 80 + [0] * 20 + [1] * 10 + [0] * 90))
    w = pd.Series(sample_weights(df, TASKS["chest"])).groupby([df.source, df.label]).sum()
    assert np.allclose(w, w.iloc[0])
    df["view"] = [None] * 100 + ["AP"] * 7 + ["PA"] * 3 + ["AP"] * 30 + ["PA"] * 60
    sw = pd.Series(sample_weights(df, TASKS["chest"]))
    w = sw.groupby([df.source, df.label]).sum()
    assert np.allclose(w, w.iloc[0])
    v = sw.groupby([df.source, df.label, df["view"]]).sum()["b"]  # cekim bicimi etiketi ele vermemeli
    assert np.allclose(v, v.iloc[0])


@pytest.mark.parametrize("name", TASKS)
def test_preprocess_and_transforms(name):
    t = TASKS[name]
    for shape in ((300, 500, 3), (900, 400)):
        out = preprocess(np.random.default_rng(0).integers(0, 255, shape, np.uint8), t)
        assert out.shape[:2] == (t.store_size,) * 2 and out.dtype == np.uint8
    x = to_float(out[None], "cpu")
    assert eval_transform(x, t.input_size).shape == (1, 3, t.input_size, t.input_size)
    y = train_transform(x.expand(3, -1, -1, -1), t)
    assert y.shape == (3, 3, t.input_size, t.input_size) and torch.isfinite(y).all()


def test_fundus_crop_removes_black_border():
    img = np.zeros((800, 1200, 3), np.uint8)
    cv2.circle(img, (600, 400), 300, (180, 90, 40), -1)
    out = preprocess(img, TASKS["retina"])
    assert out[256, 6].sum() > 0 and out[2, 2].sum() == 0


def test_calibration_and_thresholds():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 4000)
    d = (y * 2 - 1) + rng.normal(0, 1, 4000)  # gercek log-odds = 2d
    z = np.stack([-d / 2, d / 2], 1)
    a, b = C.fit_platt(z, y)
    assert abs(a - 2) < 0.2 and abs(b) < 0.15
    p = C.apply(z, dict(platt=[a, b]))
    assert np.allclose(p.sum(1), 1)
    th = C.thresholds(p[:, 1], y == 1)
    assert th["low"] <= th["high"]
    assert (p[y == 1, 1] >= th["low"]).mean() >= 0.95
    z5 = rng.normal(0, 1, (3000, 5))
    ys = np.array([rng.choice(5, p=q) for q in C.apply(z5, dict(temperature=1.0))])
    assert abs(C.fit_temperature(z5 * 3, ys) - 3) < 0.5


def test_risk_score_is_log_odds():
    z = torch.randn(4, 5)
    p = z.softmax(1)[:, 2:].sum(1)
    assert torch.allclose(risk_score(z, (2, 3, 4)), torch.log(p / (1 - p)), atol=1e-4)


def test_gradcam_localizes():
    class M(torch.nn.Module):
        def forward_features(self, x):
            return torch.nn.functional.avg_pool2d(x, 8)

        def forward_head(self, f):
            s = f.mean((1, 2, 3))
            return torch.stack([-s, s], 1)

    x = torch.zeros(1, 3, 64, 64)
    x[:, :, 40:48, 8:16] = 1
    cam, _ = gradcam(M(), x, (1,))
    r, c = divmod(int(cam[0].argmax()), 64)
    assert 40 <= r < 48 and 8 <= c < 16 and cam.max() <= 1


@pytest.mark.parametrize("name", TASKS)
def test_real_manifest_has_no_leakage(name):
    p = PROCESSED / name / "manifest.csv"
    if not p.exists():
        pytest.skip("islenmis veri yok")
    df = pd.read_csv(p)
    assert df.groupby("group").split.nunique().max() == 1
    assert df.groupby("md5").split.nunique().max() == 1
    h = np.load(PROCESSED / name / "hash.npy")[df.idx]
    bits = json.loads((p.parent / "report.json").read_text(encoding="utf-8"))["kopya_esigi_bit"]
    pairs = near_duplicates(h, bits)
    s = df.split.to_numpy()
    assert (s[pairs[:, 0]] == s[pairs[:, 1]]).all()
    assert (df.groupby(["source", "label"]).split.nunique() == 3).all()


@pytest.mark.parametrize("arch", ["effnetv2s", "convnext_tiny"])
def test_onnx_matches_pytorch(arch, tmp_path):
    pytest.importorskip("onnxruntime")
    from triyaj.export import export
    from triyaj.model import build
    t = TASKS["retina"]
    torch.manual_seed(0)
    # Rastgele agirlikta EfficientNet logitleri ~800'e firlar ve float32 yuvarlamasi esigi asar; gercek agirlik kullan
    x = torch.nn.functional.interpolate(torch.rand(2, 3, 12, 12), (t.store_size,) * 2, mode="bicubic").clamp(0, 1)
    export(build(t, arch), arch, t, x, tmp_path / "m.onnx")


def test_rsna_images_grouped_by_real_patient():
    assert rsna_patient(["1f6f5cb0-c537-4346-9300-98cf782d434f"]).tolist() == [12773]
    with pytest.raises(ValueError):
        rsna_patient(["00000000-0000-0000-0000-000000000000"])
