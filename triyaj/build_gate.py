"""Kapi modelini kurar ve olcer (Kaggle, GPU gerekmez): python -m triyaj.build_gate <manifest klasoru> <cikti klasoru>

Esik yalniz dogrulama goruntuleriyle secilir; test goruntuleri ve ilgisiz fotograflar yalniz olcum icindir.
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd
import timm
import torch
import torch.nn.functional as F

from .config import TASKS
from .gate import accept, gate_input, similarity
from .inference import decode

ARCH = "efficientnet_b0.ra_in1k"
N = dict(train=1200, val=600, test=600)


class Embed(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.m = timm.create_model(ARCH, pretrained=True, num_classes=0).eval()

    def forward(self, x):
        return F.normalize(self.m(x), dim=1)


def distort(img, rng):
    """Baska cihaz/cekim taklidi: kirpma, parlaklik, karsitlik, JPEG."""
    h, w = img.shape[:2]
    a, b = (int(rng.uniform(0, 0.1) * v) for v in (h, w))
    img = img[a:h - a, b:w - b]
    img = np.clip((img.astype(np.float32) - 128) * rng.uniform(0.75, 1.25) + 128 * rng.uniform(0.8, 1.2), 0, 255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 60])[1], cv2.IMREAD_UNCHANGED)


def unrelated():
    """Tibbi olmayan fotograflar + bozuk girdiler."""
    from skimage import data
    out = {}
    for n in ("astronaut", "coffee", "chelsea", "rocket", "camera", "page", "text", "coins", "moon", "brick", "grass", "gravel", "clock",
              "immunohistochemistry", "hubble_deep_field", "logo", "colorwheel", "horse"):
        try:
            a = np.asarray(getattr(data, n)())
        except Exception as e:
            print("atlandi", n, type(e).__name__)
            continue
        a = (a * 255).astype(np.uint8) if a.dtype == bool else a.astype(np.uint8)
        out[n] = a[..., :3] if a.ndim == 3 else a
    rng = np.random.default_rng(0)
    out |= dict(gurultu=rng.integers(0, 255, (400, 400, 3), np.uint8), siyah=np.zeros((400, 400, 3), np.uint8),
                beyaz=np.full((400, 400, 3), 255, np.uint8), gri=np.full((400, 400, 3), 128, np.uint8))
    return out


def main(src, dst):
    src, dst = Path(src), Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    net, probe = Embed().eval(), torch.randn(2, 3, 224, 224)
    torch.onnx.export(net, (probe[:1],), str(dst / "gate.onnx"), input_names=["x"], output_names=["e"],
                      dynamic_axes=dict(x={0: "n"}, e={0: "n"}), opset_version=17, dynamo=False)
    s = ort.InferenceSession(str(dst / "gate.onnx"), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        diff = float(np.abs(s.run(None, {"x": probe.numpy()})[0] - net(probe).numpy()).max())
    assert diff < 1e-3, diff
    emb = lambda x: s.run(None, {"x": x})[0]

    E = {}
    for t in TASKS:
        df = pd.read_csv(next(src.rglob(f"processed/{t}/manifest.csv")))
        for sp, n in N.items():
            d = df[df.split == sp]
            per = n // d.source.nunique()
            d = pd.concat([g.sample(min(per, len(g)), random_state=0) for _, g in d.groupby("source")])
            rng = np.random.default_rng(0)
            seeds = rng.integers(0, 2 ** 31, len(d))

            def one(a):
                img = decode(Path(a[0]).read_bytes())
                return gate_input(img), gate_input(distort(img, np.random.default_rng(a[1]))) if sp == "test" else None
            with ThreadPoolExecutor(8) as ex:
                xs = list(ex.map(one, zip(d.path, seeds)))
            E[t, sp] = np.concatenate([emb(x) for x, _ in xs])
            if sp == "test":
                E[t, "bozuk"] = np.concatenate([emb(x) for _, x in xs])
            print(t, sp, len(d), flush=True)
    refs = {t: E[t, "train"] for t in TASKS}
    th = {t: float(np.quantile([similarity(e, refs)[t] for e in E[t, "val"]], 0.005)) for t in TASKS}
    ok = lambda es, t: float(np.mean([accept(similarity(e, refs), t, th) for e in es]))
    photos = {k: emb(gate_input(v))[0] for k, v in unrelated().items()}
    rep = dict(ag=ARCH, onnx_fark=diff, esik=th,
               dogru_modulde_yanlis_ret={t: 1 - ok(E[t, "test"], t) for t in TASKS},
               bozulmus_goruntude_yanlis_ret={t: 1 - ok(E[t, "bozuk"], t) for t in TASKS},
               yanlis_modulde_ret={f"{a} goruntusu -> {b} modulu": 1 - ok(E[a, "test"], b) for a in TASKS for b in TASKS if a != b},
               ilgisiz_fotograf=dict(n=len(photos), kabul_edilen={t: [k for k, e in photos.items() if accept(similarity(e, refs), t, th)] for t in TASKS},
                                     benzerlik={k: {t: round(v, 3) for t, v in similarity(e, refs).items()} for k, e in photos.items()}))
    np.savez_compressed(dst / "gate.npz", **{t: r.astype(np.float16) for t, r in refs.items()})
    (dst / "gate.json").write_text(json.dumps(dict(esik=th)))
    (dst / "gate_rapor.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rep, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
