"""Modeli tek ONNX dosyasina aktarir: logit + ozellik vektoru + Grad-CAM.

ONNX'te geri yayilim yoktur; Grad-CAM turevi burada kapali formda yazilir ve autograd ile karsilastirilir.
"""
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .data import MEAN, STD, eval_transform
from .gradcam import gradcam


class Exportable(nn.Module):
    def __init__(self, model, arch, task):
        super().__init__()
        self.m, self.size = model, task.input_size
        self.norm = getattr(model.head, "norm", None) if arch.startswith("convnext") else None
        self.pos = list(task.positive)
        self.neg = [i for i in range(len(task.classes)) if i not in task.positive]
        self.register_buffer("mean", MEAN)
        self.register_buffer("std", STD)

    def forward(self, image):
        x = F.interpolate(image, (self.size, self.size), mode="bilinear", align_corners=False)
        feat = self.m.forward_features((x - self.mean) / self.std)
        u = feat.mean((2, 3))
        fc = self.m.get_classifier()
        if self.norm is not None:
            mu = u.mean(1, keepdim=True)
            sd = ((u - mu).pow(2).mean(1, keepdim=True) + self.norm.eps).sqrt()
            n = (u - mu) / sd
            emb = n * self.norm.weight + self.norm.bias
        else:
            emb = u
        z = fc(emb)
        # d(risk log-odds)/dz: riskli siniflarda +softmax, digerlerinde -softmax
        g = torch.zeros_like(z[:, :1])
        parts = [g] * z.shape[1]
        sp, sn = z[:, self.pos].softmax(1), z[:, self.neg].softmax(1)
        for k, i in enumerate(self.pos):
            parts[i] = sp[:, k:k + 1]
        for k, i in enumerate(self.neg):
            parts[i] = -sn[:, k:k + 1]
        w = torch.cat(parts, 1) @ fc.weight
        if self.norm is not None:  # LayerNorm turevi
            v = w * self.norm.weight
            w = (v - v.mean(1, keepdim=True) - n * (n * v).mean(1, keepdim=True)) / sd
        cam = F.relu((w[:, :, None, None] * feat).sum(1))
        return z, F.normalize(emb, dim=1), cam


def export(model, arch, task, probe, path):
    """probe: [0,1] N3HW ornek goruntuler. Donus: PyTorch'a gore en buyuk farklar; buyukse hata verir."""
    import onnxruntime as ort
    model = model.float().eval()
    wrap = Exportable(model, arch, task).eval()
    probe = probe.contiguous().float()
    torch.onnx.export(wrap, (probe[:1],), str(path), input_names=["image"], output_names=["logits", "embedding", "cam"],
                      dynamic_axes={k: {0: "n"} for k in ("image", "logits", "embedding", "cam")},
                      opset_version=17, dynamo=False)
    z, _, cam = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"image": probe.numpy()})
    ref_cam, ref_z = gradcam(model, eval_transform(probe, task.input_size), task.positive)
    c = F.interpolate(torch.from_numpy(cam)[:, None], ref_cam.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    c = c / c.amax((1, 2), keepdim=True).clamp_min(1e-8)
    diff = dict(logit=float(np.abs(z - ref_z.numpy()).max()), cam=float((c - ref_cam).abs().max()))
    assert diff["logit"] < 0.01 and diff["cam"] < 0.02, diff
    return diff
