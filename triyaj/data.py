"""Bellek eslemeli veri erisimi ve GPU uzerinde ornek bazli veri artirma."""
import math

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .config import PROCESSED

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load(task):
    root = PROCESSED / task.name
    # detail sutununda "None"/"Normal" gibi metinler var; bos metinleri NaN'a cevirme.
    df = pd.read_csv(root / "manifest.csv", dtype={"detail": str, "group": str})
    return np.load(root / "images.npy", mmap_mode="r"), df


def ornek(df, n):
    """Her kaynak x etiket hucresinden en cok n satir (yalniz prova icin)."""
    return df.groupby(["source", "label"]).sample(frac=1, random_state=0).groupby(["source", "label"]).head(n).reset_index(drop=True)


def to_float(batch, device):
    """uint8 NHW / NHWC -> float N3HW [0, 1]"""
    x = torch.from_numpy(np.ascontiguousarray(batch)).to(device, non_blocking=True).float() / 255
    return x[:, None].expand(-1, 3, -1, -1) if x.ndim == 3 else x.permute(0, 3, 1, 2)


def normalize(x):
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def eval_transform(x, size):
    return normalize(F.interpolate(x, (size, size), mode="bilinear", align_corners=False))


def train_transform(x, task):
    n, d = len(x), x.device
    r = lambda lo, hi: torch.empty(n, device=d).uniform_(lo, hi)
    ang = r(-task.rotate, task.rotate) * math.pi / 180
    scale, asp = r(0.80, 1.08), r(0.93, 1.07)  # <1: yakinlas
    fx = torch.where(r(0, 1) < 0.5, -1.0, 1.0) if task.hflip else torch.ones(n, device=d)
    fy = torch.where(r(0, 1) < 0.5, -1.0, 1.0) if task.vflip else torch.ones(n, device=d)
    c, s = torch.cos(ang), torch.sin(ang)
    theta = torch.stack([
        torch.stack([c * scale * asp * fx, -s * scale * fy, r(-0.08, 0.08)], 1),
        torch.stack([s * scale * asp * fx, c * scale * fy, r(-0.08, 0.08)], 1)], 1)
    grid = F.affine_grid(theta, (n, 3, task.input_size, task.input_size), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    v = lambda lo, hi: r(lo, hi).view(-1, 1, 1, 1)
    m = x.mean((1, 2, 3), keepdim=True)
    x = ((x - m) * v(0.75, 1.25) + m) * v(0.8, 1.2)
    if task.channels == 3:
        g = x.mean(1, keepdim=True)
        x = (x - g) * v(0.8, 1.2) + g
    else:
        x = x.clamp(1e-4, 1) ** v(0.75, 1.33)
    # Rastgele silme: tek bir bolgeye asiri bagimliligi azaltir.
    size = task.input_size
    for i in torch.where(torch.rand(n) < 0.25)[0].tolist():
        h, w = (int(torch.randint(size // 10, size // 4, ())) for _ in range(2))
        y0, x0 = int(torch.randint(0, size - h, ())), int(torch.randint(0, size - w, ()))
        x[i, :, y0:y0 + h, x0:x0 + w] = float(torch.rand(()))
    return normalize(x.clamp(0, 1))


def sample_weights(df, task):
    """chest: kaynak x sinif x cekim (AP/PA) hucreleri dengeli; kaynak da cekim bicimi de etiketi ele vermesin.
    Digerleri: kok-ters frekans."""
    if task.name == "chest":
        view = df["view"].fillna("-") if "view" in df else pd.Series("-", index=df.index)
        n = view.groupby([df.source, df.label, view]).transform("size")
        k = view.groupby([df.source, df.label]).transform("nunique")
        return (1.0 / (n * k)).to_numpy(float)
    return df.label.map(df.label.value_counts()).to_numpy(float) ** -0.5
