"""Iki asamali transfer learning.

python -m triyaj.train chest --arch effnetv2s
Her epoch sonunda AYNI kosullarda (artirmasiz) egitim alt kumesi ve dogrulama olculur;
boylece aradaki fark gercek overfitting'i gosterir.
"""
import argparse
import copy
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from .config import ARCHS, PROVA, RUNS, SEED, TASKS
from .data import eval_transform, load, ornek, sample_weights, to_float, train_transform
from .metrics import compute, softmax
from .model import build

DEV = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def predict(model, imgs, idx, task, bs=64):
    model.eval()
    out = []
    for s in range(0, len(idx), bs):
        x = eval_transform(to_float(imgs[idx[s:s + bs]], DEV), task.input_size)
        with torch.autocast(DEV, torch.float16, enabled=DEV == "cuda"):
            out.append(model(x.contiguous(memory_format=torch.channels_last)).float().cpu())
    return torch.cat(out).numpy()


def param_groups(model, lr, wd):
    """Govde dusuk, siniflandirici yuksek ogrenme hizi; bias ve norm'a weight decay yok."""
    head = {id(p) for p in model.get_classifier().parameters()}
    g = {}
    for p in model.parameters():
        k = (id(p) in head, p.ndim <= 1)
        g.setdefault(k, []).append(p)
    return [dict(params=ps, base=lr * (10 if h else 1), weight_decay=0 if nd else wd) for (h, nd), ps in g.items()]


def mix(x, y, rng):
    """Yari yariya mixup / cutmix, partilerin %80'inde. Donus: x, ikinci etiket, birincinin payi."""
    if rng.random() > 0.8:
        return x, y, 1.0
    j = torch.randperm(len(x), device=x.device)
    if rng.random() < 0.5:
        lam = float(rng.beta(0.4, 0.4))
        return x * lam + x[j] * (1 - lam), y[j], lam
    s = x.shape[-1]
    k = int(s * math.sqrt(1 - rng.beta(1, 1)))
    cy, cx = rng.integers(0, s, 2)
    y0, y1, x0, x1 = (int(np.clip(v, 0, s)) for v in (cy - k // 2, cy + k // 2, cx - k // 2, cx + k // 2))
    x = x.clone()
    x[:, :, y0:y1, x0:x1] = x[j][:, :, y0:y1, x0:x1]
    return x, y[j], 1 - (y1 - y0) * (x1 - x0) / s ** 2


def main():
    a = argparse.ArgumentParser()
    a.add_argument("task", choices=TASKS)
    a.add_argument("--arch", choices=ARCHS, default="effnetv2s")
    a.add_argument("--epochs", type=int)
    a.add_argument("--lr", type=float, default=1e-4)
    a.add_argument("--wd", type=float, default=0.05)
    a.add_argument("--patience", type=int, default=5)
    a.add_argument("--smoke", action="store_true", help="kisa hiz/calisma denemesi")
    a.add_argument("--guclu", action="store_true", help="overfitting icin: mixup/cutmix + dropout 0.5")
    a = a.parse_args()
    if DEV == "cpu" and not PROVA:
        raise SystemExit("GPU yok: gercek egitim CPU'da yapilmaz (deneme icin TRIYAJ_PROVA=1)")
    task = TASKS[a.task]
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    torch.backends.cudnn.benchmark = True

    imgs, df = load(task)
    tr, va = df[df.split == "train"].reset_index(drop=True), df[df.split == "val"].reset_index(drop=True)
    w = sample_weights(tr, task)
    w /= w.sum()
    probe = tr.sample(min(len(va), len(tr)), random_state=SEED)  # overfitting sondasi
    n_epoch = task.epoch_samples or len(tr)
    epochs = a.epochs or task.epochs
    if a.smoke:
        n_epoch, epochs, va, probe = 20 * task.batch_size, 2, va.sample(400, random_state=1), probe[:400]

    if PROVA:
        n_epoch, epochs, va, probe = 3 * task.batch_size, 2, ornek(va, 10), ornek(probe, 10)

    model = build(task, a.arch, drop=0.5 if a.guclu else 0.3).to(DEV, memory_format=torch.channels_last)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(param_groups(model, a.lr, a.wd))
    scaler = torch.amp.GradScaler(DEV, enabled=DEV == "cuda")
    steps = n_epoch // task.batch_size
    head = {id(p) for p in model.get_classifier().parameters()}

    out = RUNS / f"{task.name}_{a.arch}{'_guclu' if a.guclu else ''}{'_smoke' if a.smoke else ''}"
    out.mkdir(parents=True, exist_ok=True)
    hist, best, bad, step = [], -1.0, 0, 0
    for ep in range(epochs):
        t0 = time.time()
        # Asama 1 (ilk epoch): yalniz siniflandirici. Asama 2: tum ag.
        for p in model.parameters():
            p.requires_grad_(ep > 0 or id(p) in head)
        model.train()
        order = rng.choice(len(tr), steps * task.batch_size, p=w)
        idx, lab = tr.idx.to_numpy()[order], tr.label.to_numpy()[order]
        tot = 0.0
        for s in range(steps):
            prog = 0 if ep == 0 else (step - steps) / max(1, (epochs - 1) * steps)
            f = 1.0 if ep == 0 else min(1, (step - steps + 1) / 200) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * prog)))
            for g in opt.param_groups:
                g["lr"] = g["base"] * f
            sl = slice(s * task.batch_size, (s + 1) * task.batch_size)
            x = train_transform(to_float(imgs[idx[sl]], DEV), task)
            y = torch.from_numpy(lab[sl]).long().to(DEV)
            y2, lam = y, 1.0
            if a.guclu:
                x, y2, lam = mix(x, y, rng)
            with torch.autocast(DEV, torch.float16, enabled=DEV == "cuda"):
                z = model(x.contiguous(memory_format=torch.channels_last))
            loss = lam * F.cross_entropy(z.float(), y, label_smoothing=0.05)
            if lam < 1:
                loss = loss + (1 - lam) * F.cross_entropy(z.float(), y2, label_smoothing=0.05)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            step += 1
            d = min(0.998, (1 + step) / (10 + step))
            with torch.no_grad():
                for e, m in zip(ema.state_dict().values(), model.state_dict().values()):
                    if e.dtype.is_floating_point:
                        e.lerp_(m, 1 - d)
                    else:
                        e.copy_(m)
            tot += loss.detach()
        t_train = time.time() - t0
        res = {}
        for k, part in (("train", probe), ("val", va)):
            res[k] = compute(task, softmax(predict(ema, imgs, part.idx.to_numpy(), task)),
                             part.label.to_numpy(), part.source.to_numpy())
        rec = dict(epoch=ep, loss=float(tot) / steps, sec_train=round(t_train, 1), sec=round(time.time() - t0, 1),
                   vram_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2), **res)
        hist.append(rec)
        score = res["val"][task.metric]
        print(f"ep{ep:02d} loss {rec['loss']:.3f} | {task.metric} egitim {res['train'][task.metric]:.4f} dogrulama {score:.4f}"
              f" | logloss {res['train']['logloss']:.3f}/{res['val']['logloss']:.3f} | {rec['sec']}s vram {rec['vram_gb']}", flush=True)
        if score > best:
            best, bad = score, 0
            torch.save(dict(model=ema.state_dict(), arch=a.arch, task=task.name, epoch=ep, val=res["val"],
                            train=res["train"]), out / "best.pt")
        else:
            bad += 1
        (out / "history.json").write_text(json.dumps(dict(args=vars(a), history=hist), indent=1))
        if bad >= a.patience:
            print("erken durdurma")
            break
    print(f"en iyi {task.metric}: {best:.4f}")


if __name__ == "__main__":
    main()
