"""Model secimi (dogrulama) -> kalibrasyon (dogrulama) -> test (bir kez) -> models/<gorev>.onnx

python -m triyaj.evaluate chest
"""
import json
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, roc_auc_score

from . import calibrate as C
from .config import ARCHS, MODELS, PROCESSED, PROVA, RAW, REPORTS, RUNS, SEED, TASKS
from .data import eval_transform, load, ornek, to_float
from .export import export
from .gradcam import gradcam
from .metrics import compute
from .model import load_checkpoint
from .train import DEV, predict


@torch.no_grad()
def embed(model, imgs, idx, task):
    out = []
    for s in range(0, len(idx), 64):
        x = eval_transform(to_float(imgs[idx[s:s + 64]], DEV), task.input_size)
        with torch.autocast(DEV, torch.float16, enabled=DEV == "cuda"):
            f = model.forward_head(model.forward_features(x), pre_logits=True)
        out.append(F.normalize(f.float(), dim=1).cpu())
    return torch.cat(out)


def ood_score(f, ref):
    return (f @ ref.T).topk(5, dim=1).values.mean(1)


def boot_ci(fn, groups, n=400):
    """Hasta/lezyon grubu bazinda bootstrap %95 guven araligi."""
    rng = np.random.default_rng(SEED)
    codes, u = pd.factorize(np.asarray(groups))
    members = np.split(np.argsort(codes, kind="stable"), np.cumsum(np.bincount(codes))[:-1])
    v = []
    for _ in range(n):
        i = np.concatenate([members[g] for g in rng.integers(0, len(u), len(u))])
        try:
            v.append(fn(i))
        except ValueError:
            pass
    return [round(float(q), 4) for q in np.percentile(v, [2.5, 97.5])]


def triage_stats(risk, pos, th):
    lo, hi = risk < th["low"], risk >= th["high"]
    return dict(dusuk_oran=float(lo.mean()), yuksek_oran=float(hi.mean()),
                duyarlilik_dusuk_esik=float((~lo)[pos].mean()), ozgulluk_dusuk_esik=float(lo[~pos].mean()),
                duyarlilik_yuksek_esik=float(hi[pos].mean()), ozgulluk_yuksek_esik=float((~hi)[~pos].mean()),
                npv_dusuk=float((~pos)[lo].mean()) if lo.any() else None,
                ppv_yuksek=float(pos[hi].mean()) if hi.any() else None)


def chest_checks(model, imgs, te, task):
    """Kestirme yol ve Grad-CAM denetimleri."""
    out = {}
    size = task.input_size
    risks = {"tam": [], "merkez_kapali": []}
    for s in range(0, len(te), 64):
        x = eval_transform(to_float(imgs[te.idx.to_numpy()[s:s + 64]], DEV), size)
        m = x.clone()
        k = int(size * 0.12)
        m[:, :, k:-k, k:-k] = 0
        for n, q in (("tam", x), ("merkez_kapali", m)):
            with torch.no_grad():
                z = model(q).float()
            risks[n].append((z[:, 1] - z[:, 0]).cpu().numpy())
    for n, v in risks.items():
        v = np.concatenate(v)
        for src in te.source.unique():
            k = (te.source == src).to_numpy()
            out[f"auroc_{n}_{src}"] = float(roc_auc_score(te.label[k], v[k]))
    # AP (cogu yatak basi) ve PA cekim ayri: genel AUROC cekim bicimini okuyarak da yukselebilir.
    full = np.concatenate(risks["tam"])
    for v in ("AP", "PA"):
        k = ((te.source == "rsna") & (te.view == v)).to_numpy()
        if te.label[k].nunique() == 2:
            out[f"auroc_rsna_{v}"] = float(roc_auc_score(te.label[k], full[k]))
    # RSNA kutulariyla isaret oyunu: haritanin tepe noktasi bulgu kutusunda mi?
    box = pd.read_csv(RAW / "rsna/x/stage_2_train_labels.csv").dropna().groupby("patientId")
    pos = te[(te.source == "rsna") & (te.label == 1)]
    hit, area = [], []
    for s in range(0, len(pos), 32):
        part = pos.iloc[s:s + 32]
        cam, _ = gradcam(model, eval_transform(to_float(imgs[part.idx.to_numpy()], DEV), size), task.positive)
        for c, (_, r) in zip(cam.cpu().numpy(), part.iterrows()):
            y, x = np.unravel_index(c.argmax(), c.shape)
            mask = np.zeros((size, size), bool)
            pid = r.path.replace("\\", "/").split("/")[-1][:-4]
            for b in box.get_group(pid).itertuples():
                fx, fy = size / r.w, size / r.h
                mask[int(b.y * fy):int((b.y + b.height) * fy) + 1, int(b.x * fx):int((b.x + b.width) * fx) + 1] = True
            hit.append(mask[y, x])
            area.append(mask.mean())
    out["gradcam_isaret_oyunu"] = float(np.mean(hit))
    out["gradcam_rastgele_beklenti"] = float(np.mean(area))
    return out


def main(name):
    task = TASKS[name]
    imgs, df = load(task)
    va, te = (df[df.split == s].reset_index(drop=True) for s in ("val", "test"))
    if PROVA:
        va, te = ornek(va, 25), ornek(te, 25)
    cand = {}
    for a in [x + v for x in ARCHS for v in ("", "_guclu")]:
        p = RUNS / f"{name}_{a}/best.pt"
        if p.exists():
            cand[a] = torch.load(p, map_location="cpu", weights_only=True)["val"][task.metric]
    sec = max(cand, key=cand.get)
    model, ck = load_checkpoint(RUNS / f"{name}_{sec}/best.pt", task, DEV)
    arch = ck["arch"]
    rep = dict(gorev=name, secilen_mimari=sec, dogrulama_adaylari=cand, secim_olcutu=task.metric,
               epoch=ck["epoch"], egitim_sondasi=ck["train"], dogrulama=ck["val"])

    zv, zt = (predict(model, imgs, d.idx.to_numpy(), task) for d in (va, te))
    yv, yt = va.label.to_numpy(), te.label.to_numpy()
    groups = {"child": "kermany", "adult": "rsna"} if name == "chest" else {"default": None}
    cal, pt = {}, np.zeros_like(zt, dtype=float)
    rep["triyaj"] = {}
    for g, src in groups.items():
        kv = (va.source == src).to_numpy() if src else np.ones(len(va), bool)
        kt = (te.source == src).to_numpy() if src else np.ones(len(te), bool)
        c = dict(platt=C.fit_platt(zv[kv], yv[kv])) if name == "chest" else dict(temperature=C.fit_temperature(zv, yv))
        pv = C.apply(zv[kv], c)
        c.update(C.thresholds(pv[:, list(task.positive)].sum(1), np.isin(yv[kv], task.positive)))
        cal[g] = c
        pt[kt] = C.apply(zt[kt], c)
        risk, pos = pt[kt][:, list(task.positive)].sum(1), np.isin(yt[kt], task.positive)
        st = triage_stats(risk, pos, c)
        st["auroc"] = float(roc_auc_score(pos, risk))
        gr = te.group[kt].to_numpy()
        st["auroc_ci"] = boot_ci(lambda i: roc_auc_score(pos[i], risk[i]), gr)
        st["duyarlilik_dusuk_esik_ci"] = boot_ci(lambda i: (risk[i] >= c["low"])[pos[i]].mean(), gr)
        st.update(n=int(kt.sum()), pozitif=int(pos.sum()), ece=C.ece(pt[kt], yt[kt]))
        rep["triyaj"][g] = st
    rep["kalibrasyon"] = cal
    src = te.source.to_numpy()
    rep["test"] = compute(task, pt, yt, src)
    rep["test_ci"] = {task.metric: boot_ci(lambda i: compute(task, pt[i], yt[i], src[i])[task.metric], te.group, 200)}
    cm = confusion_matrix(yt, pt.argmax(1), labels=range(len(task.classes)))
    rep["karisiklik_matrisi"] = cm.tolist()
    rep["sinif_duyarliligi"] = {c: round(float(cm[i, i] / max(1, cm[i].sum())), 4) for i, c in enumerate(task.classes)}
    if name == "chest":
        rep["denetim"] = chest_checks(model, imgs, te, task)

    # Alan disi goruntu esigi: egitim ozelliklerine benzerlik.
    tr = df[df.split == "train"]
    ref = embed(model, imgs, tr.sample(min(60 if PROVA else 1500, len(tr)), random_state=SEED).idx.to_numpy(), task)
    sv, stt = (ood_score(embed(model, imgs, d.idx.to_numpy(), task), ref).numpy() for d in (va, te))
    ood_th = float(np.quantile(sv, 0.005))
    rep["alan_disi"] = dict(esik=ood_th, testte_yanlis_ret=float((stt < ood_th).mean()), yakalama={})
    for o, ot in TASKS.items():
        if o != name and (PROCESSED / o / "manifest.csv").exists():
            oi, od = load(ot)
            f = embed(model, oi, od.sample(300, random_state=1).idx.to_numpy(), task)
            rep["alan_disi"]["yakalama"][o] = float((ood_score(f, ref).numpy() < ood_th).mean())

    MODELS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    probe = to_float(imgs[te.idx.to_numpy()[:8]], "cpu")
    rep["onnx_fark"] = export(model.cpu(), arch, task, probe, MODELS / f"{name}.onnx")
    np.save(MODELS / f"{name}_ref.npy", ref.numpy().astype(np.float16))
    (MODELS / f"{name}.json").write_text(json.dumps(dict(arch=arch, prova=PROVA, calibration=cal, ood_threshold=ood_th), indent=1))
    (REPORTS / f"{name}.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rep, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1])
