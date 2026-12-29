"""Ham veriden islenmis dizi + manifest uretir ve hasta/lezyon sizintisi olmadan boler.

Kullanim: python -m triyaj.prepare chest|skin|retina
"""
import hashlib
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .config import PROCESSED, RAW, SEED, TASKS
from .preprocess import dicom_to_uint8, preprocess

DUP_BITS = 6  # 256 bitlik dHash'te en fazla bu kadar fark = ayni goruntu


# ---------- kaynaklar ----------
def rsna_patient(pids):
    """RSNA'nin "patientId" alani goruntuye ozeldir. Gercek NIH hasta numarasi, RSNA'nin yayimladigi
    pneumonia-challenge-dataset-mappings_2018.json dosyasindan (kimligin ilk 8 hanesi -> hasta) gelir."""
    m = np.load(Path(__file__).with_name("rsna_hasta.npz"))
    k = np.array([int(p[:8], 16) for p in pids], np.uint32)
    i = np.searchsorted(m["anahtar"], k).clip(0, len(m["anahtar"]) - 1)
    if not (m["anahtar"][i] == k).all():
        raise ValueError("RSNA hasta eslemesi eksik")
    return m["hasta"][i]


def list_chest():
    rows = []
    root = RAW / "kermany/x/chest_xray"
    for split in ("train", "val", "test"):
        for label, d in ((0, "NORMAL"), (1, "PNEUMONIA")):
            for p in sorted((root / split / d).glob("*.jp*g")):
                m = re.match(r"person(\d+)_", p.name)
                n = re.match(r"((?:NORMAL2-)?IM-\d+)", p.name)
                if not (m or n):
                    raise ValueError(f"Hasta kimligi okunamadi: {p.name}")
                rows.append(dict(path=str(p), label=label, source="kermany",
                                 group=f"k_p{m[1]}" if m else f"k_{n[1]}", detail=d))
    r = RAW / "rsna/x"
    lab = pd.read_csv(r / "stage_2_train_labels.csv").groupby("patientId").Target.max()
    det = pd.read_csv(r / "stage_2_detailed_class_info.csv").drop_duplicates("patientId").set_index("patientId")["class"]
    for (pid, t), nih in zip(lab.items(), rsna_patient(lab.index)):
        rows.append(dict(path=str(r / "stage_2_train_images" / f"{pid}.dcm"), label=int(t),
                         source="rsna", group=f"r_{nih}", detail=det[pid]))
    return pd.DataFrame(rows)


def list_skin():
    r = RAW / "ham/x"
    files = {p.stem: str(p) for p in r.rglob("ISIC_*.jpg")}
    m = pd.read_csv(r / "HAM10000_metadata.csv")
    cls = {c: i for i, c in enumerate(TASKS["skin"].classes)}
    return pd.DataFrame(dict(path=m.image_id.map(files), label=m.dx.map(cls), source="ham10000",
                             group=m.lesion_id, detail=m.dx_type, age=m.age, sex=m.sex))


def list_retina():
    r = RAW / "aptos/x"
    m = pd.read_csv(r / "train.csv")
    return pd.DataFrame(dict(path=[str(r / "train_images" / f"{i}.png") for i in m.id_code],
                             label=m.diagnosis, source="aptos", group=m.id_code, detail=""))


# ---------- okuma ----------
def read_image(path):
    if path.endswith(".dcm"):
        import pydicom
        d = pydicom.dcmread(path)
        a = dicom_to_uint8(d)
        age = str(d.get("PatientAge", "")).strip("Y") or None
        return a, dict(age=float(age) if age else None, sex=d.get("PatientSex"), view=d.get("ViewPosition"))
    a = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if a is None:
        raise ValueError("cozulemedi")
    return cv2.cvtColor(a, cv2.COLOR_BGR2RGB), {}


def _work(path, name):
    cv2.setNumThreads(1)
    try:
        img, meta = read_image(path)
        out = preprocess(img, TASKS[name])
        g = out if out.ndim == 2 else cv2.cvtColor(out, cv2.COLOR_RGB2GRAY)
        g = cv2.resize(g, (17, 16), interpolation=cv2.INTER_AREA)
        meta.update(h=img.shape[0], w=img.shape[1], md5=hashlib.md5(img.tobytes()).hexdigest())
        return out, (g[:, 1:] > g[:, :-1]).ravel(), meta, None
    except Exception as e:  # bozuk dosya: raporla ve disarida birak
        return None, None, {}, f"{type(e).__name__}: {e}"


# ---------- kopyalar ----------
def near_duplicates(bits, max_diff=DUP_BITS):
    """Hamming farki <= max_diff olan (i, j) ciftleri."""
    b = bits.astype(np.float32) * 2 - 1
    n, k = b.shape
    out = []
    for s in range(0, n, 2000):
        diff = (k - b[s:s + 2000] @ b.T) / 2
        i, j = np.where(diff <= max_diff + 0.1)
        keep = i + s < j
        out.append(np.stack([i[keep] + s, j[keep]], 1))
    return np.concatenate(out)


def merge_groups(groups, pairs):
    """Kopya ciftlerinin gruplarini birlestirir (union-find)."""
    parent = {g: g for g in groups}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in pairs:
        a, b = find(groups[i]), find(groups[j])
        if a != b:
            parent[b] = a
    return [find(g) for g in groups]


def save_pairs(arr, df, pairs, path):
    """Gozle denetim: farkli gruplardan eslesen 12 cift, ust uste."""
    cross = [(i, j) for i, j in pairs if df.group[i] != df.group[j]]
    if cross:
        pick = np.random.default_rng(SEED).permutation(len(cross))[:12]
        tile = lambda i: cv2.resize(np.asarray(arr[df.idx[i]]), (160, 160))
        img = np.concatenate([np.concatenate([tile(a), tile(b)]) for a, b in (cross[k] for k in pick)], 1)
        cv2.imwrite(str(path), img if img.ndim == 2 else img[..., ::-1])


def split_groups(df):
    """%70 / %15 / %15; grup bolunmez, kaynak x sinif orani korunur."""
    strata = df.source + "_" + df.label.astype(str)
    fold = np.zeros(len(df), int)
    cv = StratifiedGroupKFold(20, shuffle=True, random_state=SEED)
    for k, (_, idx) in enumerate(cv.split(df, strata, df.group)):
        fold[idx] = k
    return np.where(fold < 14, "train", np.where(fold < 17, "val", "test"))


def main(name):
    task = TASKS[name]
    df = {"chest": list_chest, "skin": list_skin, "retina": list_retina}[name]()
    if df.path.isna().any() or df.label.isna().any():
        raise SystemExit("Eksik dosya veya etiket var")
    out = PROCESSED / name
    out.mkdir(parents=True, exist_ok=True)
    shape = (len(df), task.store_size, task.store_size) + ((3,) if task.channels == 3 else ())
    arr = np.lib.format.open_memmap(out / "images.npy", "w+", np.uint8, shape)
    bits, metas, errors = np.zeros((len(df), 256), bool), [], {}
    with ProcessPoolExecutor(min(14, os.cpu_count() or 4)) as ex:
        for i, (img, b, meta, err) in enumerate(ex.map(partial(_work, name=name), df.path, chunksize=16)):
            metas.append(meta)
            if err:
                errors[df.path[i]] = err
            else:
                arr[i], bits[i] = img, b
    arr.flush()
    meta = pd.DataFrame(metas)
    for c in meta:
        df[c] = meta[c] if c not in df else df[c].where(df[c].notna(), meta[c])
    df["idx"] = np.arange(len(df))
    np.save(out / "hash.npy", bits)

    report = dict(toplam=len(df), bozuk=errors)
    ok = ~df.path.isin(errors)
    df, b = df[ok].reset_index(drop=True), bits[ok.values]

    # Esik gevsek kalip ilgisiz goruntuleri zincirlerse (en buyuk grup > %1) sikilastir.
    base = int(df.group.value_counts().iloc[0])
    for bits_used in range(DUP_BITS, -1, -1):
        pairs = near_duplicates(b, bits_used)
        merged = merge_groups(df.group.tolist(), pairs)
        if pd.Series(merged).value_counts().iloc[0] <= max(base, 0.01 * len(df)):
            break
    report["kopya_esigi_bit"] = bits_used
    save_pairs(arr, df, pairs, out / "kopya_ornekleri.jpg")
    report["benzer_cift"] = len(pairs)
    report["farkli_gruplar_arasi_cift"] = int(sum(df.group[i] != df.group[j] for i, j in pairs))
    df["group"] = merged
    # Birebir kopyalar: etiket celisiyorsa hepsini, degilse fazlaliklari cikar.
    conflict = df.groupby("md5").label.transform("nunique") > 1
    extra = df.duplicated("md5") & ~conflict
    report.update(celiskili_etiketli_kopya=int(conflict.sum()), birebir_fazla_kopya=int(extra.sum()))
    df = df[~(conflict | extra)].reset_index(drop=True)

    df["split"] = split_groups(df)
    assert df.groupby("group").split.nunique().max() == 1
    df.to_csv(out / "manifest.csv", index=False)
    report["kullanilan"] = len(df)
    report["en_buyuk_grup"] = int(df.group.value_counts().iloc[0])
    report["dagilim"] = {f"{s}/{l}": g.split.value_counts().to_dict() for (s, l), g in df.groupby(["source", "label"])}
    (out / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(report, indent=1, ensure_ascii=False, default=str)[:3500])


if __name__ == "__main__":
    main(sys.argv[1])
