"""Uygulamanin kullandigi tek giris noktasi: bayt -> triyaj sonucu.

PyTorch gerektirmez; modeller ONNX Runtime ile calisir."""
import io
import json

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

from . import calibrate, gate
from .config import DISCLAIMER, MODELS, TASKS
from .preprocess import dicom_to_uint8, preprocess

MAX_PIXELS = 40_000_000

CLASS_TR = {
    "akiec": "Aktinik keratoz / Bowen hastalığı", "bcc": "Bazal hücreli karsinom",
    "bkl": "Benign keratoz benzeri lezyon", "df": "Dermatofibrom", "mel": "Melanom",
    "nv": "Melanositik nevüs (ben)", "vasc": "Vasküler lezyon",
}
RISK_NAME = {"chest": "Pnömoni bulgusu", "skin": "Malign veya öncül lezyon", "retina": "Sevk gerektiren retinopati (evre 2 ve üzeri)"}
LEVELS = {
    "low": ("Düşük risk sınıfı", "Model belirgin bir risk örüntüsü bulmadı. Bu, hastalık olmadığı anlamına gelmez; şikâyet varsa hekime başvurun."),
    "mid": ("Belirsiz", "Model bu görüntüde karar veremiyor. Uzman değerlendirmesi gerekir."),
    "high": ("Yüksek risk sınıfı", "Model risk örüntüsü buldu. Öncelikli uzman değerlendirmesi önerilir; bu bir tanı değildir."),
}


class BadImage(ValueError):
    pass


def decode(data: bytes) -> np.ndarray:
    try:
        if data[128:132] == b"DICM":
            import pydicom
            ds = pydicom.dcmread(io.BytesIO(data))
            if int(ds.Rows) * int(ds.Columns) * int(ds.get("NumberOfFrames") or 1) > MAX_PIXELS:
                raise BadImage("Görüntü çok büyük (en fazla 40 megapiksel).")
            img = dicom_to_uint8(ds)
        else:
            im = Image.open(io.BytesIO(data))
            if im.width * im.height > MAX_PIXELS:
                raise BadImage("Görüntü çok büyük (en fazla 40 megapiksel).")
            im = ImageOps.exif_transpose(im)
            if im.mode.startswith("I"):  # 16 bit gri: convert("RGB") 255 ustunu kirpar; egitimdeki cv2 gibi 8 bite olcekle
                a = np.asarray(im).astype(np.float32)
                im = Image.fromarray((a / (257 if a.max() > 255 else 1)).clip(0, 255).astype(np.uint8))
            img = np.asarray(im.convert("RGB"))
    except BadImage:
        raise
    except Exception as e:
        raise BadImage("Dosya okunamadı. JPEG, PNG veya DICOM yükleyin.") from e
    if min(img.shape[:2]) < 100:
        raise BadImage("Görüntü çok küçük (kısa kenar en az 100 piksel olmalı).")
    return np.ascontiguousarray(img)


class Triage:
    def __init__(self):
        self.models = {}
        onnx = lambda n: ort.InferenceSession(str(MODELS / f"{n}.onnx"), providers=["CPUExecutionProvider"])
        have = lambda *fs: all((MODELS / f).exists() for f in fs)
        if not have("gate.onnx", "gate.npz", "gate.json"):
            return  # kapi olmadan hicbir modul acilmaz: yanlis tur goruntuye risk soylenmesin
        self.gate = onnx("gate")
        with np.load(MODELS / "gate.npz") as f:
            self.gate_refs = {k: f[k].astype(np.float32) for k in f.files}
        self.gate_th = json.loads((MODELS / "gate.json").read_text(encoding="utf-8"))["esik"]
        for name in TASKS:
            if have(f"{name}.onnx", f"{name}.json"):
                self.models[name] = onnx(name), json.loads((MODELS / f"{name}.json").read_text(encoding="utf-8"))

    def analyze(self, data: bytes, name: str, group: str = "default"):
        task = TASKS[name]
        session, meta = self.models[name]
        if group not in meta["calibration"]:
            raise BadImage("Göğüs röntgeni için hasta grubunu seçin: çocuk veya yetişkin.")
        cal = meta["calibration"][group]
        raw = decode(data)
        sims = gate.similarity(self.gate.run(None, {"x": gate.gate_input(raw)})[0][0], self.gate_refs)
        in_domain = gate.accept(sims, name, self.gate_th)
        img = preprocess(raw, task)
        rgb = img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        res = dict(task=name, in_domain=in_domain, similarity=round(sims[name], 4), image=rgb, disclaimer=DISCLAIMER,
                   prova=meta.get("prova", False))
        if not in_domain:  # modele hic sorulmaz; risk ve isi haritasi yok
            return res | dict(level="invalid", title="Görüntü bu modüle uygun görünmüyor",
                              advice="Seçtiğiniz modülü ve görüntüyü kontrol edin. Güvenilir olmayacağı için risk hesaplanmadı.")
        z, _, cam = session.run(None, {"image": rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255})
        cam = cv2.resize(cam[0], (task.store_size,) * 2, interpolation=cv2.INTER_LINEAR)
        cam = cam / max(float(cam.max()), 1e-8)
        p = calibrate.apply(z.astype(float), cal)[0]
        risk = float(p[list(task.positive)].sum())
        level = "low" if risk < cal["low"] else "high" if risk >= cal["high"] else "mid"
        title, advice = LEVELS[level]
        return res | dict(
            level=level, title=title, advice=advice, risk=risk, risk_name=RISK_NAME[name],
            thresholds=dict(low=cal["low"], high=cal["high"]),
            classes=[] if name == "chest" else [dict(name=CLASS_TR.get(c, c), p=float(v), risky=i in task.positive)
                                                 for i, (c, v) in enumerate(zip(task.classes, p))],
            cam=cam)
