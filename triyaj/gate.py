"""Kapi: yuklenen goruntu secilen module ait mi?

Hastalik modellerinin kendi ozellikleri bu ayrimi yapamiyor (cilt fotografina "yuksek pnomoni riski" cikti).
Bu yuzden hastalik verisiyle EGITILMEMIS, genel amacli bir ImageNet agi kullanilir:
goruntu, secilen modulun egitim orneklerine yeterince benzemeli ve en cok o module benzemeli.
Torch gerektirmez; uygulama ve Kaggle betigi ayni islevleri kullanir.
"""
import cv2
import numpy as np

SIZE = 224
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


def gate_input(img):
    """uint8 HxW / HxWx3 RGB -> 1x3x224x224. Renk korunur: renkli goruntu rontgen olamaz."""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    x = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    return ((x - MEAN) / STD).transpose(2, 0, 1)[None]


def similarity(emb, refs):
    """emb: birim vektor. Donus: modul -> en yakin 5 egitim ornegine ortalama kosinus benzerligi."""
    return {k: float(np.sort(r @ emb)[-5:].mean()) for k, r in refs.items()}


def accept(sims, name, thresholds):
    return sims[name] >= thresholds[name] and max(sims, key=sims.get) == name
