"""Ortak ayarlar: yollar, gorev tanimlari ve egitim hiperparametreleri."""
import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = Path(os.environ.get("TRIYAJ_DATA", Path.home() / "tibbi-triyaj-data"))
RAW, PROCESSED, RUNS = (DATA_ROOT / n for n in ("raw", "processed", "runs"))
MODELS = Path(os.environ.get("TRIYAJ_MODELS", ROOT / "models"))
SAMPLES = DATA_ROOT / "samples"  # test setinden ornekler: {kaynak}_{etiket}_{dosya}
REPORTS = ROOT / "reports"
SEED = 42

DISCLAIMER = (
    "Bu araç tanı aracı değildir; yalnızca eğitim ve ön eleme amaçlıdır. "
    "Sonuçlar bir hekim değerlendirmesinin yerini tutmaz."
)


@dataclass(frozen=True)
class Task:
    name: str
    title: str
    classes: tuple      # etiket sirasi
    channels: int       # diskteki kanal sayisi
    store_size: int     # islenmis goruntu kenari
    input_size: int     # model girdisi
    batch_size: int
    epoch_samples: int  # bir epoch'ta orneklenen goruntu (0 = egitim seti kadar)
    epochs: int
    metric: str         # model secim olcutu (dogrulama)
    vflip: bool
    hflip: bool
    rotate: float
    positive: tuple     # triyaj icin riskli siniflarin indeksleri


TASKS = {
    "chest": Task("chest", "Göğüs röntgeni", ("Pnömoni bulgusu yok", "Pnömoni bulgusu"),
                  1, 384, 320, 32, 12000, 12, "auroc", False, False, 10, (1,)),
    "skin": Task("skin", "Cilt lezyonu", ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"),
                 3, 384, 320, 32, 0, 18, "macro_f1", True, True, 180, (0, 1, 4)),
    "retina": Task("retina", "Diyabetik retinopati",
                   ("0 - Yok", "1 - Hafif", "2 - Orta", "3 - Ağır", "4 - Proliferatif"),
                   3, 512, 448, 16, 0, 20, "qwk", True, True, 180, (2, 3, 4)),
}
ARCHS = {
    "effnetv2s": "tf_efficientnetv2_s.in21k_ft_in1k",
    "convnext_tiny": "convnext_tiny.fb_in22k_ft_in1k",
}

# Prova: butun zinciri GPU olmadan, cok az veriyle calistirir. Ciktisi GERCEK MODEL DEGILDIR.
PROVA = os.environ.get("TRIYAJ_PROVA") == "1"
