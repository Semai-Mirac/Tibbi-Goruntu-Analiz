"""Egitimde ve uygulamada AYNEN kullanilan on isleme. Cikti: HxW (chest) ya da HxWx3 RGB uint8."""
import cv2
import numpy as np


def dicom_to_uint8(ds):
    a = ds.pixel_array
    if a.ndim == 3 and a.shape[-1] not in (3, 4):
        a = a[0]  # cok kareli dosyada ilk kare
    if a.dtype != np.uint8:
        from pydicom.pixels import apply_voi_lut
        a = apply_voi_lut(a, ds)  # cihazin pencere ayari; yoksa degismez
        a = cv2.normalize(a.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return 255 - a if ds.get("PhotometricInterpretation") == "MONOCHROME1" else a


def _square_crop(img):
    h, w = img.shape[:2]
    s = min(h, w)
    y, x = (h - s) // 2, (w - s) // 2
    return img[y:y + s, x:x + s]


def _crop_fundus(img):
    """Siyah kenarligi at, kareye tamamla."""
    # Esik parlakliga gore: karanlik fotograflarda da calissin.
    gray = img.max(axis=2)
    mask = gray > max(10, 0.08 * float(np.percentile(gray, 99)))
    ys, xs = np.where(mask.mean(axis=1) > 0.02)[0], np.where(mask.mean(axis=0) > 0.02)[0]
    if len(ys) > 32 and len(xs) > 32:
        img = img[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]
    h, w = img.shape[:2]
    s = max(h, w)
    top, left = (s - h) // 2, (s - w) // 2
    return cv2.copyMakeBorder(img, top, s - h - top, left, s - w - left, cv2.BORDER_CONSTANT, value=0)


def preprocess(img, task):
    """img: uint8, HxW ya da HxWx3 (RGB)."""
    if task.name == "chest":
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        # Orani bilerek koruma: en-boy orani Kermany'de sinifla iliskili bir kestirme yol.
    else:
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        img = _square_crop(img) if task.name == "skin" else _crop_fundus(img)
    s = task.store_size
    interp = cv2.INTER_AREA if min(img.shape[:2]) >= s else cv2.INTER_CUBIC
    return cv2.resize(img, (s, s), interpolation=interp)
