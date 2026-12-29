# Üçüncü Taraf Lisansları ve Veri Seti Bildirimleri

Bu belge, **Tıbbi Görüntü Triyajı** projesinde kullanılan eğitim veri setlerinin, türetilmiş model ağırlıklarının, ön eğitimli derin öğrenme mimarilerinin ve açık kaynak kütüphanelerin lisans koşullarını açıklar.

> [!IMPORTANT]
> Depodaki özgün yazılım kaynak kodu [Apache License 2.0](LICENSE) ile lisanslanmıştır. Ancak **eğitilmiş model ağırlıkları (`models/*.onnx`, `models/*.npz`)** aşağıda belirtilen veri setlerinden türetildiği için **ticari kullanıma uygun değildir**; yalnızca ticari olmayan eğitim ve akademik araştırma amaçlarıyla kullanılabilir. Depoda hiçbir hasta görüntüsü bulunmaz.

---

## 1. Eğitim Veri Setleri ve Türetilmiş Model Ağırlıkları

### HAM10000 (`skin` — Cilt Lezyonu Modülü)
* **Lisans:** [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/)
* **Koşullar:** Ticari amaçla kullanılamaz (`NonCommercial`). Bu veri setinden türetilen `skin.onnx` model ağırlıkları paylaşıldığında aynı lisansla (`CC BY-NC-SA 4.0`) ve kaynak gösterilerek paylaşılmalıdır.
* **Atıf:**
  > Tschandl, P., Rosendahl, C. & Kittler, H. *The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions.* Sci. Data 5, 180161 (2018). https://doi.org/10.1038/sdata.2018.161

### Kermany Chest X-Ray Images (`chest` — Çocuk Göğüs Röntgeni Grubu)
* **Lisans:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
* **Koşullar:** Kaynak gösterilmesi (`Attribution`) zorunludur.
* **Atıf:**
  > Kermany, D. S. et al. *Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning.* Cell 172(5), 1122–1131 (2018). https://doi.org/10.1016/j.cell.2018.02.010

### RSNA Pneumonia Detection Challenge & NIH ChestX-ray14 (`chest` — Yetişkin Grubu & `triyaj/rsna_hasta.npz`)
* **Lisans:** NIH Clinical Center ChestX-ray14 görüntüleri **CC0 1.0** kapsamındadır; RSNA etiketleri ve Kaggle yarışma verisi **yalnızca ticari olmayan akademik araştırma ve eğitim kullanımına** açıktır. Depodaki `triyaj/rsna_hasta.npz` dosyası yalnızca RSNA tarafından yayımlanan anonim görüntü-hasta grup eşleme numaralarını içerir.
* **Atıf:**
  > Shih, G. et al. *Augmenting the National Institutes of Health Chest Radiograph Dataset with Expert Annotations of Possible Pneumonia.* Radiology: Artificial Intelligence 1(1), e180041 (2019). https://doi.org/10.1148/ryai.2019180041
  >
  > Wang, X. et al. *ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases.* IEEE CVPR, 3462–3471 (2017).

### APTOS 2019 Blindness Detection (`retina` — Diyabetik Retinopati Modülü)
* **Lisans:** Kaggle Yarışma Kuralları (Asia Pacific Tele-Ophthalmology Society) — **Yalnızca ticari olmayan araştırma, yarışma ve eğitim amaçlı kullanım.**
* **Kaynak:** https://www.kaggle.com/competitions/aptos2019-blindness-detection

---

## 2. Ön Eğitimli Ağ Omurgaları (Pretrained Backbones)

Eğitim ve kapı denetimi aşamalarında `timm` (`pytorch-image-models`) üzerinden aşağıdaki ön eğitimli ağlar kullanılmıştır:

| Ağ / Ağırlık Kimliği | Kullanım Yeri | Lisans |
|---|---|---|
| `tf_efficientnetv2_s.in21k_ft_in1k` | Göğüs röntgeni (`chest.onnx`) ve aday modeller | Apache-2.0 |
| `convnext_tiny.fb_in22k_ft_in1k` | Cilt (`skin.onnx`) ve göz dibi (`retina.onnx`) | MIT (Meta Platforms, Inc.) |
| `efficientnet_b0.ra_in1k` | Alan dışı görüntü kapısı (`gate.onnx`) | Apache-2.0 |

---

## 3. Açık Kaynak Yazılım Kütüphaneleri

Projenin çalışma zamanı ve eğitim betikleri aşağıdaki açık kaynak paketlere dayanır (tam sürümler için [requirements.txt](requirements.txt)):

| Paket | Lisans |
|---|---|
| FastAPI | MIT License |
| Uvicorn | BSD-3-Clause License |
| python-multipart | Apache-2.0 License |
| ONNX Runtime (`onnxruntime`) | MIT License |
| OpenCV (`opencv-python-headless`) | Apache-2.0 License |
| NumPy | BSD-3-Clause License |
| SciPy | BSD-3-Clause License |
| Pillow (PIL) | MIT-CMU License |
| pydicom | MIT License |
| PyTorch (`torch`) | BSD-3-Clause License |
| `timm` (`pytorch-image-models`) | Apache-2.0 License |
| scikit-learn | BSD-3-Clause License |
| scikit-image | BSD-3-Clause License |
| pandas | BSD-3-Clause License |
| pytest / httpx | MIT / BSD-3-Clause License |
| Kaggle API (`kaggle`) | Apache-2.0 License |
