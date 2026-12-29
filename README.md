# Tıbbi görüntü triyajı

> **Tanı aracı değildir.** Yalnızca eğitim ve ön eleme amaçlıdır; hekim değerlendirmesinin yerini tutmaz. Klinik kullanım için onaylanmadı.

Görüntü yüklenir, model risk sınıfını (düşük, belirsiz, yüksek) ve kararında etkili olan bölgeleri gösteren Grad-CAM ısı haritasını verir.

| Modül | Veri | Risk sayılan |
|---|---|---|
| Göğüs röntgeni | Kermany (çocuk), RSNA (yetişkin) | pnömoni bulgusu |
| Cilt lezyonu | HAM10000 | malign veya öncül lezyon |
| Göz dibi | APTOS 2019 | sevk gerektiren diyabetik retinopati |

Ölçülen başarı ve sınırlar: [MODEL_KARTI.md](MODEL_KARTI.md).

## Klasörler

| Yol | İçerik |
|---|---|
| `app/` | web arayüzü ve FastAPI sunucusu |
| `triyaj/` | veri hazırlama, eğitim, değerlendirme, kapı, ısı haritası |
| `kaggle/` | eğitimi Kaggle'a gönderen betikler |
| `models/` | eğitilmiş modeller (ağırlıklar git'e girmez) |
| `reports/` | son modellerin test raporları |
| `egitim_kayitlari/` | her turun eğitim ve doğrulama ölçümleri, veri özetleri |
| `tests/` | otomatik testler |

## Çalıştırma

Windows'ta `baslat.bat` dosyasına çift tıklamak yeterlidir (Python 3.13 gerekir; adres http://localhost:8010). Elle:

```powershell
pip install -r requirements.txt
```
```powershell
python -m uvicorn app.main:app --port 8000
```

Ardından http://localhost:8000 açılır. `models/` klasöründe kapı dosyaları (`gate.onnx`, `gate.npz`, `gate.json`) ve her modül için `<modül>.onnx` ile `<modül>.json` bulunmalıdır. Ağırlıklar depoya konmaz: iki dosya GitHub'ın 100 MB sınırını aşar; paylaşmak için GitHub Releases kullanılabilir. Kapı yoksa hiçbir modül açılmaz; modeli olmayan modül arayüzde kapalı görünür.

## Nasıl çalışır

1. **Kapı** görüntünün seçilen modüle ait olup olmadığını denetler. Değilse risk hesaplanmaz.
2. **Sınıflandırıcı** (transfer learning ile eğitilmiş CNN) olasılıkları ve ısı haritasını üretir.
3. **Kalibrasyon** olasılıkları düzeltir, doğrulama setinde seçilmiş iki eşikle risk sınıfına çevirir.

Yüklenen görüntü yalnız değerlendirme süresince bellekte tutulur.

## Eğitim

Eğitim Kaggle GPU'sunda, gizli not defterlerinde yapılır (Kaggle hesabı, `~/.kaggle/kaggle.json` kimlik dosyası veya `KAGGLE_USERNAME` ortam değişkeni ve yarışma kurallarının kabulü gerekir):

```powershell
python kaggle/push.py skin
```

`--cpu` küçük bir prova çalıştırır. `--guclu` ezberlemeye karşı daha sert düzenlileştirme (mixup, cutmix, dropout 0,5) kullanır ve önceki koşunun modelleriyle doğrulamada yarışır; seçilen cilt modeli böyle eğitildi. `kaggle/push_gate.py` kapı modelini kurar.

Overfitting ve veri sızıntısına karşı:

- Veri %70/15/15 ayrılır; aynı hasta (RSNA, Kermany) ya da aynı lezyon (HAM10000) tek bölümde kalır, birbirine çok benzeyen kopyalar birleştirilir.
- İki mimari denenir; seçim, eşikler ve erken durdurma yalnız doğrulama setini kullanır. Test seti seçimde kullanılmaz.
- Her turda eğitim ve doğrulama başarısı yan yana ölçülür.

## Testler

```powershell
python -m pytest -q tests/test_app.py
```

Örnek görüntü isteyen testler, `%USERPROFILE%\tibbi-triyaj-data\samples\<modül>` boşsa atlanır; görüntüler lisans nedeniyle depoda yoktur. `tests/test_pipeline.py` PyTorch ister ve Kaggle'da her eğitimin sonunda çalışır.

## Lisans ve veri koşulları

- **Kaynak kodu:** [Apache License 2.0](LICENSE) ve [NOTICE](NOTICE) bildirim koşulları altında lisanslanmıştır.
- **Veri setleri ve model ağırlıkları:** HAM10000 **CC BY-NC-SA 4.0** ile, Kermany **CC BY 4.0** ile yayımlanır; RSNA ve APTOS yarışma kurallarına (yalnızca ticari olmayan araştırma ve eğitim kullanımı) tabidir. Bu nedenle eğitilmiş model ağırlıkları **ticari kullanıma uygun değildir**. Veri setleri ve hasta görüntüleri depoda yer almaz. Ayrıntılı atıflar ve üçüncü taraf bileşen lisansları için: [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
