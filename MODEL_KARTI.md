# Model kartı

**Bu araç tanı aracı değildir; yalnızca eğitim ve ön eleme amaçlıdır. Sonuçlar bir hekim değerlendirmesinin yerini tutmaz.**

Bu dosya `python -m triyaj.kart` ile `reports/` klasöründen üretilir. Eşikler yalnız doğrulama setinde seçildi.

## Göğüs röntgeni: pnömoni bulgusu

Veri: Kermany (çocuk, 1-5 yaş) ve RSNA Pneumonia Detection Challenge (yetişkin). Seçilen mimari: `effnetv2s` (6. tur).

| Aday (doğrulama başarısı, auroc) | |
|---|---|
| `effnetv2s` | 0,924 |
| `convnext_tiny` | 0,923 |

**Ezberleme denetimi (auroc):** eğitim 0,955, doğrulama 0,924, test 0,927.

| Test grubu | Görüntü | Riskli | AUROC (%95 GA) | Riskliyi yakalama (düşük eşik) | "Düşük risk" denilen riskli | "Yüksek risk" isabeti |
|---|---|---|---|---|---|---|
| Çocuk | 904 | 682 | 0,996 (0,992-0,999) | %99,4 (%98,8-%99,9) | %0,6 | %99,8 |
| Yetişkin | 4172 | 959 | 0,857 (0,839-0,874) | %92,8 (%90,8-%94,6) | %7,2 | %67,5 |

Sınıf bazında doğru bulma oranı (test): Pnömoni bulgusu yok %94,6, Pnömoni bulgusu %66,2.

Kestirme yol denetimi (AUROC, tam görüntü / ortası kapalı): çocuk 0,996 / 0,788, yetişkin 0,857 / 0,636. Çekim yönüne göre yetişkin AUROC: AP 0,818, PA 0,866. Isı haritasının en parlak noktası %57,8 oranında uzman kutusunun içinde (rastgele beklenti %11,9).

Sınırlar:

- Çocuk ve yetişkin görüntüleri farklı kaynaklardan gelir; grup seçimi yanlışsa eşikler de yanlış olur.
- Görüntünün ortası kapatıldığında bile başarı şans düzeyinin (0,5) üstünde kalıyor: model kısmen akciğer dışındaki ipuçlarını kullanıyor. Özellikle çocuk sonucu tek merkezden gelir ve gerçek hayattaki başarıyı büyük olasılıkla abartır.
- RSNA etiketi akciğer opasitesidir; klinik olarak doğrulanmış pnömoni tanısı değildir.

## Cilt lezyonu

Veri: HAM10000 (dermatoskop görüntüleri). Seçilen mimari: `convnext_tiny_guclu` (24. tur).

| Aday (doğrulama başarısı, macro_f1) | |
|---|---|
| `effnetv2s` | 0,765 |
| `effnetv2s_guclu` | 0,745 |
| `convnext_tiny` | 0,758 |
| `convnext_tiny_guclu` | 0,792 |

**Ezberleme denetimi (macro_f1):** eğitim 0,976, doğrulama 0,792, test 0,818.

| Test grubu | Görüntü | Riskli | AUROC (%95 GA) | Riskliyi yakalama (düşük eşik) | "Düşük risk" denilen riskli | "Yüksek risk" isabeti |
|---|---|---|---|---|---|---|
| Tümü | 1467 | 287 | 0,959 (0,941-0,972) | %95,1 (%91,8-%97,5) | %4,9 | %73,0 |

Sınıf bazında doğru bulma oranı (test): akiec %75,0, bcc %81,7, bkl %80,2, df %60,0, mel %86,1, nv %92,1, vasc %90,9.

Sınırlar:

- Eğitim ile doğrulama başarısı arasındaki fark büyük: model eğitim görüntülerini kısmen ezberliyor. Daha sert düzenlileştirme (`_guclu`) farkı azalttı ama kapatmadı.
- `_guclu` adayları, ilk iki adayın test sonucu görüldükten sonra eklendi. Seçim yalnız doğrulamayla yapıldı; yine de test sonucu tamamen bağımsız sayılmaz.
- Yalnız dermatoskop görüntüsüyle eğitildi; telefon fotoğrafında çalışması beklenmez.
- Görüntüler lezyon bazında ayrıldı. Hasta kimliği olmadığı için aynı hastanın farklı lezyonları iki tarafa düşmüş olabilir.
- Nadir sınıflarda test örneği çok az (df 15, vasc 22); bu sınıfların oranları kaba tahmindir.
- Veri ağırlıkla açık tenli kişilerden gelir; koyu tende başarısı ölçülmedi.

## Göz dibi: diyabetik retinopati

Veri: APTOS 2019. Seçilen mimari: `convnext_tiny` (11. tur).

| Aday (doğrulama başarısı, qwk) | |
|---|---|
| `effnetv2s` | 0,909 |
| `convnext_tiny` | 0,926 |

**Ezberleme denetimi (qwk):** eğitim 0,959, doğrulama 0,926, test 0,914.

| Test grubu | Görüntü | Riskli | AUROC (%95 GA) | Riskliyi yakalama (düşük eşik) | "Düşük risk" denilen riskli | "Yüksek risk" isabeti |
|---|---|---|---|---|---|---|
| Tümü | 526 | 202 | 0,988 (0,982-0,994) | %99,5 (%98,5-%100,0) | %0,5 | %90,0 |

Sınıf bazında doğru bulma oranı (test): 0 - Yok %98,9, 1 - Hafif %64,6, 2 - Orta %77,6, 3 - Ağır %56,0, 4 - Proliferatif %62,8.

Sınırlar:

- Hasta kimliği verilmediği için aynı kişinin iki gözü farklı bölümlere düşmüş olabilir; sonuç bir miktar iyimser olabilir.
- İleri evrede (evre 3) test örneği az (25).
- Isı haritası modelin kararında etkili bölgeleri gösterir, lezyonların tam listesini değil: belirgin bir lezyon işaretlenmemiş olabilir.

## Kapı: görüntü doğru türde mi?

Hastalık modelleri kendilerine yabancı görüntüyü ayırt edemedi. Bu yüzden önce ayrı, genel amaçlı bir ağ görüntünün seçilen modüle ait olup olmadığına bakar; değilse risk hesaplanmaz.

- Başka modülün görüntüsünü reddetme (test, en düşük çift): %100,0
- Doğru görüntüyü yanlışlıkla reddetme: göğüs %0,0, cilt %0,3, göz dibi %0,6
- Aynısı, bozulmuş görüntüde (kırpma, parlaklık, JPEG): göğüs %0,7, cilt %0,8, göz dibi %3,6
- İlgisiz 22 görüntüden (fotoğraf, gürültü, düz renk) geçen: 0

Kapı yalnız türü denetler. Aynı türden ama kapsam dışı görüntüyü (örneğin yan göğüs grafisi) yakalaması ölçülmedi.
