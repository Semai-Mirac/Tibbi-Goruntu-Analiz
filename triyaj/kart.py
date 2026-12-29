"""reports/*.json -> MODEL_KARTI.md. Sayilar elle yazilmaz: python -m triyaj.kart"""
import json

from .config import DISCLAIMER, REPORTS, TASKS

BASLIK = dict(chest="Göğüs röntgeni: pnömoni bulgusu", skin="Cilt lezyonu", retina="Göz dibi: diyabetik retinopati")
VERI = dict(chest="Kermany (çocuk, 1-5 yaş) ve RSNA Pneumonia Detection Challenge (yetişkin)", skin="HAM10000 (dermatoskop görüntüleri)",
            retina="APTOS 2019")
SINIR = dict(
    chest=["Çocuk ve yetişkin görüntüleri farklı kaynaklardan gelir; grup seçimi yanlışsa eşikler de yanlış olur.",
           "Görüntünün ortası kapatıldığında bile başarı şans düzeyinin (0,5) üstünde kalıyor: model kısmen akciğer dışındaki ipuçlarını kullanıyor. Özellikle çocuk sonucu tek merkezden gelir ve gerçek hayattaki başarıyı büyük olasılıkla abartır.",
           "RSNA etiketi akciğer opasitesidir; klinik olarak doğrulanmış pnömoni tanısı değildir."],
    skin=["Eğitim ile doğrulama başarısı arasındaki fark büyük: model eğitim görüntülerini kısmen ezberliyor. Daha sert düzenlileştirme (`_guclu`) farkı azalttı ama kapatmadı.",
          "`_guclu` adayları, ilk iki adayın test sonucu görüldükten sonra eklendi. Seçim yalnız doğrulamayla yapıldı; yine de test sonucu tamamen bağımsız sayılmaz.",
          "Yalnız dermatoskop görüntüsüyle eğitildi; telefon fotoğrafında çalışması beklenmez.",
          "Görüntüler lezyon bazında ayrıldı. Hasta kimliği olmadığı için aynı hastanın farklı lezyonları iki tarafa düşmüş olabilir.",
          "Nadir sınıflarda test örneği çok az (df 15, vasc 22); bu sınıfların oranları kaba tahmindir.",
          "Veri ağırlıkla açık tenli kişilerden gelir; koyu tende başarısı ölçülmedi."],
    retina=["Hasta kimliği verilmediği için aynı kişinin iki gözü farklı bölümlere düşmüş olabilir; sonuç bir miktar iyimser olabilir.",
            "İleri evrede (evre 3) test örneği az (25).",
            "Isı haritası modelin kararında etkili bölgeleri gösterir, lezyonların tam listesini değil: belirgin bir lezyon işaretlenmemiş olabilir."])


def s(v, n=3):
    return f"{v:.{n}f}".replace(".", ",")


def yuzde(v):
    return "%" + s(100 * v, 1)


def kart(name):
    r = json.loads((REPORTS / f"{name}.json").read_text(encoding="utf-8"))
    o = r["secim_olcutu"]
    L = [f"## {BASLIK[name]}", "", f"Veri: {VERI[name]}. Seçilen mimari: `{r['secilen_mimari']}` ({r['epoch'] + 1}. tur).", "",
         "| Aday (doğrulama başarısı, " + o + ") | |", "|---|---|"]
    L += [f"| `{k}` | {s(v)} |" for k, v in r["dogrulama_adaylari"].items()]
    L += ["", f"**Ezberleme denetimi ({o}):** eğitim {s(r['egitim_sondasi'][o])}, doğrulama {s(r['dogrulama'][o])}, test {s(r['test'][o])}.", "",
          "| Test grubu | Görüntü | Riskli | AUROC (%95 GA) | Riskliyi yakalama (düşük eşik) | \"Düşük risk\" denilen riskli | \"Yüksek risk\" isabeti |", "|---|---|---|---|---|---|---|"]
    for g, t in r["triyaj"].items():
        c, d = t["auroc_ci"], t["duyarlilik_dusuk_esik_ci"]
        L.append(f"| {dict(child='Çocuk', adult='Yetişkin').get(g, 'Tümü')} | {t['n']} | {t['pozitif']} | {s(t['auroc'])} ({s(c[0])}-{s(c[1])}) | "
                 f"{yuzde(t['duyarlilik_dusuk_esik'])} ({yuzde(d[0])}-{yuzde(d[1])}) | {yuzde(1 - t['duyarlilik_dusuk_esik'])} | {yuzde(t['ppv_yuksek'])} |")
    L += ["", "Sınıf bazında doğru bulma oranı (test): " + ", ".join(f"{k} {yuzde(v)}" for k, v in r["sinif_duyarliligi"].items()) + "."]
    if d := r.get("denetim"):
        L += ["", "Kestirme yol denetimi (AUROC, tam görüntü / ortası kapalı): "
              f"çocuk {s(d['auroc_tam_kermany'])} / {s(d['auroc_merkez_kapali_kermany'])}, yetişkin {s(d['auroc_tam_rsna'])} / {s(d['auroc_merkez_kapali_rsna'])}. "
              f"Çekim yönüne göre yetişkin AUROC: AP {s(d['auroc_rsna_AP'])}, PA {s(d['auroc_rsna_PA'])}. "
              f"Isı haritasının en parlak noktası {yuzde(d['gradcam_isaret_oyunu'])} oranında uzman kutusunun içinde (rastgele beklenti {yuzde(d['gradcam_rastgele_beklenti'])})."]
    return "\n".join(L + ["", "Sınırlar:", ""] + [f"- {x}" for x in SINIR[name]])


def kapi():
    r = json.loads((REPORTS / "gate.json").read_text(encoding="utf-8"))
    ad = dict(chest="göğüs", skin="cilt", retina="göz dibi")
    f = lambda d: ", ".join(f"{ad[k]} {yuzde(v)}" for k, v in d.items())
    i = r["ilgisiz_fotograf"]
    return "\n".join([
        "## Kapı: görüntü doğru türde mi?", "",
        "Hastalık modelleri kendilerine yabancı görüntüyü ayırt edemedi. Bu yüzden önce ayrı, genel amaçlı bir ağ görüntünün seçilen modüle ait olup olmadığına bakar; değilse risk hesaplanmaz.", "",
        f"- Başka modülün görüntüsünü reddetme (test, en düşük çift): {yuzde(min(r['yanlis_modulde_ret'].values()))}",
        f"- Doğru görüntüyü yanlışlıkla reddetme: {f(r['dogru_modulde_yanlis_ret'])}",
        f"- Aynısı, bozulmuş görüntüde (kırpma, parlaklık, JPEG): {f(r['bozulmus_goruntude_yanlis_ret'])}",
        f"- İlgisiz {i['n']} görüntüden (fotoğraf, gürültü, düz renk) geçen: {len(set(sum(i['kabul_edilen'].values(), [])))}", "",
        "Kapı yalnız türü denetler. Aynı türden ama kapsam dışı görüntüyü (örneğin yan göğüs grafisi) yakalaması ölçülmedi."])


if __name__ == "__main__":
    var = [t for t in TASKS if (REPORTS / f"{t}.json").exists()]
    out = REPORTS.parent / "MODEL_KARTI.md"
    out.write_text("\n\n".join(["# Model kartı", f"**{DISCLAIMER}**", "Bu dosya `python -m triyaj.kart` ile `reports/` klasöründen üretilir. Eşikler yalnız doğrulama setinde seçildi.",
                                *map(kart, var), kapi()]) + "\n", encoding="utf-8", newline="\n")
    print(out, var)
