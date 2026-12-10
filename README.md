# ARASTIRMA-YONTEM-VE-TEKNIKLERI (EduAI-Analyzer)

**Marmara Üniversitesi — Araştırma Yöntem ve Teknikleri Final Projesi**  
**Proje Başlığı:** Yapay Zekâ Kullanım Sıklığı ile Haftalık Bağımsız Ders Çalışma Süresi Arasındaki İlişkinin Veri Analizi ve Yazılım Test Süreci  
**Hazırlayan:** Mehmethan Bubekoğlu (Öğrenci No: 361526034)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mehmethanbubekoglu1-dev/ARASTIRMA-YONTEM-VE-TEKNIKLERI/blob/main/AI_ve_Ders_Calisma_Analizi_Final.ipynb)

---

## 1. Proje Özeti

Bu projede üniversite öğrencilerinin yapay zekâ kullanım sıklığı (`ai_use_frequency_for_study`) ile haftalık bağımsız ders çalışma süreleri (`independent_study_time`) arasındaki ilişki, açık erişimli gerçek bir anket veri seti ($N = 357$) üzerinden incelenmiştir. Analiz süreci, üç katmanlı **EduAI-Analyzer** yazılım mimarisiyle modüler hâle getirilmiş, UML diyagramlarıyla (Use Case, Class, Activity) modellenmiş ve **PyTest** ile otomatik yazılım testlerinden geçirilmiştir.

### Temel Bulgular
- **Gözlem sayısı:** $N = 357$ lisans öğrencisi
- **Haftalık ortalama çalışma süresi (alt sınır tahmini):** $4{,}17$ saat/hafta (toplam $\approx 1487$ saat/hafta)
- **Haftada 5 saatten fazla çalışanların oranı:** %51,3
- **Yapay zekâyı "Çoğunlukla" veya "Her zaman" kullananların oranı:** %61,1
- **Spearman sıra korelasyonu:** $\rho = 0{,}038$, $p = 0{,}473$ ($p > 0{,}05$ olduğundan istatistiksel olarak anlamlı bir ilişki bulunmamıştır)

---

## 2. Veri Seti, Gizlilik ve Lisans

- **Veri Seti:** *Study habits and artificial intelligence use among university students: A proportionally stratified survey dataset* (Sürüm 1, 2026)
- **Yazar & Kaynak:** Cristian David Correa Álvarez — Mendeley Data (`survey_cleaned_english.csv`)
- **DOI:** [10.17632/mcwb2ppdsw.1](https://doi.org/10.17632/mcwb2ppdsw.1)
- **Lisans:** CC BY 4.0
- **Gizlilik / Veri Minimizasyonu:** Ham veri setindeki 31 sütundan demografik sütunlar yükleme aşamasında filtrelenir; yalnızca araştırma sorusuyla ilgili 2 sütun işlenir.

---

## 3. Depo Yapısı

| Dosya | Açıklama |
| :--- | :--- |
| `AI_ve_Ders_Calisma_Analizi_Final.ipynb` | Google Colab üzerinde baştan sona çalıştırılabilen final analiz ve test defteri |
| `eduai_analyzer.py` | 3 katmanlı `EduAI-Analyzer` Python modülü (`DataLoader`, `DataCleaner`, `CorrelationAnalyzer`, `ReportGenerator`) |
| `test_eduai_analyzer.py` | PyTest birim, entegrasyon, sistem, kara kutu ve beyaz kutu test senaryoları (`TS-01` – `TS-12`) |
| `survey_cleaned_english.csv` | Mendeley Data (CC BY 4.0) açık lisanslı anket veri seti |
| `requirements.txt` | Projede kullanılan Python kütüphaneleri |
| `UseCase.png`, `Class.png`, `Activity.png` | Sistemin güncel UML diyagramları |
| `sonuc/` *(çalıştırma sonrası)* | Örnek çıktılar (`ozet.csv`, `ozet.json`, `grup_ozet.csv`, `grafikler.png`, `dagilim_isi_haritasi.png`) |

---

## 4. Kullanılan Kütüphaneler

- **pandas** — veri okuma, gizlilik filtresi, temizleme ve tablo üretimi
- **numpy** — sayısal işlemler ve hata çubuğu hesaplamaları
- **scipy** — Spearman sıra korelasyonu ve Kruskal–Wallis $H$ testi
- **matplotlib** — 300 DPI yayın kalitesinde grafikler ve ısı haritası
- **pytest** — otomatik yazılım test doğrulaması

---

## 5. Kurulum ve Çalıştırma

### Seçenek A — Google Colab (Önerilen)
1. Yukarıdaki **Open in Colab** rozetine tıklayın.
2. Üst menüden **Çalışma zamanı → Tümünü çalıştır** seçeneğini çalıştırın.
3. Veri seti yerel çalışma alanında yoksa GitHub deposundan otomatik indirilir; analiz tabloları, grafikler, ZIP arşivi ve PyTest sonuçları sırayla üretilir.

### Seçenek B — Yerel Ortam (Python 3.10+)
```bash
git clone https://github.com/mehmethanbubekoglu1-dev/ARASTIRMA-YONTEM-VE-TEKNIKLERI.git
cd ARASTIRMA-YONTEM-VE-TEKNIKLERI
pip install -r requirements.txt
```

Analizi Python ile çalıştırmak için:
```bash
python -c "from eduai_analyzer import DataLoader, DataCleaner, CorrelationAnalyzer, ReportGenerator; ds=DataLoader().yukle('survey_cleaned_english.csv'); k=DataCleaner().temizle(ds); s=CorrelationAnalyzer().spearman_hesapla(k); print(s.yorumla()); ReportGenerator('sonuc').disa_aktar(ds, s)"
```

PyTest yazılım testlerini çalıştırmak için:
```bash
pytest -v test_eduai_analyzer.py
```

---

## 6. Örnek Çıktılar ve Test Doğrulaması

Notebook çalıştırıldığında `sonuc/` klasörüne aşağıdaki çıktılar kaydedilir ve `ai_calisma_sonuclar.zip` olarak arşivlenir:
- `kullanilan_veri.csv` ve `kullanilan_veri.json` (yalnızca 2 araştırma sütunu)
- `ozet.csv` ve `ozet.json` (7 temel metrik)
- `grup_ozet.csv` (4 kullanım grubuna göre çalışma süresi istatistikleri)
- `grafikler.png` (iki panelli grup karşılaştırma grafiği, 300 DPI)
- `dagilim_isi_haritasi.png` (5×6 çapraz dağılım ısı haritası, 300 DPI)

`pytest -v test_eduai_analyzer.py` komutu makalede raporlanan 6 zorunlu senaryoyu (`TS-01` – `TS-06`) ve 6 ek güvenilirlik/sınır durumu senaryosunu (`TS-07` – `TS-12`) doğrular (**12/12 PASSED**).

---

## 7. Ekip Katkıları

| Ekip Üyesi | Öğrenci No | Görev / Katkı |
| :--- | :--- | :--- |
| Mehmethan Bubekoğlu | 361526034 | Literatür taraması, veri hazırlama (CSV/JSON), `EduAI-Analyzer` mimarisi, UML diyagramları, istatistiksel analiz, Matplotlib grafikleri, PyTest senaryoları, IEEE LaTeX makale, README ve sunum |
