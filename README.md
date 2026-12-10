# ARASTIRMA-YONTEM-VE-TEKNIKLERI (EduAI-Analyzer)

Bu depo, Marmara Üniversitesi Araştırma Yöntem ve Teknikleri dersi kapsamında geliştirdiğim **EduAI-Analyzer** projesinin kaynak kodlarını, UML diyagramlarını, analiz çıktıları ile yazılım testlerini içermektedir.

**Hazırlayan:** Mehmethan Bubekoğlu (361526034)  
**Konu:** Yapay Zekâ Kullanım Sıklığı ile Haftalık Bağımsız Ders Çalışma Süresi Arasındaki İlişkinin Veri Analizi

## Proje Hakkında

Üniversite öğrencilerinin yapay zekâ araçlarını ne sıklıkla kullandıkları ile haftalık kendi başlarına ders çalışma süreleri arasında anlamlı bir bağ olup olmadığını incelemek amacıyla bu projeyi geliştirdim. Analizleri, Mendeley Data üzerinde CC BY 4.0 lisansıyla açık olarak paylaşılan gerçek bir anket veri seti ($N = 357$) üzerinden yürüttüm.

* **Veri Kaynağı:** Correa Álvarez, C. D. (2026). *Study habits and artificial intelligence use among university students: A proportionally stratified survey dataset* (Mendeley Data, Sürüm 1, DOI: `10.17632/mcwb2ppdsw.1`).
* **Veri Gizliliği:** Kaynak dosyadaki 31 sütundan yalnızca analiz için gerekli olan `independent_study_time` (Q9) ve `ai_use_frequency_for_study` (Q20) sütunları kullanılmıştır. Yaş, cinsiyet, bölüm ve yanıt zamanı gibi sütunlar çıktılara dahil edilmemiştir.

## Sistem Mimarisi (UML Diyagramları)

Sistemi tasarlarken okuma, temizleme, analiz ve raporlama adımlarını birbirinden ayırmak için üç UML diyagramı oluşturdum:

1. **Kullanım Durumu Diyagramı (`UseCase.png`):** Araştırmacının veri setini yüklemesi, analizi başlatması (veri okuma, eksik kayıtları temizleme, değişkenleri ayrıştırma ve Spearman hesabı alt adımlarıyla) ve sonuçları grafik veya CSV/JSON formatında dışa aktarması gösterilmektedir.
2. **Sınıf Diyagramı (`CLASS.png`):** Yapıyı üç gruba ayırdım:
   * **Veri Sınıfları:** `Dataset`, `StudentRecord`, `AnalysisResult`
   * **Veri İşleme Sınıfları:** `DataLoader`, `DataCleaner`
   * **Analiz ve Raporlama Sınıfları:** `CorrelationAnalyzer`, `ReportGenerator`
3. **Etkinlik Diyagramı (`Activity1.png`):** Dosya kontrolü, hata durumunda kayıt tutulması, Pandas ile temizleme, sıra kodlarına dönüştürme, Spearman korelasyonu hesabı ve sonuçların ZIP arşivi olarak kaydedilmesi adımlarını göstermektedir.

## Depodaki Dosyalar

| Dosya Adı | İçeriği |
| :--- | :--- |
| `Hafta6_AI_ve_Ders_Calisma_Analizi (6).ipynb` | Veri hazırlama, istatistiksel hesaplamalar ve grafiklerin yer aldığı Colab defteri |
| `test_eduai_analyzer.py` | 7 UML sınıfının Python uygulaması ve 6 senaryolu PyTest test kodları |
| `UseCase.png`, `CLASS.png`, `Activity1.png` | Sistemin güncel UML diyagramları |
| `ai_calisma_sonuclar.zip` | Analiz sonucunda üretilen CSV, JSON ve grafik dosyaları |
| `README.md` | Proje açıklaması, kurulum ve çalıştırma adımları |

## Kurulum ve Çalıştırma

Projeyi yerel ortamda veya Google Colab üzerinde çalıştırmak için Python 3.10 ve üzeri sürüm ile aşağıdaki kütüphaneler gereklidir:

```bash
pip install pandas scipy matplotlib pytest
```

**Analizi Çalıştırmak İçin:**
1. Mendeley Data sayfasından `survey_cleaned_english.csv` dosyasını indirip çalışma klasörüne ekleyin.
2. `Hafta6_AI_ve_Ders_Calisma_Analizi (6).ipynb` dosyasını Google Colab veya Jupyter Notebook üzerinde açıp tüm hücreleri sırayla çalıştırın.

**Yazılım Testlerini Çalıştırmak İçin:**
Terminalde depo dizinine geçerek aşağıdaki komutu çalıştırabilirsiniz:

```bash
pytest -v test_eduai_analyzer.py
```

## Öne Çıkan Bulgular ve Test Çıktısı

* Katılımcıların %51,3'ü haftada 5 saatten fazla ders çalışmakta, %61,1'i ise yapay zekâ araçlarını çoğunlukla veya her zaman kullanmaktadır.
* Aralık orta noktalarıyla hesaplanan haftalık ortalama çalışma süresi en az **4,17 saat/hafta** olarak bulunmuştur.
* Sıralı veriler için uygulanan Spearman korelasyonu sonucunda iki değişken arasında istatistiksel olarak anlamlı bir ilişki görülmemiştir ($\rho = 0,038$, $p = 0,473$).

**PyTest Çıktısı:**
```txt
============================= test session starts ==============================
platform linux -- Python 3.13.18, pytest-9.2.0, pluggy-1.7.0 -- /usr/bin/python3
cachedir: .pytest_cache
rootdir: /content
plugins: typeguard-4.6.1, langsmith-0.16.6, anyio-4.16.0, platformdirs-4.14.9
collected 6 items                                                              

test_eduai_analyzer.py::test_ts01_olmayan_dosya_hatasi PASSED            [ 16%]
test_eduai_analyzer.py::test_ts02_sira_kodlama PASSED                    [ 33%]
test_eduai_analyzer.py::test_ts03_grup_birlestirme PASSED                [ 50%]
test_eduai_analyzer.py::test_ts04_spearman_korelasyon PASSED             [ 66%]
test_eduai_analyzer.py::test_ts05_csv_json_tutarlilik_ve_gizlilik PASSED [ 83%]
test_eduai_analyzer.py::test_ts06_eksik_veri_temizleme_ve_ozet_uretimi PASSED [100%]

============================== 6 passed in 1.64s ===============================
```
## Katkı Bilgisi

* **Mehmethan Bubekoğlu (361526034):** Veri setinin hazırlanması, istatistiksel analizler, grafik çizimleri, UML diyagramları, PyTest test senaryoları, akademik makale ve GitHub/Colab dokümantasyonu.
