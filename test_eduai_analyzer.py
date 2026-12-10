"""EduAI-Analyzer için otomatik birim, entegrasyon, sistem ve sınır durumu testleri."""

import math
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import pandas as pd
import pytest

from eduai_analyzer import (
    CorrelationAnalyzer,
    DataCleaner,
    DataLoader,
    Dataset,
    ReportGenerator,
)


# ============================================================================
# Makale Tablo 2 Zorunlu Testleri (TS-01 – TS-06)
# ============================================================================


def test_ts01_olmayan_dosya_hatasi():
    loader = DataLoader()
    with pytest.raises(FileNotFoundError):
        loader.yukle("olmayan_dosya_12345.csv")
    assert len(loader.hata_kayitlari) == 1


def test_ts02_sira_kodlama():
    cleaner = DataCleaner()
    df = pd.DataFrame(
        {
            "independent_study_time": ["0-1", "More than 5"],
            "ai_use_frequency_for_study": ["Never", "Always"],
        }
    )
    kodlu = cleaner.kodla(df)
    assert list(kodlu["sure_kodu"]) == [1, 6]
    assert list(kodlu["sure_saat_tahmini"]) == [0.5, 5.0]
    assert list(kodlu["sik_kodu"]) == [1, 5]


def test_ts03_grup_birlestirme():
    cleaner = DataCleaner()
    analyzer = CorrelationAnalyzer()
    df = pd.DataFrame(
        {
            "independent_study_time": ["1-2", "3-4", "More than 5"],
            "ai_use_frequency_for_study": ["Never", "Rarely", "Always"],
        }
    )
    ds = Dataset("bellek.csv", df)
    kayitlar = cleaner.temizle(ds)
    ozet = analyzer.grup_ozeti(kayitlar)
    assert "Hiç/Nadiren" in ozet.index
    assert int(ozet.loc["Hiç/Nadiren", "kisi"]) == 2
    assert ozet.loc["Hiç/Nadiren", "ort_saat"] == pytest.approx(2.5, rel=1e-2)


def test_ts04_spearman_korelasyon():
    cleaner = DataCleaner()
    analyzer = CorrelationAnalyzer()
    df = pd.DataFrame(
        {
            "independent_study_time": ["0-1", "1-2", "2-3", "3-4", "4-5"],
            "ai_use_frequency_for_study": [
                "Never",
                "Rarely",
                "Occasionally",
                "Almost always",
                "Always",
            ],
        }
    )
    ds = Dataset("pozitif.csv", df)
    kayitlar = cleaner.temizle(ds)
    sonuc = analyzer.spearman_hesapla(kayitlar)
    assert sonuc.rho == pytest.approx(1.0, abs=1e-6)
    assert sonuc.p_degeri < 0.05
    assert "anlamlıdır" in sonuc.yorumla()


def test_ts05_csv_json_tutarlilik_ve_gizlilik(tmp_path):
    ornek_csv = tmp_path / "ornek.csv"
    pd.DataFrame(
        {
            "student_id": [101, 102, 103],
            "age": [20, 21, 22],
            "independent_study_time": ["2-3", "4-5", "More than 5"],
            "ai_use_frequency_for_study": ["Occasionally", "Almost always", "Always"],
        }
    ).to_csv(ornek_csv, index=False)

    loader = DataLoader()
    ds = loader.yukle(str(ornek_csv))
    assert list(ds.veri.columns) == [
        "independent_study_time",
        "ai_use_frequency_for_study",
    ]

    cleaner = DataCleaner()
    kayitlar = cleaner.temizle(ds)
    sonuc = CorrelationAnalyzer().spearman_hesapla(kayitlar)

    cikis = tmp_path / "sonuc"
    ciktilar = ReportGenerator(str(cikis)).disa_aktar(ds, sonuc, arsivle=False)

    csv_df = pd.read_csv(ciktilar["kullanilan_veri_csv"])
    json_df = pd.read_json(ciktilar["kullanilan_veri_json"])
    assert csv_df.shape == json_df.shape

    ozet_csv = pd.read_csv(ciktilar["ozet_csv"])
    ozet_json = pd.read_json(ciktilar["ozet_json"])
    assert len(ozet_csv) == 7
    assert len(ozet_json) == 7


def test_ts06_eksik_veri_temizleme_ve_ozet_uretimi(tmp_path):
    kirli_csv = tmp_path / "kirli.csv"
    pd.DataFrame(
        {
            "independent_study_time": ["1-2", None, "Gecersiz", "More than 5", "3-4"],
            "ai_use_frequency_for_study": ["Rarely", "Always", "Never", "Almost always", None],
        }
    ).to_csv(kirli_csv, index=False)

    ds = DataLoader().yukle(str(kirli_csv))
    kayitlar = DataCleaner().temizle(ds)
    assert len(kayitlar) == 2
    assert ds.silinen_satir_sayisi == 3

    sonuc = CorrelationAnalyzer().spearman_hesapla(kayitlar)
    cikis = tmp_path / "sonuc"
    ciktilar = ReportGenerator(str(cikis)).disa_aktar(ds, sonuc, arsivle=True)

    zip_dosyasi = Path(ciktilar["zip"])
    assert zip_dosyasi.exists()
    with zipfile.ZipFile(zip_dosyasi, "r") as zf:
        assert len(zf.namelist()) == 5


# ============================================================================
# Ek Güvenilirlik, Sınır Durumu ve Görselleştirme Testleri (TS-07 – TS-12)
# ============================================================================


def test_ts07_eksik_sutun_hatasi(tmp_path):
    bozuk_csv = tmp_path / "eksik_sutun.csv"
    pd.DataFrame({"independent_study_time": ["0-1", "1-2"]}).to_csv(bozuk_csv, index=False)

    loader = DataLoader()
    with pytest.raises(ValueError, match="Eksik sütun"):
        loader.yukle(bozuk_csv)
    assert len(loader.hata_kayitlari) == 1


def test_ts08_json_yukleme_ve_gizlilik(tmp_path):
    ornek_json = tmp_path / "anket.json"
    pd.DataFrame(
        {
            "email": ["a@ornek.edu", "b@ornek.edu"],
            "independent_study_time": ["1-2", "4-5"],
            "ai_use_frequency_for_study": ["Never", "Always"],
        }
    ).to_json(ornek_json, orient="records")

    ds = DataLoader(fmt="json").yukle(ornek_json)
    assert "email" not in ds.veri.columns
    assert ds.satir_sayisi() == 2


def test_ts09_bosluk_kirpma_ve_bos_veri_guvenligi():
    cleaner = DataCleaner()
    df = pd.DataFrame(
        {
            "independent_study_time": [" 0-1 ", " More than 5 "],
            "ai_use_frequency_for_study": [" Never ", " Always "],
        }
    )
    kodlu = cleaner.kodla(df)
    assert list(kodlu["sure_kodu"]) == [1, 6]
    assert list(kodlu["sik_kodu"]) == [1, 5]

    # Tamamen boş veri kümesinde çökmeden güvenli sonuç üretilmeli
    bos_df = pd.DataFrame(
        {"independent_study_time": [None], "ai_use_frequency_for_study": [None]}
    )
    bos_ds = Dataset("bos.csv", bos_df)
    bos_kayitlar = cleaner.temizle(bos_ds)
    assert bos_kayitlar == []
    bos_sonuc = CorrelationAnalyzer().spearman_hesapla(bos_kayitlar)
    assert bos_sonuc.n == 0
    assert math.isnan(bos_sonuc.rho)
    assert "hesaplanamadı" in bos_sonuc.yorumla()


def test_ts10_sabit_degisken_guvenli_sonuc():
    df = pd.DataFrame(
        {
            "independent_study_time": ["2-3", "2-3", "2-3", "2-3"],
            "ai_use_frequency_for_study": ["Never", "Rarely", "Occasionally", "Always"],
        }
    )
    ds = Dataset("sabit.csv", df)
    kayitlar = DataCleaner().temizle(ds)
    sonuc = CorrelationAnalyzer().spearman_hesapla(kayitlar)
    assert math.isnan(sonuc.rho)
    assert math.isnan(sonuc.p_degeri)
    assert "hesaplanamadı" in sonuc.yorumla()


def test_ts11_negatif_ve_anlamsiz_korelasyon_yorumlari():
    analyzer = CorrelationAnalyzer()
    cleaner = DataCleaner()

    # Mükemmel negatif korelasyon
    neg_df = pd.DataFrame(
        {
            "independent_study_time": ["More than 5", "4-5", "3-4", "2-3", "0-1"],
            "ai_use_frequency_for_study": [
                "Never",
                "Rarely",
                "Occasionally",
                "Almost always",
                "Always",
            ],
        }
    )
    neg_sonuc = analyzer.spearman_hesapla(cleaner.temizle(Dataset("neg.csv", neg_df)))
    assert neg_sonuc.rho == pytest.approx(-1.0, abs=1e-6)
    assert "negatif" in neg_sonuc.yorumla()

    # İlişkisiz (simetrik) veri
    notr_df = pd.DataFrame(
        {
            "independent_study_time": ["0-1", "4-5", "0-1", "4-5", "2-3", "2-3"],
            "ai_use_frequency_for_study": [
                "Never",
                "Never",
                "Always",
                "Always",
                "Occasionally",
                "Occasionally",
            ],
        }
    )
    notr_sonuc = analyzer.spearman_hesapla(cleaner.temizle(Dataset("notr.csv", notr_df)))
    assert notr_sonuc.p_degeri >= 0.05
    assert "bulunmamıştır" in notr_sonuc.yorumla()


def test_ts12_grafik_ve_isi_haritasi_uretimi(tmp_path):
    df = pd.DataFrame(
        {
            "independent_study_time": ["0-1", "1-2", "2-3", "3-4", "4-5", "More than 5"],
            "ai_use_frequency_for_study": [
                "Never",
                "Rarely",
                "Occasionally",
                "Almost always",
                "Always",
                "Always",
            ],
        }
    )
    ds = Dataset("grafik.csv", df)
    kayitlar = DataCleaner().temizle(ds)
    analyzer = CorrelationAnalyzer()
    sonuc = analyzer.spearman_hesapla(kayitlar)
    capraz = analyzer.capraz_tablo(kayitlar)

    reporter = ReportGenerator(tmp_path / "sonuc")
    p1 = reporter.grafik_ciz(sonuc, goster=False)
    p2 = reporter.isi_haritasi_ciz(capraz, sonuc, goster=False)

    assert p1.exists() and p1.stat().st_size > 1024
    assert p2.exists() and p2.stat().st_size > 1024