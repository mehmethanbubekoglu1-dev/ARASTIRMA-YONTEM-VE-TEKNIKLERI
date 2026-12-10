"""EduAI-Analyzer Veri Analizi ve Yazılım Test Süreci (PyTest).

Bu dosya, Marmara Üniversitesi Araştırma Yöntem ve Teknikleri dersi kapsamında
geliştirilen EduAI-Analyzer sisteminin üç katmanlı UML mimarisini
(Dataset, StudentRecord, AnalysisResult, DataLoader, DataCleaner,
CorrelationAnalyzer, ReportGenerator) ve 6 yazılım test senaryosunu
(TS-01 – TS-06) tek başına çalıştırılabilir biçimde uygular.

Çalıştırma:
    pytest -v test_eduai_analyzer.py
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import shutil
import zipfile

import pandas as pd
import pytest
from scipy.stats import spearmanr

# ---------------------------------------------------------------------------
# Sabitler ve Kodlama Sözlükleri (Tablo 1 & Bölüm III-B / 3.2)
# ---------------------------------------------------------------------------

GEREKLI_SUTUNLAR: list[str] = [
    "independent_study_time",
    "ai_use_frequency_for_study",
]

SURE_KODU: dict[str, int] = {
    "0-1": 1,
    "1-2": 2,
    "2-3": 3,
    "3-4": 4,
    "4-5": 5,
    "More than 5": 6,
}

# Aralık orta noktaları ve "More than 5" kategorisi için 5.0 saat alt sınır tahmini
SURE_ORTA: dict[str, float] = {
    "0-1": 0.5,
    "1-2": 1.5,
    "2-3": 2.5,
    "3-4": 3.5,
    "4-5": 4.5,
    "More than 5": 5.0,
}

SIK_KODU: dict[str, int] = {
    "Never": 1,
    "Rarely": 2,
    "Occasionally": 3,
    "Almost always": 4,
    "Always": 5,
}

SIK_TR: dict[str, str] = {
    "Never": "Hiç",
    "Rarely": "Nadiren",
    "Occasionally": "Ara sıra",
    "Almost always": "Çoğunlukla",
    "Always": "Her zaman",
}

GRUP_ESLEME: dict[str, str] = {
    "Never": "Hiç/Nadiren",
    "Rarely": "Hiç/Nadiren",
    "Occasionally": "Ara sıra",
    "Almost always": "Çoğunlukla",
    "Always": "Her zaman",
}

GRUP_SIRASI: list[str] = ["Hiç/Nadiren", "Ara sıra", "Çoğunlukla", "Her zaman"]


# ---------------------------------------------------------------------------
# 1. Veri Sınıfları (UML Sınıf Diyagramı)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StudentRecord:
    """Her bir öğrencinin temizlenmiş ve kodlanmış anket yanıtını temsil eder."""

    calisma_suresi: str
    ai_kullanim_sikligi: str
    sure_kodu: int
    sik_kodu: int
    sure_saat_tahmini: float
    grup: str


@dataclass
class Dataset:
    """Yüklenen veri setini ve içerdiği StudentRecord nesnelerini tutar."""

    dosya_yolu: str
    veri: pd.DataFrame
    kayitlar: list[StudentRecord] = field(default_factory=list)

    def satir_sayisi(self) -> int:
        return len(self.veri)


@dataclass(frozen=True)
class AnalysisResult:
    """Spearman korelasyon analizi ve betimleyici özet sonuçlarını tutar."""

    rho: float
    p_degeri: float
    grup_ortalamalari: pd.DataFrame
    n: int
    toplam_saat: float
    ort_saat: float
    yuzde_5ustu: float
    yuzde_yuksek_ai: float

    def yorumla(self) -> str:
        if self.p_degeri < 0.05:
            return (
                f"İki değişken arasında istatistiksel olarak anlamlı bir ilişki "
                f"saptanmıştır (rho = {self.rho:.3f}, p = {self.p_degeri:.3f}, N = {self.n})."
            )
        return (
            f"İki değişken arasında istatistiksel olarak anlamlı bir ilişki "
            f"saptanmamıştır (rho = {self.rho:.3f}, p = {self.p_degeri:.3f}, N = {self.n})."
        )


# ---------------------------------------------------------------------------
# 2. Veri İşleme Sınıfları (UML Sınıf Diyagramı)
# ---------------------------------------------------------------------------


class DataLoader:
    """CSV veya JSON veri setini okur ve gizlilik gereği yalnızca iki sütunu seçer."""

    def __init__(self, format: str = "CSV") -> None:
        self.format = format.upper()
        self.hata_kayitlari: list[str] = []

    def yukle(self, yol: str | Path) -> Dataset:
        dosya = Path(yol)
        if not dosya.exists():
            hata = f"{yol} bulunamadı."
            self.hata_kayitlari.append(hata)
            raise FileNotFoundError(hata)

        if self.format == "JSON" or dosya.suffix.lower() == ".json":
            df = pd.read_json(dosya)
        else:
            df = pd.read_csv(dosya)

        eksik_sutunlar = [s for s in GEREKLI_SUTUNLAR if s not in df.columns]
        if eksik_sutunlar:
            hata = f"Gerekli sütunlar eksik: {eksik_sutunlar}"
            self.hata_kayitlari.append(hata)
            raise ValueError(hata)

        # Gizlilik ve veri minimizasyonu ilkesi: demografik sütunlar dışarıda bırakılır.
        secilen = df[GEREKLI_SUTUNLAR].copy()
        return Dataset(dosya_yolu=str(dosya), veri=secilen)


class DataCleaner:
    """Eksik/geçersiz verileri eler, sıra kodlama ve grup birleştirme işlemlerini yapar."""

    def __init__(self) -> None:
        self.kodlama_sozlugu: dict[str, dict] = {
            "sure_kodu": SURE_KODU,
            "sure_orta": SURE_ORTA,
            "sik_kodu": SIK_KODU,
            "sik_tr": SIK_TR,
            "grup_esleme": GRUP_ESLEME,
        }

    def kodla(self, df: pd.DataFrame) -> pd.DataFrame:
        temiz = df.dropna(subset=GEREKLI_SUTUNLAR).copy()
        temiz["sure_kodu"] = temiz["independent_study_time"].map(SURE_KODU)
        temiz["sure_saat_tahmini"] = temiz["independent_study_time"].map(SURE_ORTA)
        temiz["sik_kodu"] = temiz["ai_use_frequency_for_study"].map(SIK_KODU)
        temiz["sik_tr"] = temiz["ai_use_frequency_for_study"].map(SIK_TR)
        temiz["grup"] = temiz["ai_use_frequency_for_study"].map(GRUP_ESLEME)

        temiz = temiz.dropna(subset=["sure_kodu", "sure_saat_tahmini", "sik_kodu", "grup"]).copy()
        temiz["sure_kodu"] = temiz["sure_kodu"].astype(int)
        temiz["sik_kodu"] = temiz["sik_kodu"].astype(int)
        temiz["sure_saat_tahmini"] = temiz["sure_saat_tahmini"].astype(float)
        return temiz.reset_index(drop=True)

    def temizle(self, dataset: Dataset) -> list[StudentRecord]:
        temiz_df = self.kodla(dataset.veri)
        dataset.veri = temiz_df
        kayitlar = [
            StudentRecord(
                calisma_suresi=row["independent_study_time"],
                ai_kullanim_sikligi=row["ai_use_frequency_for_study"],
                sure_kodu=int(row["sure_kodu"]),
                sik_kodu=int(row["sik_kodu"]),
                sure_saat_tahmini=float(row["sure_saat_tahmini"]),
                grup=str(row["grup"]),
            )
            for _, row in temiz_df.iterrows()
        ]
        dataset.kayitlar = kayitlar
        return kayitlar


# ---------------------------------------------------------------------------
# 3. Analiz ve Raporlama Sınıfları (UML Sınıf Diyagramı)
# ---------------------------------------------------------------------------


class CorrelationAnalyzer:
    """Spearman sıra korelasyonu ve kullanım gruplarına göre özet istatistikleri hesaplar."""

    def grup_ozeti(self, kayitlar: list[StudentRecord]) -> pd.DataFrame:
        if not kayitlar:
            raise ValueError("Grup özeti için en az bir geçerli kayıt gereklidir.")

        df = pd.DataFrame(
            [
                {
                    "grup": k.grup,
                    "sure_saat_tahmini": k.sure_saat_tahmini,
                    "bes_saat_ustu": k.calisma_suresi == "More than 5",
                }
                for k in kayitlar
            ]
        )

        ozet = (
            df.groupby("grup", observed=False)
            .agg(
                kisi_sayisi=("sure_saat_tahmini", "count"),
                ort_saat=("sure_saat_tahmini", lambda s: round(float(s.mean()), 2)),
                bes_saat_ustu_yuzde=("bes_saat_ustu", lambda s: round(float(s.mean() * 100), 1)),
            )
        )
        mevcut_sirali = [g for g in GRUP_SIRASI if g in ozet.index]
        return ozet.reindex(mevcut_sirali)

    def spearman_hesapla(self, kayitlar: list[StudentRecord]) -> AnalysisResult:
        if len(kayitlar) < 2:
            raise ValueError("Spearman korelasyonu için en az iki geçerli kayıt gereklidir.")

        x = [k.sure_kodu for k in kayitlar]
        y = [k.sik_kodu for k in kayitlar]
        rho, p_degeri = spearmanr(x, y)

        n = len(kayitlar)
        toplam_saat = float(sum(k.sure_saat_tahmini for k in kayitlar))
        ort_saat = toplam_saat / n
        yuzde_5ustu = sum(1 for k in kayitlar if k.calisma_suresi == "More than 5") / n * 100
        yuzde_yuksek_ai = (
            sum(1 for k in kayitlar if k.ai_kullanim_sikligi in {"Almost always", "Always"})
            / n
            * 100
        )
        grup_df = self.grup_ozeti(kayitlar)

        return AnalysisResult(
            rho=float(rho),
            p_degeri=float(p_degeri),
            grup_ortalamalari=grup_df,
            n=n,
            toplam_saat=toplam_saat,
            ort_saat=ort_saat,
            yuzde_5ustu=yuzde_5ustu,
            yuzde_yuksek_ai=yuzde_yuksek_ai,
        )


class ReportGenerator:
    """Özet tabloları oluşturur ve CSV, JSON ile ZIP çıktıları olarak dışa aktarır."""

    def __init__(self, cikis_klasoru: str | Path) -> None:
        self.cikis_klasoru = Path(cikis_klasoru)

    def tablo_uret(self, sonuc: AnalysisResult) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {"metrik": "Gözlem sayısı", "deger": sonuc.n, "birim": "kişi"},
                {
                    "metrik": "Toplam haftalık çalışma (alt sınır tahmini)",
                    "deger": round(sonuc.toplam_saat),
                    "birim": "saat/hafta",
                },
                {
                    "metrik": "Ortalama haftalık çalışma (alt sınır tahmini)",
                    "deger": round(sonuc.ort_saat, 2),
                    "birim": "saat/hafta",
                },
                {
                    "metrik": "5 saatten fazla çalışanların oranı",
                    "deger": round(sonuc.yuzde_5ustu, 1),
                    "birim": "%",
                },
                {
                    "metrik": "Yapay zekayı çoğunlukla/her zaman kullananların oranı",
                    "deger": round(sonuc.yuzde_yuksek_ai, 1),
                    "birim": "%",
                },
                {"metrik": "Spearman rho", "deger": round(sonuc.rho, 3), "birim": "birimsiz"},
                {
                    "metrik": "Spearman p-değeri",
                    "deger": round(sonuc.p_degeri, 3),
                    "birim": "birimsiz",
                },
            ]
        )

    def disa_aktar(
        self,
        dataset: Dataset,
        sonuc: AnalysisResult,
        arsivle: bool = True,
    ) -> dict[str, Path]:
        self.cikis_klasoru.mkdir(parents=True, exist_ok=True)

        kullanilan = dataset.veri[GEREKLI_SUTUNLAR].copy()
        kullanilan_csv = self.cikis_klasoru / "kullanilan_veri.csv"
        kullanilan_json = self.cikis_klasoru / "kullanilan_veri.json"
        kullanilan.to_csv(kullanilan_csv, index=False, encoding="utf-8-sig")
        kullanilan.to_json(kullanilan_json, orient="records", force_ascii=False, indent=2)

        ozet_df = self.tablo_uret(sonuc)
        ozet_csv = self.cikis_klasoru / "ozet.csv"
        ozet_json = self.cikis_klasoru / "ozet.json"
        ozet_df.to_csv(ozet_csv, index=False, encoding="utf-8-sig")
        ozet_df.to_json(ozet_json, orient="records", force_ascii=False, indent=2)

        grup_ozet_csv = self.cikis_klasoru / "grup_ozet.csv"
        sonuc.grup_ortalamalari.to_csv(grup_ozet_csv, encoding="utf-8-sig")

        ciktilar: dict[str, Path] = {
            "kullanilan_veri_csv": kullanilan_csv,
            "kullanilan_veri_json": kullanilan_json,
            "ozet_csv": ozet_csv,
            "ozet_json": ozet_json,
            "grup_ozet_csv": grup_ozet_csv,
        }

        if arsivle:
            arsiv_taban = self.cikis_klasoru.parent / "ai_calisma_sonuclar"
            zip_yolu = Path(shutil.make_archive(str(arsiv_taban), "zip", str(self.cikis_klasoru)))
            ciktilar["zip_arsivi"] = zip_yolu

        return ciktilar


# ---------------------------------------------------------------------------
# Yardımcı İşlevler (Uçtan Uca Akış ve Geriye Uyumluluk)
# ---------------------------------------------------------------------------


def veri_yukle(dosya_yolu: str | Path) -> pd.DataFrame:
    return DataLoader().yukle(dosya_yolu).veri


def veri_kodla_ve_temizle(df: pd.DataFrame) -> pd.DataFrame:
    return DataCleaner().kodla(df)


def tam_analiz_calistir(
    dosya_yolu: str | Path,
    cikis_klasoru: str | Path,
    arsivle: bool = True,
) -> tuple[Dataset, AnalysisResult, dict[str, Path]]:
    """Activity diyagramındaki uçtan uca analiz hattını yürütür."""
    dataset = DataLoader().yukle(dosya_yolu)
    kayitlar = DataCleaner().temizle(dataset)
    sonuc = CorrelationAnalyzer().spearman_hesapla(kayitlar)
    ciktilar = ReportGenerator(cikis_klasoru).disa_aktar(dataset, sonuc, arsivle=arsivle)
    return dataset, sonuc, ciktilar


# ---------------------------------------------------------------------------
# PyTest Fixture ve Test Senaryoları (Tablo 2: TS-01 – TS-06)
# ---------------------------------------------------------------------------


@pytest.fixture
def ornek_veri() -> pd.DataFrame:
    """Tüm çalışma süresi ve YZ kullanım kategorileri ile gizli/demografik sütunları içerir."""
    return pd.DataFrame(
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
            "age": [19, 20, 21, 22, 20, 23],
            "gender": ["F", "M", "F", "M", "F", "M"],
            "program": ["CS", "EE", "ME", "CS", "IE", "CS"],
            "response_date": [
                "2025-10-01",
                "2025-10-02",
                "2025-10-03",
                "2025-10-04",
                "2025-10-05",
                "2025-10-06",
            ],
        }
    )


def test_ts01_olmayan_dosya_hatasi():
    """TS-01 (Kara Kutu / Birim): Var olmayan CSV yoluyla yüklemede FileNotFoundError ve hata kaydı."""
    yukleyici = DataLoader(format="CSV")
    with pytest.raises(FileNotFoundError, match="bulunamadı"):
        yukleyici.yukle("olmayan_veri_seti.csv")

    assert len(yukleyici.hata_kayitlari) == 1
    assert "olmayan_veri_seti.csv" in yukleyici.hata_kayitlari[0]


def test_ts02_sira_kodlama(ornek_veri: pd.DataFrame):
    """TS-02 (Birim Testi): Sıra kodları, alt sınır saat dönüşümleri ve sınır değer doğrulaması."""
    temizleyici = DataCleaner()
    sonuc = temizleyici.kodla(ornek_veri)

    assert list(sonuc["sure_kodu"]) == [1, 2, 3, 4, 5, 6]
    assert list(sonuc["sik_kodu"]) == [1, 2, 3, 4, 5, 5]
    assert list(sonuc["sure_saat_tahmini"]) == [0.5, 1.5, 2.5, 3.5, 4.5, 5.0]
    assert list(sonuc["sik_tr"]) == [
        "Hiç",
        "Nadiren",
        "Ara sıra",
        "Çoğunlukla",
        "Her zaman",
        "Her zaman",
    ]

    # Sınır değerler: "0-1" -> 1 (0.5 saat), "More than 5" -> 6 (5.0 saat alt sınır)
    assert sonuc.loc[0, "sure_kodu"] == 1
    assert sonuc.loc[0, "sure_saat_tahmini"] == 0.5
    assert sonuc.loc[5, "sure_kodu"] == 6
    assert sonuc.loc[5, "sure_saat_tahmini"] == 5.0
    assert sonuc.loc[0, "sik_kodu"] == 1
    assert sonuc.loc[4, "sik_kodu"] == 5


def test_ts03_grup_birlestirme(ornek_veri: pd.DataFrame):
    """TS-03 (Birim / Beyaz Kutu): Hiç ve Nadiren gruplarının Hiç/Nadiren altında birleştirilmesi."""
    dataset = Dataset(dosya_yolu="bellek", veri=ornek_veri[GEREKLI_SUTUNLAR].copy())
    kayitlar = DataCleaner().temizle(dataset)

    assert len(kayitlar) == len(ornek_veri) == 6
    assert (dataset.veri["grup"] == "Hiç/Nadiren").sum() == 2
    assert set(dataset.veri["grup"]) == set(GRUP_SIRASI)
    assert not dataset.veri["grup"].isin(["Never", "Rarely", "Hiç", "Nadiren"]).any()

    grup_tablo = CorrelationAnalyzer().grup_ozeti(kayitlar)
    assert int(grup_tablo["kisi_sayisi"].sum()) == len(ornek_veri)
    assert int(grup_tablo.loc["Hiç/Nadiren", "kisi_sayisi"]) == 2
    assert float(grup_tablo.loc["Hiç/Nadiren", "ort_saat"]) == pytest.approx(1.0)
    assert float(grup_tablo.loc["Hiç/Nadiren", "bes_saat_ustu_yuzde"]) == pytest.approx(0.0)
    assert float(grup_tablo.loc["Her zaman", "ort_saat"]) == pytest.approx(4.75)
    assert float(grup_tablo.loc["Her zaman", "bes_saat_ustu_yuzde"]) == pytest.approx(50.0)


def test_ts04_spearman_korelasyon():
    """TS-04 (Birim Testi): Mükemmel pozitif sıralı veriyle Spearman korelasyonu (rho=1.000, p<0.05)."""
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
    dataset = Dataset(dosya_yolu="sentetik", veri=df)
    kayitlar = DataCleaner().temizle(dataset)
    sonuc = CorrelationAnalyzer().spearman_hesapla(kayitlar)

    assert sonuc.n == 5
    assert round(sonuc.rho, 3) == 1.000
    assert sonuc.rho == pytest.approx(1.0, abs=1e-9)
    assert sonuc.p_degeri < 0.05
    assert round(sonuc.p_degeri, 3) == 0.000
    assert "anlamlı bir ilişki saptanmıştır" in sonuc.yorumla()


def test_ts05_csv_json_tutarlilik_ve_gizlilik(tmp_path: Path, ornek_veri: pd.DataFrame):
    """TS-05 (Entegrasyon Testi): CSV/JSON satır-sütun tutarlılığı, gizlilik ve özet dosya uyumu."""
    kaynak = tmp_path / "survey_cleaned_english.csv"
    ornek_veri.to_csv(kaynak, index=False)

    cikis_klasoru = tmp_path / "sonuc"
    _, _, ciktilar = tam_analiz_calistir(kaynak, cikis_klasoru, arsivle=False)

    df_csv = pd.read_csv(ciktilar["kullanilan_veri_csv"])
    df_json = pd.read_json(ciktilar["kullanilan_veri_json"])

    assert len(df_csv) == len(df_json) == len(ornek_veri)
    assert list(df_csv.columns) == GEREKLI_SUTUNLAR
    assert list(df_json.columns) == GEREKLI_SUTUNLAR
    assert df_csv.equals(df_json)

    # Gizlilik ilkesi: demografik sütunların hiçbiri çıktılara alınmamalıdır
    for gizli_sutun in ("age", "gender", "program", "response_date"):
        assert gizli_sutun not in df_csv.columns
        assert gizli_sutun not in df_json.columns

    # JSON formatından doğrudan yeniden yükleme doğrulaması
    json_dataset = DataLoader(format="JSON").yukle(ciktilar["kullanilan_veri_json"])
    assert json_dataset.satir_sayisi() == len(ornek_veri)

    # ozet.csv ve ozet.json tutarlılığı
    ozet_csv = pd.read_csv(ciktilar["ozet_csv"])
    ozet_json = pd.read_json(ciktilar["ozet_json"])
    assert len(ozet_csv) == len(ozet_json) == 7
    assert list(ozet_csv["metrik"]) == list(ozet_json["metrik"])
    assert ozet_csv["deger"].to_list() == pytest.approx(ozet_json["deger"].to_list())


def test_ts06_eksik_veri_temizleme_ve_ozet_uretimi(tmp_path: Path):
    """TS-06 (Sistem Testi): Eksik (NaN) ve geçersiz kayıtların elenip uçtan uca ZIP çıktısı üretimi."""
    ham_anket = pd.DataFrame(
        {
            "independent_study_time": [
                "3-4",
                "More than 5",
                "1-2",
                "More than 5",
                "2-3",
                None,
                "3-4",
                "Gecersiz_Aralik",
            ],
            "ai_use_frequency_for_study": [
                "Never",
                "Rarely",
                "Occasionally",
                "Almost always",
                "Always",
                "Always",
                None,
                "Never",
            ],
            "age": [20, 21, 19, 22, 23, 20, 21, 22],
            "program": ["CS", "CS", "EE", "ME", "IE", "CS", "EE", "ME"],
        }
    )
    ham_csv = tmp_path / "survey_cleaned_english.csv"
    ham_anket.to_csv(ham_csv, index=False)

    cikis_klasoru = tmp_path / "sonuc"
    dataset, sonuc, ciktilar = tam_analiz_calistir(ham_csv, cikis_klasoru, arsivle=True)

    # 8 ham satırdan 2 NaN + 1 geçersiz kategori elenmeli, 5 geçerli kayıt kalmalıdır
    assert dataset.satir_sayisi() == 5
    assert sonuc.n == 5
    assert sonuc.ort_saat == pytest.approx(3.5)
    assert sonuc.yuzde_5ustu == pytest.approx(40.0)
    assert sonuc.yuzde_yuksek_ai == pytest.approx(40.0)
    assert sonuc.p_degeri >= 0.05
    assert "anlamlı bir ilişki saptanmamıştır" in sonuc.yorumla()

    # ozet.json içeriğinin doğrulanması
    ozet_kayitlari = json.loads(ciktilar["ozet_json"].read_text(encoding="utf-8"))
    ozet_sozluk = {satir["metrik"]: satir["deger"] for satir in ozet_kayitlari}
    assert ozet_sozluk["Gözlem sayısı"] == 5
    assert ozet_sozluk["Ortalama haftalık çalışma (alt sınır tahmini)"] == pytest.approx(3.5)
    assert ozet_sozluk["5 saatten fazla çalışanların oranı"] == pytest.approx(40.0)
    assert ozet_sozluk["Yapay zekayı çoğunlukla/her zaman kullananların oranı"] == pytest.approx(40.0)
    assert ozet_sozluk["Spearman rho"] == round(sonuc.rho, 3)
    assert ozet_sozluk["Spearman p-değeri"] == round(sonuc.p_degeri, 3)

    # Uçtan uca ZIP arşivi doğrulaması (ai_calisma_sonuclar.zip)
    zip_yolu = ciktilar["zip_arsivi"]
    assert zip_yolu.exists()
    with zipfile.ZipFile(zip_yolu, "r") as arsiv:
        arsiv_dosyalari = set(arsiv.namelist())

    assert arsiv_dosyalari == {
        "kullanilan_veri.csv",
        "kullanilan_veri.json",
        "ozet.csv",
        "ozet.json",
        "grup_ozet.csv",
    }
