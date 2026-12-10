"""EduAI-Analyzer: Yapay Zekâ Kullanımı ve Bağımsız Ders Çalışma Süresi Analiz Modülü.

3 katmanlı mimari (Veri, Veri İşleme, Analiz ve Raporlama) ile gizlilik odaklı
(privacy-by-design) anket analizi, Spearman sıra korelasyonu, Kruskal-Wallis
doğrulaması, yayın kalitesinde görselleştirme ve deterministik arşivleme sağlar.
"""

from __future__ import annotations

import math
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import NoReturn, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kruskal, norm, spearmanr


def tr_sayi(deger: float, basamak: int = 2) -> str:
    """Sayısal değeri Türkçe ondalık virgül biçiminde metne dönüştürür."""
    if deger is None or math.isnan(deger):
        return "Hesaplanamadı"
    return f"{deger:.{basamak}f}".replace(".", ",")


@dataclass(frozen=True)
class StudentRecord:
    """Temizlenmiş ve kodlanmış tekil öğrenci gözlemini temsil eder."""

    calisma_suresi: str
    ai_kullanim_sikligi: str
    sure_kodu: int
    sik_kodu: int
    sure_saat_tahmini: float
    grup: str


@dataclass
class Dataset:
    """Gizlilik filtresinden geçmiş veri kümesi ve kayıt koleksiyonu."""

    dosya_yolu: str
    veri: pd.DataFrame
    kayitlar: list[StudentRecord] = field(default_factory=list)
    ham_satir_sayisi: int = 0
    ham_sutun_sayisi: int = 0
    silinen_satir_sayisi: int = 0

    def satir_sayisi(self) -> int:
        """Aktif veri tablosundaki gözlem sayısını döndürür."""
        return len(self.veri)


@dataclass
class AnalysisResult:
    """Spearman korelasyonu, grup özetleri ve tamamlayıcı istatistik sonuçları."""

    rho: float
    p_degeri: float
    grup_ortalamalari: pd.DataFrame
    n: int
    toplam_saat: float
    ort_saat: float
    yuzde_5ustu: float
    yuzde_yuksek_ai: float
    rho_ci_alt: float | None = None
    rho_ci_ust: float | None = None
    kruskal_h: float | None = None
    kruskal_p: float | None = None
    etki_buyuklugu: str = ""

    def yorumla(self) -> str:
        """Korelasyon bulgusunu akademik Türkçe ifadeyle yorumlar."""
        if math.isnan(self.rho) or math.isnan(self.p_degeri):
            return (
                f"Yetersiz gözlem sayısı veya sabit değişken nedeniyle Spearman "
                f"korelasyonu anlamlılık testi hesaplanamadı (n = {self.n})."
            )

        yon = "pozitif" if self.rho > 0 else "negatif" if self.rho < 0 else "sıfır"
        etki = f" ({self.etki_buyuklugu} düzeyde {yon} yönlü)" if self.etki_buyuklugu else ""
        ga_ek = ""
        if self.rho_ci_alt is not None and self.rho_ci_ust is not None:
            ga_ek = (
                f", %95 GA [{tr_sayi(self.rho_ci_alt, 3)}; "
                f"{tr_sayi(self.rho_ci_ust, 3)}]"
            )

        if self.p_degeri < 0.05:
            return (
                f"Spearman korelasyonu istatistiksel olarak anlamlıdır{etki} "
                f"(rho = {self.rho:.3f}, p = {self.p_degeri:.3f}, n = {self.n}{ga_ek})."
            )
        return (
            f"İki değişken arasında istatistiksel olarak anlamlı bir ilişki "
            f"bulunmamıştır{etki} "
            f"(rho = {self.rho:.3f}, p = {self.p_degeri:.3f}, n = {self.n}{ga_ek})."
        )


class DataLoader:
    """CSV veya JSON kaynaklarından veri minimizasyonu uygulayarak veri yükler."""

    GEREKLI_SUTUNLAR: list[str] = [
        "independent_study_time",
        "ai_use_frequency_for_study",
    ]
    DESTEKLENEN_FORMATLAR: set[str] = {"csv", "json"}

    def __init__(self, fmt: str = "csv") -> None:
        temiz_fmt = fmt.lower().lstrip(".")
        if temiz_fmt not in self.DESTEKLENEN_FORMATLAR:
            raise ValueError(
                f"Desteklenmeyen format: '{fmt}'. Desteklenenler: {sorted(self.DESTEKLENEN_FORMATLAR)}"
            )
        self.format: str = temiz_fmt
        self.hata_kayitlari: list[str] = []

    def _hata_kaydet_ve_firlat(self, exc_type: type[Exception], mesaj: str) -> NoReturn:
        self.hata_kayitlari.append(mesaj)
        raise exc_type(mesaj)

    def yukle(self, yol: str | Path) -> Dataset:
        """Dosyayı okur, zorunlu sütunları doğrular ve gizlilik filtresini uygular."""
        p = Path(yol)
        if not p.exists():
            self._hata_kaydet_ve_firlat(FileNotFoundError, f"Dosya bulunamadı: {yol}")

        uzanti = p.suffix.lower().lstrip(".") or self.format
        if uzanti not in self.DESTEKLENEN_FORMATLAR:
            self._hata_kaydet_ve_firlat(
                ValueError,
                f"Desteklenmeyen dosya uzantısı '.{uzanti}': {yol}",
            )

        try:
            tam_veri = pd.read_json(p) if uzanti == "json" else pd.read_csv(p)
        except (pd.errors.EmptyDataError, pd.errors.ParserError, ValueError) as exc:
            self._hata_kaydet_ve_firlat(
                ValueError, f"Dosya okunamadı veya bozuk ({yol}): {exc}"
            )

        eksik = [c for c in self.GEREKLI_SUTUNLAR if c not in tam_veri.columns]
        if eksik:
            self._hata_kaydet_ve_firlat(ValueError, f"Eksik sütun(lar): {eksik}")

        # Veri gizliliği ve minimizasyonu: yalnızca 2 araştırma sütunu tutulur
        filtreli = tam_veri[self.GEREKLI_SUTUNLAR].copy()
        return Dataset(
            dosya_yolu=str(p),
            veri=filtreli,
            ham_satir_sayisi=len(tam_veri),
            ham_sutun_sayisi=len(tam_veri.columns),
        )


class DataCleaner:
    """Eksik/geçersiz gözlemleri ayıklar, sıra kodlaması ve grup eşlemesi yapar."""

    SURE_KODU: dict[str, int] = {
        "0-1": 1,
        "1-2": 2,
        "2-3": 3,
        "3-4": 4,
        "4-5": 5,
        "More than 5": 6,
    }
    # Aralıkların orta noktaları; 'More than 5' için muhafazakâr alt sınır (5.0 saat)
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
    GRUP_HARITASI: dict[str, str] = {
        "Never": "Hiç/Nadiren",
        "Rarely": "Hiç/Nadiren",
        "Occasionally": "Ara sıra",
        "Almost always": "Çoğunlukla",
        "Always": "Her zaman",
    }
    GRUP_SIRASI: list[str] = ["Hiç/Nadiren", "Ara sıra", "Çoğunlukla", "Her zaman"]
    SURE_SIRASI: list[str] = ["0-1", "1-2", "2-3", "3-4", "4-5", "More than 5"]
    SIK_SIRASI: list[str] = ["Never", "Rarely", "Occasionally", "Almost always", "Always"]

    def __init__(self) -> None:
        self.kodlama_sozlugu: dict[str, dict] = {
            "sure_kodu": self.SURE_KODU,
            "sure_orta": self.SURE_ORTA,
            "sik_kodu": self.SIK_KODU,
            "grup_haritasi": self.GRUP_HARITASI,
        }

    def kodla(self, df: pd.DataFrame) -> pd.DataFrame:
        """Eksik/geçersiz satırları temizler, metin boşluklarını kırpar ve sayısal kodlar üretir."""
        gerekli = DataLoader.GEREKLI_SUTUNLAR
        temiz = df.dropna(subset=gerekli).copy()

        if temiz.empty:
            return pd.DataFrame(
                columns=[
                    "independent_study_time",
                    "ai_use_frequency_for_study",
                    "sure_kodu",
                    "sure_saat_tahmini",
                    "sik_kodu",
                    "ai_grubu",
                ]
            )

        for col in gerekli:
            temiz[col] = temiz[col].astype(str).str.strip()

        temiz["sure_kodu"] = temiz["independent_study_time"].map(self.SURE_KODU)
        temiz["sure_saat_tahmini"] = temiz["independent_study_time"].map(self.SURE_ORTA)
        temiz["sik_kodu"] = temiz["ai_use_frequency_for_study"].map(self.SIK_KODU)
        temiz["ai_grubu"] = pd.Categorical(
            temiz["ai_use_frequency_for_study"].map(self.GRUP_HARITASI),
            categories=self.GRUP_SIRASI,
            ordered=True,
        )

        temiz = (
            temiz.dropna(subset=["sure_kodu", "sik_kodu", "sure_saat_tahmini", "ai_grubu"])
            .reset_index(drop=True)
            .copy()
        )
        temiz["sure_kodu"] = temiz["sure_kodu"].astype(int)
        temiz["sik_kodu"] = temiz["sik_kodu"].astype(int)
        return temiz

    def temizle(self, dataset: Dataset) -> list[StudentRecord]:
        """Veri kümesini temizler, günceller ve `StudentRecord` listesi döndürür."""
        onceki_satir = len(dataset.veri)
        kodlu = self.kodla(dataset.veri)
        dataset.veri = kodlu
        dataset.silinen_satir_sayisi = onceki_satir - len(kodlu)

        kayitlar = [
            StudentRecord(
                calisma_suresi=str(sure_txt),
                ai_kullanim_sikligi=str(ai_txt),
                sure_kodu=int(sk),
                sik_kodu=int(sik),
                sure_saat_tahmini=float(saat),
                grup=str(grp),
            )
            for sure_txt, ai_txt, sk, sik, saat, grp in zip(
                kodlu["independent_study_time"],
                kodlu["ai_use_frequency_for_study"],
                kodlu["sure_kodu"],
                kodlu["sik_kodu"],
                kodlu["sure_saat_tahmini"],
                kodlu["ai_grubu"],
            )
        ]
        dataset.kayitlar = kayitlar
        return kayitlar


class CorrelationAnalyzer:
    """Spearman sıra korelasyonu, Bonett–Wright %95 GA ve Kruskal–Wallis analizi yapar."""

    GRUP_SIRASI: list[str] = DataCleaner.GRUP_SIRASI

    @staticmethod
    def etki_buyuklugu_sinifla(rho: float) -> str:
        """Korelasyon katsayısının mutlak büyüklüğünü sınıflandırır (Cohen/Evans ölçütü)."""
        if math.isnan(rho):
            return ""
        mutlak = abs(rho)
        if mutlak < 0.10:
            return "ihmal edilebilir"
        if mutlak < 0.30:
            return "zayıf"
        if mutlak < 0.50:
            return "orta"
        if mutlak < 0.70:
            return "güçlü"
        return "çok güçlü"

    @staticmethod
    def _spearman_guven_araligi(
        rho: float, n: int, alpha: float = 0.05
    ) -> tuple[float | None, float | None]:
        """Spearman rho için Bonett–Wright (2000) Fisher-z %95 güven aralığını hesaplar."""
        if n < 4 or math.isnan(rho) or abs(rho) >= 1.0:
            return None, None
        z = math.atanh(rho)
        se = math.sqrt((1.0 + (rho ** 2) / 2.0) / (n - 3))
        z_kritik = float(norm.ppf(1.0 - alpha / 2.0))
        alt = math.tanh(z - z_kritik * se)
        ust = math.tanh(z + z_kritik * se)
        return alt, ust

    def grup_ozeti(self, kayitlar: Sequence[StudentRecord]) -> pd.DataFrame:
        """Yapay zekâ kullanım gruplarına göre betimsel çalışma süresi istatistiklerini üretir."""
        if not kayitlar:
            bos = pd.DataFrame(
                columns=["kisi", "ort_saat", "std_saat", "se_saat", "medyan_saat", "yuzde_5ustu"]
            )
            bos.index.name = "ai_grubu"
            return bos

        df = pd.DataFrame(
            [
                {
                    "ai_grubu": k.grup,
                    "sure_saat_tahmini": k.sure_saat_tahmini,
                    "independent_study_time": k.calisma_suresi,
                }
                for k in kayitlar
            ]
        )
        df["ai_grubu"] = pd.Categorical(
            df["ai_grubu"], categories=self.GRUP_SIRASI, ordered=True
        )
        ozet = df.groupby("ai_grubu", observed=True).agg(
            kisi=("sure_saat_tahmini", "size"),
            ort_saat=("sure_saat_tahmini", "mean"),
            std_saat=("sure_saat_tahmini", "std"),
            medyan_saat=("sure_saat_tahmini", "median"),
            yuzde_5ustu=(
                "independent_study_time",
                lambda s: (s == "More than 5").mean() * 100.0,
            ),
        )
        ozet["std_saat"] = ozet["std_saat"].fillna(0.0)
        ozet["se_saat"] = (ozet["std_saat"] / np.sqrt(ozet["kisi"])).round(3)
        ozet["kisi"] = ozet["kisi"].astype(int)
        ozet["ort_saat"] = ozet["ort_saat"].round(2)
        ozet["std_saat"] = ozet["std_saat"].round(2)
        ozet["medyan_saat"] = ozet["medyan_saat"].round(2)
        ozet["yuzde_5ustu"] = ozet["yuzde_5ustu"].round(2)
        return ozet[["kisi", "ort_saat", "std_saat", "se_saat", "medyan_saat", "yuzde_5ustu"]]

    def capraz_tablo(self, kayitlar: Sequence[StudentRecord]) -> pd.DataFrame:
        """5x6 sıralı çapraz frekans tablosunu (AI sıklığı x Çalışma süresi) üretir."""
        if not kayitlar:
            return pd.DataFrame(
                0, index=DataCleaner.SIK_SIRASI, columns=DataCleaner.SURE_SIRASI
            )
        df = pd.DataFrame(
            {
                "ai": pd.Categorical(
                    [k.ai_kullanim_sikligi for k in kayitlar],
                    categories=DataCleaner.SIK_SIRASI,
                    ordered=True,
                ),
                "sure": pd.Categorical(
                    [k.calisma_suresi for k in kayitlar],
                    categories=DataCleaner.SURE_SIRASI,
                    ordered=True,
                ),
            }
        )
        return pd.crosstab(df["ai"], df["sure"], dropna=False)

    def spearman_hesapla(self, kayitlar: Sequence[StudentRecord]) -> AnalysisResult:
        """Spearman korelasyonunu, %95 güven aralığını ve Kruskal–Wallis testini hesaplar."""
        n = len(kayitlar)
        sik = [k.sik_kodu for k in kayitlar]
        sure = [k.sure_kodu for k in kayitlar]
        saatler = [k.sure_saat_tahmini for k in kayitlar]

        if n < 2 or len(set(sik)) < 2 or len(set(sure)) < 2:
            rho, p = float("nan"), float("nan")
        else:
            rho_val, p_val = spearmanr(sik, sure)
            rho, p = float(rho_val), float(p_val)

        ci_alt, ci_ust = self._spearman_guven_araligi(rho, n)

        # Tamamlayıcı parametrik olmayan grup karşılaştırması (Kruskal–Wallis H)
        grup_degerleri = [
            [k.sure_kodu for k in kayitlar if k.grup == g]
            for g in self.GRUP_SIRASI
        ]
        grup_degerleri = [v for v in grup_degerleri if v]
        kruskal_h: float | None = None
        kruskal_p: float | None = None
        if len(grup_degerleri) >= 2 and len({x for g in grup_degerleri for x in g}) > 1:
            h_stat, p_kw = kruskal(*grup_degerleri)
            kruskal_h, kruskal_p = float(h_stat), float(p_kw)

        toplam_saat = float(sum(saatler))
        ort_saat = toplam_saat / n if n else 0.0
        yuzde_5ustu = (
            sum(1 for k in kayitlar if k.calisma_suresi == "More than 5") / n * 100.0
            if n
            else 0.0
        )
        yuzde_yuksek_ai = (
            sum(
                1
                for k in kayitlar
                if k.ai_kullanim_sikligi in ("Almost always", "Always")
            )
            / n
            * 100.0
            if n
            else 0.0
        )

        return AnalysisResult(
            rho=rho,
            p_degeri=p,
            grup_ortalamalari=self.grup_ozeti(kayitlar),
            n=n,
            toplam_saat=toplam_saat,
            ort_saat=ort_saat,
            yuzde_5ustu=yuzde_5ustu,
            yuzde_yuksek_ai=yuzde_yuksek_ai,
            rho_ci_alt=ci_alt,
            rho_ci_ust=ci_ust,
            kruskal_h=kruskal_h,
            kruskal_p=kruskal_p,
            etki_buyuklugu=self.etki_buyuklugu_sinifla(rho),
        )


class ReportGenerator:
    """Özet tabloları, 300 DPI akademik grafikleri ve deterministik ZIP arşivini üretir."""

    SIK_TR_ETIKETLER: dict[str, str] = {
        "Never": "Hiç",
        "Rarely": "Nadiren",
        "Occasionally": "Ara sıra",
        "Almost always": "Çoğunlukla",
        "Always": "Her zaman",
    }
    SURE_TR_ETIKETLER: dict[str, str] = {
        "0-1": "0–1 sa",
        "1-2": "1–2 sa",
        "2-3": "2–3 sa",
        "3-4": "3–4 sa",
        "4-5": "4–5 sa",
        "More than 5": "5+ sa",
    }

    def __init__(self, cikis_klasoru: str | Path = "sonuc") -> None:
        self.cikis_klasoru = Path(cikis_klasoru)
        self.cikis_klasoru.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _guvenli_yuvarla(deger: float, basamak: int) -> float | None:
        if deger is None or math.isnan(deger):
            return None
        return round(deger, basamak)

    def tablo_uret(self, sonuc: AnalysisResult) -> pd.DataFrame:
        """Makale uyumlu 7 temel metriği içeren özet DataFrame üretir."""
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
                    "metrik": "Yapay zekâyı çoğunlukla/her zaman kullananların oranı",
                    "deger": round(sonuc.yuzde_yuksek_ai, 1),
                    "birim": "%",
                },
                {
                    "metrik": "Spearman rho",
                    "deger": self._guvenli_yuvarla(sonuc.rho, 3),
                    "birim": "birimsiz",
                },
                {
                    "metrik": "Spearman p-değeri",
                    "deger": self._guvenli_yuvarla(sonuc.p_degeri, 3),
                    "birim": "birimsiz",
                },
            ]
        )

    def grafik_ciz(
        self,
        sonuc: AnalysisResult,
        kayit_yolu: str | Path | None = None,
        goster: bool = False,
    ) -> Path:
        """Makale Şekil 5 (iki panelli yayın kalitesinde grafik) üretir ve 300 DPI kaydeder."""
        grup_df = sonuc.grup_ortalamalari
        if grup_df.empty:
            raise ValueError("Grafik çizmek için en az bir grup verisi gereklidir.")

        hedef = Path(kayit_yolu) if kayit_yolu else self.cikis_klasoru / "grafikler.png"
        hedef.parent.mkdir(parents=True, exist_ok=True)

        etiketler = [f"{g}\n(n={int(grup_df.loc[g, 'kisi'])})" for g in grup_df.index]
        ort_degerler = grup_df["ort_saat"].to_numpy(dtype=float)
        oran_degerler = grup_df["yuzde_5ustu"].to_numpy(dtype=float)

        # %95 güven aralığı hata çubukları (alt sınır 0'ın altına düşmeyecek biçimde)
        if "se_saat" in grup_df.columns:
            ci_95 = 1.96 * grup_df["se_saat"].to_numpy(dtype=float)
            yerr_alt = np.minimum(ci_95, ort_degerler)
            yerr_ust = ci_95
        else:
            ci_95 = np.zeros_like(ort_degerler)
            yerr_alt = ci_95
            yerr_ust = ci_95

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.1), dpi=150)
        fig.patch.set_facecolor("white")

        baslik_istatistik = (
            f"N = {sonuc.n}; Spearman ρ = {tr_sayi(sonuc.rho, 3)}, "
            f"p = {tr_sayi(sonuc.p_degeri, 3)}"
        )
        fig.suptitle(
            f"Yapay Zekâ Kullanım Gruplarına Göre Bağımsız Çalışma Süresi Analizi "
            f"({baslik_istatistik})",
            fontsize=12,
            fontweight="bold",
            color="#1B263B",
            y=0.97,
        )

        # Panel (a): Ortalama Haftalık Çalışma Süresi + %95 GA hata çubukları
        bars1 = ax1.bar(
            etiketler,
            ort_degerler,
            color="#3A6EA5",
            edgecolor="#1F4068",
            linewidth=0.9,
            width=0.56,
            zorder=3,
            yerr=[yerr_alt, yerr_ust],
            capsize=4,
            error_kw={"ecolor": "#1B263B", "elinewidth": 1.1, "capthick": 1.1, "zorder": 4},
        )
        ax1.axhline(
            sonuc.ort_saat,
            color="#9E2A2B",
            ls="--",
            lw=1.5,
            zorder=5,
            label=f"Genel Ort.: {tr_sayi(sonuc.ort_saat, 2)} sa",
        )
        ust_tavan_1 = max(5.6, float(np.max(ort_degerler + yerr_ust)) * 1.24)
        for b, val, err in zip(bars1, ort_degerler, yerr_ust):
            ax1.text(
                b.get_x() + b.get_width() / 2,
                val + err + ust_tavan_1 * 0.025,
                tr_sayi(val, 2),
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
                color="#1B263B",
            )
        ax1.set_ylim(0, ust_tavan_1)
        ax1.set_ylabel("Ortalama Süre (saat/hafta)", fontsize=10, color="#1B263B")
        ax1.set_title(
            "(a) Ortalama Haftalık Çalışma Süresi (Alt Sınır ± %95 GA)",
            fontsize=10.5,
            fontweight="semibold",
            pad=10,
            color="#1B263B",
        )

        # Panel (b): Haftada 5 Saatten Fazla Çalışanların Oranı
        bars2 = ax2.bar(
            etiketler,
            oran_degerler,
            color="#2E8B8B",
            edgecolor="#1B5E5E",
            linewidth=0.9,
            width=0.56,
            zorder=3,
        )
        ax2.axhline(
            sonuc.yuzde_5ustu,
            color="#9E2A2B",
            ls="--",
            lw=1.5,
            zorder=5,
            label=f"Genel Oran: %{tr_sayi(sonuc.yuzde_5ustu, 1)}",
        )
        ust_tavan_2 = min(108.0, max(70.0, float(np.max(oran_degerler)) * 1.25))
        for b, val in zip(bars2, oran_degerler):
            ax2.text(
                b.get_x() + b.get_width() / 2,
                val + ust_tavan_2 * 0.02,
                f"%{tr_sayi(val, 1)}",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
                color="#1B263B",
            )
        ax2.set_ylim(0, ust_tavan_2)
        ax2.set_ylabel("Oran (%)", fontsize=10, color="#1B263B")
        ax2.set_title(
            "(b) Haftada 5 Saatten Fazla Çalışanların Oranı",
            fontsize=10.5,
            fontweight="semibold",
            pad=10,
            color="#1B263B",
        )

        for ax in (ax1, ax2):
            ax.set_axisbelow(True)
            ax.grid(axis="y", linestyle=":", alpha=0.45, color="#8D99AE", zorder=0)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_color("#4A5568")
            ax.spines["bottom"].set_color("#4A5568")
            ax.tick_params(axis="both", labelsize=9.2, colors="#1B263B")
            ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9, fontsize=8.8)

        dipnot = "Kaynak: Correa Álvarez (2026), Mendeley Data (CC BY 4.0) | Not: '5+ saat' kategorisi muhafazakâr alt sınır (5,0 sa) ile kodlanmıştır."
        fig.text(0.5, 0.01, dipnot, ha="center", fontsize=8.2, color="#5C677D", style="italic")
        fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.92))
        fig.savefig(hedef, dpi=300, bbox_inches="tight")
        if goster:
            plt.show()
        else:
            plt.close(fig)
        return hedef

    def isi_haritasi_ciz(
        self,
        capraz_df: pd.DataFrame,
        sonuc: AnalysisResult,
        kayit_yolu: str | Path | None = None,
        goster: bool = False,
    ) -> Path:
        """5x6 sıralı çapraz dağılımı (satır yüzdesi + gözlem sayısı) ısı haritası olarak çizer."""
        hedef = (
            Path(kayit_yolu)
            if kayit_yolu
            else self.cikis_klasoru / "dagilim_isi_haritasi.png"
        )
        hedef.parent.mkdir(parents=True, exist_ok=True)

        satir_toplam = capraz_df.sum(axis=1).replace(0, np.nan)
        yuzde_matris = capraz_df.div(satir_toplam, axis=0).fillna(0.0) * 100.0
        degerler = yuzde_matris.to_numpy(dtype=float)
        sayilar = capraz_df.to_numpy(dtype=int)

        fig, ax = plt.subplots(figsize=(9.2, 4.8), dpi=150)
        fig.patch.set_facecolor("white")
        vmax = max(float(np.max(degerler)), 1.0)
        im = ax.imshow(degerler, cmap="YlGnBu", aspect="auto", vmin=0, vmax=vmax)

        x_etiket = [self.SURE_TR_ETIKETLER.get(c, str(c)) for c in capraz_df.columns]
        y_etiket = [
            f"{self.SIK_TR_ETIKETLER.get(r, str(r))} (n={int(capraz_df.loc[r].sum())})"
            for r in capraz_df.index
        ]
        ax.set_xticks(range(len(x_etiket)))
        ax.set_xticklabels(x_etiket, fontsize=9.5)
        ax.set_yticks(range(len(y_etiket)))
        ax.set_yticklabels(y_etiket, fontsize=9.5)

        for i in range(degerler.shape[0]):
            for j in range(degerler.shape[1]):
                yuzde = degerler[i, j]
                adet = sayilar[i, j]
                yazi_rengi = "white" if yuzde > vmax * 0.55 else "#1B263B"
                ax.text(
                    j,
                    i,
                    f"%{tr_sayi(yuzde, 1)}\n(n={adet})",
                    ha="center",
                    va="center",
                    fontsize=8.6,
                    fontweight="semibold" if adet > 0 else "normal",
                    color=yazi_rengi,
                )

        cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
        cbar.set_label("Satır İçi Oran (%)", fontsize=9.5, color="#1B263B")

        ax.set_xlabel("Haftalık Bağımsız Ders Çalışma Süresi", fontsize=10, fontweight="semibold", labelpad=8)
        ax.set_ylabel("Yapay Zekâ Kullanım Sıklığı", fontsize=10, fontweight="semibold", labelpad=8)
        ax.set_title(
            f"Yapay Zekâ Kullanım Sıklığı × Haftalık Çalışma Süresi Dağılımı "
            f"(N = {sonuc.n}; ρ = {tr_sayi(sonuc.rho, 3)}, p = {tr_sayi(sonuc.p_degeri, 3)})",
            fontsize=11,
            fontweight="bold",
            color="#1B263B",
            pad=12,
        )
        fig.tight_layout()
        fig.savefig(hedef, dpi=300, bbox_inches="tight")
        if goster:
            plt.show()
        else:
            plt.close(fig)
        return hedef

    def disa_aktar(
        self,
        dataset: Dataset,
        sonuc: AnalysisResult,
        arsivle: bool = True,
        ek_dosyalar: Sequence[str | Path] | None = None,
    ) -> dict[str, str]:
        """Analiz çıktılarını CSV/JSON olarak kaydeder ve isteğe bağlı deterministik ZIP oluşturur."""
        ham_iki_sutun = dataset.veri[DataLoader.GEREKLI_SUTUNLAR]
        csv_yolu = self.cikis_klasoru / "kullanilan_veri.csv"
        json_yolu = self.cikis_klasoru / "kullanilan_veri.json"
        ozet_csv = self.cikis_klasoru / "ozet.csv"
        ozet_json = self.cikis_klasoru / "ozet.json"
        grup_csv = self.cikis_klasoru / "grup_ozet.csv"

        ham_iki_sutun.to_csv(csv_yolu, index=False, encoding="utf-8-sig")
        ham_iki_sutun.to_json(json_yolu, orient="records", force_ascii=False, indent=2)

        ozet_df = self.tablo_uret(sonuc)
        ozet_df.to_csv(ozet_csv, index=False, encoding="utf-8-sig")
        ozet_df.to_json(ozet_json, orient="records", indent=2, force_ascii=False)
        sonuc.grup_ortalamalari.to_csv(grup_csv, encoding="utf-8-sig")

        temel_dosyalar = [csv_yolu, json_yolu, ozet_csv, ozet_json, grup_csv]
        ciktilar: dict[str, str] = {
            "kullanilan_veri_csv": str(csv_yolu),
            "kullanilan_veri_json": str(json_yolu),
            "ozet_csv": str(ozet_csv),
            "ozet_json": str(ozet_json),
            "grup_ozet_csv": str(grup_csv),
        }

        if arsivle:
            zip_yolu = self.cikis_klasoru.parent / "ai_calisma_sonuclar.zip"
            arsivlenecekler = list(temel_dosyalar)
            if ek_dosyalar:
                for ek in ek_dosyalar:
                    ek_p = Path(ek)
                    if ek_p.exists() and ek_p not in arsivlenecekler:
                        arsivlenecekler.append(ek_p)

            with zipfile.ZipFile(zip_yolu, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for dosya in arsivlenecekler:
                    zf.write(dosya, arcname=dosya.name)
            ciktilar["zip"] = str(zip_yolu)

        return ciktilar