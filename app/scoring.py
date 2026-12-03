"""Risk skoru, risk seviyesi ve SHAP tabanlı Türkçe nedenler."""
import joblib
import numpy as np
import pandas as pd
import shap

from features import FEATURES

# Özellik adı -> (kısa Türkçe ad, değeri yazan fonksiyon)
ACIKLAMA = {
    "r_n": ("Yorum sayısı", lambda v: f"{v:.0f}"),
    "r_mean": ("Ortalama puan", lambda v: f"{v:.2f}"),
    "r_std": ("Puanların dağınıklığı", lambda v: f"{v:.2f}"),
    "r_share5": ("5 yıldızlı yorum oranı", lambda v: f"%{v * 100:.0f}"),
    "r_share12": ("1-2 yıldızlı yorum oranı", lambda v: f"%{v * 100:.0f}"),
    "r_entropy": ("Puan çeşitliliği", lambda v: f"{v:.2f}"),
    "t_max_week": ("En yoğun haftadaki yorum sayısı", lambda v: f"{v:.0f}"),
    "t_mean_week": ("Haftalık ortalama yorum sayısı", lambda v: f"{v:.1f}"),
    "t_burst": ("Yorum yoğunluk patlaması", lambda v: f"{v:.1f} kat"),
    "t_span_days": ("İlk ve son yorum arası süre", lambda v: f"{v:.0f} gün"),
    "t_early_share": ("İlk 30 günde gelen yorum payı", lambda v: f"%{v * 100:.0f}"),
    "t_early5": ("İlk 30 gündeki 5 yıldız oranı", lambda v: f"%{v * 100:.0f}"),
    "t_drift": ("Puan eğilimi (ikinci yarı - ilk yarı)", lambda v: f"{v:+.2f}"),
    "x_len_mean": ("Ortalama yorum uzunluğu", lambda v: f"{v:.0f} kelime"),
    "x_len_std": ("Yorum uzunluğu farkı", lambda v: f"{v:.0f}"),
    "x_excl": ("Yorum başına ünlem sayısı", lambda v: f"{v:.2f}"),
    "x_dup": ("Birebir aynı yorum oranı", lambda v: f"%{v * 100:.0f}"),
    "x_sim": ("Yorumların birbirine benzerliği", lambda v: f"{v:.2f}"),
}

DUSUK, ORTA = 0.35, 0.65  # risk seviyesi eşikleri


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def load_bundle(path):
    return joblib.load(path)


def make_explainer(bundle):
    return shap.TreeExplainer(bundle["model"])


def risk_scores(bundle, F):
    """Kalibre edilmiş risk (0-1) ve veri setine göre yüzdelik sıra (0-100)."""
    Fm = F[FEATURES]
    raw = bundle["model"].predict_proba(Fm)[:, 1]
    risk = bundle["calibrator"].predict_proba(logit(raw).reshape(-1, 1))[:, 1]
    ref = bundle["ref_sorted"]
    pct = np.searchsorted(ref, risk, side="left") / len(ref) * 100
    return pd.DataFrame({"risk": risk, "yuzdelik": pct}, index=F.index)


def seviye(risk):
    if risk < DUSUK:
        return "Düşük"
    if risk < ORTA:
        return "Orta"
    return "Yüksek"


def shap_table(explainer, F):
    """Ürün x özellik SHAP değerleri (pozitif = riski artırır)."""
    sv = explainer.shap_values(F[FEATURES])
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    return pd.DataFrame(sv, index=F.index, columns=FEATURES)


def nedenler(row, shap_row, k=5):
    """En etkili k özellik: [(ad, değer metni, yön, shap), ...]."""
    top = shap_row.abs().sort_values(ascending=False).head(k).index
    out = []
    for f in top:
        ad, fmt = ACIKLAMA[f]
        v = row[f]
        metin = "hesaplanamadı" if pd.isna(v) else fmt(v)
        yon = "riski artırıyor" if shap_row[f] > 0 else "riski azaltıyor"
        out.append((ad, metin, yon, float(shap_row[f])))
    return out
