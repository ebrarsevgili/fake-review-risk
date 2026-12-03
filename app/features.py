"""Yorum tablosundan ürün düzeyinde 18 özellik üretir.

Bu dosya, notebook'taki özellik kodunun (01_kesif.ipynb) aynısıdır. Eğitimde de,
arayüze yüklenen yorumlarda da aynı fonksiyon kullanılır; böylece iki tarafın
hesabı birbirinden sapmaz.
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Model bu sırayla eğitilir (notebook'taki X.columns sırası)
FEATURES = [
    "r_n", "r_mean", "r_std", "r_share5", "r_share12", "r_entropy",
    "t_max_week", "t_mean_week", "t_burst", "t_span_days", "t_early_share", "t_early5", "t_drift",
    "x_len_mean", "x_len_std", "x_excl", "x_dup", "x_sim",
]


def _mean_sim(s):
    """Bir ürünün yorumlarının birbirine ortalama TF-IDF benzerliği."""
    s = s[s.str.len() > 0]
    if len(s) < 3:
        return np.nan
    s = s.sample(min(len(s), 40), random_state=0)
    try:
        M = TfidfVectorizer().fit_transform(s)
    except ValueError:
        return np.nan
    S = cosine_similarity(M)
    n = S.shape[0]
    return (S.sum() - n) / (n * (n - 1))


def clean_reviews(df, pid, rat, dt, txt):
    """Gerekli sütunları alır, tipleri düzeltir, kullanılamayan satırları atar."""
    d = df[[pid, rat, dt, txt]].copy()
    d.columns = ["pid", "rat", "dt", "txt"]
    d["rat"] = pd.to_numeric(d["rat"], errors="coerce")
    d["dt"] = pd.to_datetime(d["dt"], errors="coerce")
    d = d.dropna(subset=["pid", "rat", "dt"]).copy()
    d["txt"] = d["txt"].fillna("").astype(str)
    return d


def build_features(df, pid="asin", rat="review_rating", dt="review_date", txt="review_text"):
    """Her ürün için 18 özellik döndürür (index = ürün kimliği)."""
    d = clean_reviews(df, pid, rat, dt, txt)
    if d.empty:
        return pd.DataFrame(columns=FEATURES)
    P, R_, D, TX = "pid", "rat", "dt", "txt"

    # ---- PUAN özellikleri ----
    g = d.groupby(P)[R_]
    R = pd.DataFrame({"r_n": g.size(), "r_mean": g.mean(), "r_std": g.std(ddof=0)})
    R["r_share5"] = (d[R_] == 5).groupby(d[P]).mean()
    R["r_share12"] = (d[R_] <= 2).groupby(d[P]).mean()
    ct = pd.crosstab(d[P], d[R_], normalize="index")
    R["r_entropy"] = -(ct * np.log2(ct.where(ct > 0, 1))).sum(axis=1)

    # ---- ZAMAN özellikleri ----
    d["week"] = d[D].dt.to_period("W").dt.start_time
    wk = d.groupby([P, "week"]).size()
    T = pd.DataFrame({"t_max_week": wk.groupby(level=0).max(), "t_mean_week": wk.groupby(level=0).mean()})
    T["t_burst"] = T["t_max_week"] / T["t_mean_week"]
    d["age"] = (d[D] - d.groupby(P)[D].transform("min")).dt.days
    T["t_span_days"] = d.groupby(P)["age"].max()
    early = d[d["age"] <= 30]
    T["t_early_share"] = (early.groupby(P).size() / R["r_n"]).reindex(T.index).fillna(0)
    T["t_early5"] = (early[R_] == 5).groupby(early[P]).mean().reindex(T.index)
    d["rank_pct"] = d.groupby(P)[D].rank(pct=True, method="first")
    late_mean = d[d["rank_pct"] > 0.5].groupby(P)[R_].mean()
    early_mean = d[d["rank_pct"] <= 0.5].groupby(P)[R_].mean()
    T["t_drift"] = (late_mean - early_mean).reindex(T.index)

    # ---- METİN özellikleri ----
    d["len"] = d[TX].str.split().str.len()
    d["excl"] = d[TX].str.count("!")
    X_text = d.groupby(P).agg(x_len_mean=("len", "mean"), x_len_std=("len", "std"), x_excl=("excl", "mean"))
    norm = d[TX].str.lower().str.strip()
    X_text["x_dup"] = norm.groupby(d[P]).apply(lambda s: s.duplicated(keep=False).mean())
    X_text["x_sim"] = d.groupby(P)[TX].agg(_mean_sim)

    X = R.join(T).join(X_text)
    X.index.name = pid
    return X[FEATURES]
