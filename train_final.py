"""Arayüz için son modeli eğitir ve kaydeder.

Çalıştırma (proje klasöründe, venv aktifken):  python train_final.py

Üretilen dosyalar:
  results/model_bundle.joblib  -> LightGBM + Platt kalibrasyonu + referans skorlar
  results/app_scores.csv       -> veri setindeki her ürün için özellikler ve risk skoru
  ornek_yukleme.csv            -> arayüze yüklenebilecek örnek yorum dosyası (demo için)
"""
import glob
import os
import sys

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, "app")
from features import FEATURES, build_features  # noqa: E402

COL = dict(pid="asin", rat="review_rating", dt="review_date", txt="review_text")
LABEL = "fake_review_product"
os.makedirs("results", exist_ok=True)


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def mk_gbm():
    # Notebook'taki ayarların aynısı
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15,
                              colsample_bytree=0.8, random_state=42, verbose=-1)


path = glob.glob("data/*.csv")[0]
print("Veri:", path)
raw = pd.read_csv(path, usecols=list(COL.values()) + [LABEL], low_memory=False)
print("Yorum sayısı:", len(raw))

print("Özellikler hesaplanıyor (birkaç dakika sürebilir)...")
F = build_features(raw, **COL)
y = raw.groupby(COL["pid"])[LABEL].first().astype(int).reindex(F.index)
print("Ürün sayısı:", len(F), "| sahte etiketli:", int(y.sum()))

# ---- Kontrol 1: notebook'taki tabloyla aynı mı? ----
if os.path.exists("results/product_table.csv"):
    T = pd.read_csv("results/product_table.csv", index_col=0)
    common = F.index.intersection(T.index)
    diff = (F.loc[common, FEATURES] - T.loc[common, FEATURES]).abs().max().max()
    print(f"KONTROL 1 - notebook tablosuyla en büyük fark: {diff:.2e}  (çok küçük olmalı)")
    if not (diff < 1e-6):
        print("UYARI: özellikler notebook'takinden farklı çıktı. Bana yapıştır.")

# ---- Kontrol 2: 5 katlı sonuç 0,941 civarı mı? ----
oof = np.zeros(len(y))
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for tr, te in skf.split(F, y):
    m = mk_gbm()
    m.fit(F.iloc[tr][FEATURES], y.iloc[tr])
    oof[te] = m.predict_proba(F.iloc[te][FEATURES])[:, 1]
print(f"KONTROL 2 - LightGBM AUC (5 kat): {roc_auc_score(y, oof):.3f}  (yaklaşık 0,941 olmalı)")

# ---- Platt kalibrasyonu (OOF tahminler üzerinde) ----
calibrator = LogisticRegression().fit(logit(oof).reshape(-1, 1), y)
risk_oof = calibrator.predict_proba(logit(oof).reshape(-1, 1))[:, 1]

# ---- Son model: tüm veriyle ----
model = mk_gbm().fit(F[FEATURES], y)

bundle = {"model": model, "calibrator": calibrator, "features": FEATURES,
          "ref_sorted": np.sort(risk_oof)}
joblib.dump(bundle, "results/model_bundle.joblib")

scores = F.copy()
scores.insert(0, "risk", risk_oof)
scores.index.name = "product_id"
scores.to_csv("results/app_scores.csv")
print("Kaydedildi: results/model_bundle.joblib, results/app_scores.csv")

# ---- Demo için örnek yükleme dosyası ----
s = pd.DataFrame({"risk": risk_oof, "n": F["r_n"].values}, index=F.index)
s = s[(s["n"] >= 30) & (s["n"] <= 120)].sort_values("risk")
if len(s) >= 6:
    mid = (s["risk"] - 0.5).abs().sort_values().index[:2]
    pick = list(s.index[:2]) + list(mid) + list(s.index[-2:])
    ornek = raw[raw[COL["pid"]].isin(pick)][list(COL.values())]
    ornek.to_csv("ornek_yukleme.csv", index=False)
    print("Örnek dosya:", "ornek_yukleme.csv", "(", len(ornek), "yorum,", len(pick), "ürün )")
print("BITTI")
