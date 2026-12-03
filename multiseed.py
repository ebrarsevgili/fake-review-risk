import os, time, warnings
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from tabpfn import TabPFNClassifier

warnings.filterwarnings("ignore")

T = pd.read_csv("results/product_table.csv", index_col=0)
E = pd.read_csv("results/embeddings.csv", index_col=0)
y = T["y"].astype(int)
X = T.drop(columns="y")
ALL = list(X.columns)
EMB = list(E.columns)
XE = X.join(E)

def pca_part():
    return ("pca", make_pipeline(StandardScaler(), PCA(n_components=16, random_state=0)), EMB)

def mk_lr():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000))

def mk_gbm():
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15,
                              colsample_bytree=0.8, random_state=42, verbose=-1)

def mk_lr_emb():
    ct = ColumnTransformer([pca_part(), ("num", "passthrough", ALL)])
    return make_pipeline(ct, SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000))

def mk_pfn():
    return TabPFNClassifier()

def mk_pfn_emb():
    ct = ColumnTransformer([pca_part(), ("num", "passthrough", ALL)])
    return make_pipeline(ct, TabPFNClassifier())

MODELS = [("LogReg", mk_lr, ALL), ("LightGBM", mk_gbm, ALL), ("LogReg+emb", mk_lr_emb, ALL + EMB),
          ("TabPFN", mk_pfn, ALL), ("TabPFN+emb", mk_pfn_emb, ALL + EMB)]
SEEDS = [1, 2, 3]
OUT = "results/multiseed.csv"

done = set()
if os.path.exists(OUT):
    old = pd.read_csv(OUT)
    done = set(zip(old["seed"], old["model"]))

for seed in SEEDS:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for name, make, cols in MODELS:
        if (seed, name) in done:
            continue
        t0 = time.time()
        oof = np.zeros(len(y))
        for tr, te in skf.split(XE, y):
            m = make()
            m.fit(XE.iloc[tr][cols], y.iloc[tr])
            oof[te] = m.predict_proba(XE.iloc[te][cols])[:, 1]
        row = {"seed": seed, "model": name, "auc": roc_auc_score(y, oof),
               "pr_auc": average_precision_score(y, oof), "f1": f1_score(y, oof >= 0.5)}
        pd.DataFrame([row]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
        np.save("results/oof_s%d_%s.npy" % (seed, name.replace("+", "_")), oof)
        print("seed", seed, name, round(row["auc"], 3), "(%.1f dk)" % ((time.time() - t0) / 60), flush=True)

print("BITTI", flush=True)
