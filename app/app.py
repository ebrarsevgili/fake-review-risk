import io
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import scoring as sc
from features import FEATURES, build_features

BASE = Path(__file__).resolve().parent.parent
RES = BASE / "results"
MAX_URUN = 300  # yüklemede en fazla bu kadar ürün hesaplanır

st.set_page_config(page_title="Ürün Risk Skoru", page_icon="🔎", layout="wide")

st.markdown(
    """
    <style>
    .skor { padding: 1.1rem 1.3rem; border-radius: 14px; border: 1px solid rgba(128,128,128,.35); }
    .skor .etiket { font-size: .85rem; opacity: .75; }
    .skor .deger { font-size: 3.1rem; font-weight: 700; line-height: 1.1; }
    .skor .rozet { color: white; padding: 2px 12px; border-radius: 999px; font-size: .85rem; font-weight: 600; }
    </style>
    """,
    unsafe_allow_html=True,
)

def yz(r):
    """Risk metni: %100 yerine %99+ göster (kesin 100 diye bir şey yok)."""
    return "%99+" if r >= 0.995 else f"%{r * 100:.0f}"


RENK = {"Düşük": "#2e7d32", "Orta": "#ef8f00", "Yüksek": "#c62828"}


# ---------- yükleyiciler ----------
@st.cache_resource
def get_bundle():
    return sc.load_bundle(RES / "model_bundle.joblib")


@st.cache_resource
def get_explainer():
    return sc.make_explainer(get_bundle())


@st.cache_data
def get_scores():
    return pd.read_csv(RES / "app_scores.csv", index_col=0)


@st.cache_data
def get_multiseed():
    p = RES / "multiseed.csv"
    return pd.read_csv(p) if p.exists() else None


if not (RES / "model_bundle.joblib").exists() or not (RES / "app_scores.csv").exists():
    st.error("Model dosyaları bulunamadı. Önce proje klasöründe `python train_final.py` komutunu çalıştır.")
    st.stop()


# ---------- ortak görünüm ----------
def show_detail(pid, Fone, risk, pct):
    """Tek ürünün sonuç kartı. Fone: tek satırlık özellik tablosu."""
    frow = Fone.iloc[0]
    sev = sc.seviye(risk)
    renk = RENK[sev]
    a, b, c = st.columns([1.3, 1, 1])
    a.markdown(
        f"<div class='skor'><div class='etiket'>Risk skoru</div>"
        f"<div class='deger' style='color:{renk}'>{yz(risk)}</div>"
        f"<span class='rozet' style='background:{renk}'>{sev} risk</span></div>",
        unsafe_allow_html=True,
    )
    b.metric("Yorum sayısı", f"{int(frow['r_n'])}")
    c.metric("Ortalama puan", f"{frow['r_mean']:.2f}")
    st.progress(float(min(max(risk, 0.0), 1.0)))
    if frow["r_n"] < 10:
        st.warning("Bu üründe 10'dan az yorum var. Az yorumlu ürünlerde skor güvenilir değildir.")
    st.caption(
        f"Bu ürün, referans veri setindeki ürünlerin %{min(pct, 99):.0f}'inden daha yüksek risk puanı aldı. "
        "Skor kesin bir karar değil, inceleme önceliğidir."
    )

    sv = sc.shap_table(get_explainer(), Fone)
    st.subheader("Skoru en çok etkileyen nedenler")
    for ad, metin, yon, val in sc.nedenler(frow, sv.iloc[0], k=5):
        if val > 0:
            st.markdown(f"**{ad}:** {metin} — :red[▲ {yon}]")
        else:
            st.markdown(f"**{ad}:** {metin} — :green[▼ {yon}]")

    s8 = sv.iloc[0].reindex(sv.iloc[0].abs().sort_values(ascending=False).head(8).index)
    chart = pd.DataFrame({"Etken": [sc.ACIKLAMA[i][0] for i in s8.index],
                          "Etki (pozitif = riski artırır)": s8.values})
    try:
        st.bar_chart(chart, x="Etken", y="Etki (pozitif = riski artırır)",
                     horizontal=True, sort="-Etki (pozitif = riski artırır)")
    except TypeError:
        st.bar_chart(chart.set_index("Etken"))


def read_csv_flex(f):
    data = f.getvalue()
    last = None
    for enc in ("utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(io.BytesIO(data), encoding=enc)
            if df.shape[1] < 2:
                df = pd.read_csv(io.BytesIO(data), encoding=enc, sep=";")
            return df
        except Exception as e:  # noqa: BLE001
            last = e
    raise ValueError(f"Dosya okunamadı: {last}")


ADAYLAR = {
    "pid": ["asin", "product_id", "urun", "product", "id"],
    "rat": ["review_rating", "rating", "puan", "stars", "star"],
    "dt": ["review_date", "date", "tarih", "time"],
    "txt": ["review_text", "text", "yorum", "review", "body", "content"],
}


def tahmin(cols, adaylar, varsayilan):
    low = {c.lower(): c for c in cols}
    for n in adaylar:
        if n in low:
            return list(cols).index(low[n])
    for n in adaylar:
        for lc, c in low.items():
            if n in lc:
                return list(cols).index(c)
    return min(varsayilan, len(cols) - 1)


# ---------- sayfa ----------
st.title("Ürün risk skoru")
st.caption(
    "Bir ürünün yorum örüntülerinden, sahte yorum satın alma faaliyetiyle ilişkili olma riskini gösterir. "
    "Kesin karar değil, inceleme önceliğidir."
)

tab1, tab2, tab3 = st.tabs(["Hazır ürünler", "Kendi yorumlarını yükle", "Yöntem ve sonuçlar"])

# ===== Sekme 1: veri setindeki ürünler =====
with tab1:
    S = get_scores()
    order = S.sort_values("risk", ascending=False)
    pid = st.selectbox(
        "Ürün (riske göre sıralı)",
        order.index.tolist(),
        format_func=lambda p: f"{p}  -  {yz(order.loc[p, 'risk'])}",
    )
    risk = float(S.loc[pid, "risk"])
    pct = float((S["risk"] < risk).mean() * 100)
    show_detail(pid, S.loc[[pid], FEATURES], risk, pct)

    with st.expander("Risk sıralaması tablosu"):
        top = st.slider("Kaç ürün gösterilsin?", 10, 200, 50)
        tbl = order.head(top).reset_index()
        tbl = pd.DataFrame({
            "Ürün": tbl["product_id"],
            "Risk": (tbl["risk"] * 100).clip(upper=99),
            "Yorum sayısı": tbl["r_n"].astype(int),
            "Ortalama puan": tbl["r_mean"].round(2),
            "5 yıldız oranı": (tbl["r_share5"] * 100).round(0),
        })
        st.dataframe(
            tbl,
            hide_index=True,
            width="stretch",
            column_config={
                "Risk": st.column_config.ProgressColumn("Risk", format="%.0f%%", min_value=0, max_value=100),
                "5 yıldız oranı": st.column_config.NumberColumn("5 yıldız oranı", format="%.0f%%"),
            },
        )

# ===== Sekme 2: kendi yorumlarını yükle =====
with tab2:
    st.markdown(
        "Bir veya birkaç ürüne ait yorumları CSV olarak yükle. Dosyada her satır bir yorum olmalı ve şu bilgiler "
        "bulunmalı: **ürün kimliği, puan (1-5), tarih ve yorum metni**. Sütun adları farklıysa aşağıdan eşleştirirsin."
    )
    ornek = BASE / "ornek_yukleme.csv"
    if ornek.exists():
        st.download_button("Örnek dosyayı indir (deneme için)", ornek.read_bytes(),
                           file_name="ornek_yukleme.csv", mime="text/csv")
    up = st.file_uploader("CSV dosyası", type=["csv"])

    if up is not None:
        try:
            df = read_csv_flex(up)
        except ValueError as e:
            st.error(str(e))
            st.stop()
        st.write(f"{len(df):,} satır okundu.".replace(",", "."))
        cols = list(df.columns)
        c1, c2, c3, c4 = st.columns(4)
        m_pid = c1.selectbox("Ürün kimliği", cols, index=tahmin(cols, ADAYLAR["pid"], 0))
        m_rat = c2.selectbox("Puan", cols, index=tahmin(cols, ADAYLAR["rat"], 1))
        m_dt = c3.selectbox("Tarih", cols, index=tahmin(cols, ADAYLAR["dt"], 2))
        m_txt = c4.selectbox("Yorum metni", cols, index=tahmin(cols, ADAYLAR["txt"], 3))

        if st.button("Skoru hesapla", type="primary"):
            if len({m_pid, m_rat, m_dt, m_txt}) < 4:
                st.error("Dört alan için dört farklı sütun seçmelisin.")
            else:
                urunler = df[m_pid].dropna().unique()
                if len(urunler) > MAX_URUN:
                    st.warning(f"{len(urunler)} ürün var, ilk {MAX_URUN} tanesi hesaplanıyor.")
                    df = df[df[m_pid].isin(urunler[:MAX_URUN])]
                with st.spinner("Özellikler hesaplanıyor..."):
                    F = build_features(df, pid=m_pid, rat=m_rat, dt=m_dt, txt=m_txt)
                if F.empty:
                    st.error("Kullanılabilir yorum bulunamadı. Puan ve tarih sütunlarını kontrol et.")
                else:
                    R = sc.risk_scores(get_bundle(), F)
                    st.session_state["up_F"] = F
                    st.session_state["up_R"] = R

    if "up_F" in st.session_state:
        F, R = st.session_state["up_F"], st.session_state["up_R"]
        ozet = pd.DataFrame({
            "Ürün": F.index.astype(str),
            "Yorum sayısı": F["r_n"].astype(int).values,
            "Risk": (R["risk"] * 100).clip(upper=99).values,
            "Seviye": [sc.seviye(r) for r in R["risk"]],
        }).sort_values("Risk", ascending=False)
        st.subheader("Sonuçlar")
        st.dataframe(
            ozet, hide_index=True, width="stretch",
            column_config={"Risk": st.column_config.ProgressColumn("Risk", format="%.0f%%", min_value=0, max_value=100)},
        )
        secim = st.selectbox("Ayrıntısını görmek istediğin ürün", ozet["Ürün"].tolist())
        idx = F.index.astype(str).tolist().index(secim)
        pid_real = F.index[idx]
        show_detail(secim, F.loc[[pid_real], FEATURES], float(R.loc[pid_real, "risk"]), float(R.loc[pid_real, "yuzdelik"]))

# ===== Sekme 3: yöntem ve sonuçlar =====
with tab3:
    st.subheader("Bu araç nasıl çalışıyor?")
    st.markdown(
        """
        - **Veri:** Hollenbeck'in Amazon veri seti (381.734 yorum, 3.389 ürün). Hedef, veri sağlayıcının ürün düzeyinde
          verdiği sahte yorum satın alma etiketidir.
        - **Özellikler:** Her ürün için 18 ölçüt: puan dağılımı, yorumların zamana yayılımı ve yorum metni özellikleri.
        - **Model:** Bu arayüz, anında skor ve açıklama (SHAP) üretebilmek için LightGBM kullanır. Skorlar Platt
          kalibrasyonundan geçirilmiştir.
        - **Sızıntı politikası:** Yorumcu etiketleri ve kampanya tarihi, etikete çok yakın bilgi taşıdığı için modelin
          girdisi değildir.
        """
    )
    st.subheader("Model karşılaştırması")
    ms = get_multiseed()
    if ms is not None:
        t = ms.groupby("model")[["auc", "pr_auc", "f1"]].mean().round(3).sort_values("auc")
        t.columns = ["AUC", "PR-AUC", "F1"]
        st.dataframe(t, width="stretch")
        st.caption("Üç farklı rastgele bölmenin ortalaması (5 katlı çapraz doğrulama).")
    st.subheader("Sınırlılıklar")
    st.markdown(
        """
        - Etiket, insanlarca doğrulanmış kesin bir gerçek değil, He vd. (2022) çalışmasındaki bir sınıflandırmanın çıktısıdır.
        - Skor, ürünün veri setindeki etiketli ürünlere benzeme olasılığıdır. Veri setinde etiketli ürün oranı %44'tür;
          gerçek dünyadaki oran farklı olabilir.
        - Az yorumlu ürünlerde skor güvenilir değildir.
        - Ürünün yaşı etiketle ilişkilidir; bu nedenle skor bir kanıt değil, inceleme önceliği olarak okunmalıdır.
        """
    )
