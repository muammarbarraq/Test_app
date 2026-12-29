"""
Aplikasi Web Mobile-First:
Sistem & Aplikasi Pendeteksi serta Prediksi Risiko Kedaluwarsa Produk Pangan
(Expiration Detection & Shelf-Life Risk System)

Terhubung langsung ke database DuckDB hasil olahan 100% dataset Open Food Facts
serta model AI terlatih (LightGBM & PyTorch Tabular MLP).
"""
from __future__ import annotations

import io
import json
import os
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, Optional

# Batasi thread BLAS/OpenMP sebelum NumPy/Torch dimuat agar hemat RAM di Cloud (~1 GB).
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import duckdb
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR / "src"))

from model_inference import IDEAL_TEMP_MAP
from ocr_scanner import scan_packaging_image
from prescriptive import apply_prescriptive_dataframe, recommend_action

APP_DB = BASE_DIR / "data" / "off_expiry_app.duckdb"
FULL_DB = BASE_DIR / "data" / "off_expiry_full.duckdb"
MODELS_DIR = BASE_DIR / "models"
METRICS_JSON = MODELS_DIR / "metrics_and_shap.json"
META_JSON = BASE_DIR / "data" / "stage1_metadata.json"
SAMPLE_LABEL_IMG = BASE_DIR / "assets" / "sample_label_test.png"

st.set_page_config(
    page_title="Expiry Risk AI — Open Food Facts",
    page_icon="🥫",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
    :root {
        --primary: #0F766E;
        --primary-dark: #115E59;
        --accent: #D97706;
        --danger: #DC2626;
        --bg: #F8FAFC;
        --card-bg: #FFFFFF;
        --text: #0F172A;
        --muted: #475569;
    }
    .stApp { background-color: var(--bg); color: var(--text); }
    .block-container { padding-top: 1.1rem; padding-bottom: 2.5rem; max-width: 1280px; }
    .hero-box {
        background: linear-gradient(135deg, #0F766E 0%, #134E4A 100%);
        color: #FFFFFF;
        padding: 1.25rem 1.4rem;
        border-radius: 16px;
        margin-bottom: 1rem;
        box-shadow: 0 6px 20px rgba(15, 118, 110, 0.18);
    }
    .hero-box h1 { margin: 0 0 0.35rem 0; font-size: 1.45rem; font-weight: 700; color: #FFFFFF; }
    .hero-box p { margin: 0; font-size: 0.92rem; opacity: 0.94; line-height: 1.45; }
    .sim-banner {
        background: #FFFBEB;
        border-left: 4px solid #D97706;
        color: #92400E;
        padding: 0.7rem 0.95rem;
        border-radius: 10px;
        font-size: 0.85rem;
        margin-bottom: 1rem;
    }
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 0.85rem;
        margin-bottom: 1.1rem;
    }
    .kpi-card {
        background: var(--card-bg);
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1rem 1.05rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    .kpi-label { font-size: 0.78rem; color: var(--muted); font-weight: 600; text-transform: uppercase; letter-spacing: 0.03em; }
    .kpi-value { font-size: 1.45rem; font-weight: 800; color: var(--text); margin-top: 0.25rem; }
    .kpi-sub { font-size: 0.78rem; color: var(--primary); margin-top: 0.2rem; }
    .kpi-card.danger .kpi-value { color: var(--danger); }
    .result-card {
        background: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-radius: 14px;
        padding: 1rem 1.15rem;
        margin-top: 0.75rem;
        box-shadow: 0 3px 10px rgba(15, 23, 42, 0.05);
    }
    .stButton > button, .stDownloadButton > button {
        min-height: 48px !important;
        border-radius: 12px !important;
        font-weight: 600 !important;
        font-size: 0.95rem !important;
        width: 100%;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        overflow-x: auto;
        flex-wrap: nowrap;
        padding-bottom: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        min-height: 44px;
        padding: 8px 14px;
        border-radius: 10px;
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        font-weight: 600;
        white-space: nowrap;
    }
    .stTabs [aria-selected="true"] {
        background: #0F766E !important;
        color: #FFFFFF !important;
        border-color: #0F766E !important;
    }
    @media (max-width: 768px) {
        .kpi-grid { grid-template-columns: 1fr 1fr; gap: 0.65rem; }
        .kpi-value { font-size: 1.18rem; }
        .hero-box h1 { font-size: 1.18rem; }
        .block-container { padding-left: 0.75rem; padding-right: 0.75rem; }
    }
    @media (max-width: 460px) {
        .kpi-grid { grid-template-columns: 1fr; }
    }
</style>
""", unsafe_allow_html=True)

def connect_readonly(db_path: Path) -> duckdb.DuckDBPyConnection:
    """Buka DuckDB read-only dengan batas memori agar aman di Streamlit Cloud."""
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        con.execute("SET memory_limit='256MB'")
        con.execute("SET threads=2")
    except Exception:
        pass
    return con

@st.cache_resource(show_spinner="Memuat model AI (sekali per sesi server)...")
def get_predictor():
    """Muat LightGBM + PyTorch hanya saat prediksi pertama; hasilnya di-cache."""
    from model_inference import ExpiryRiskPredictor
    return ExpiryRiskPredictor(MODELS_DIR)

@st.cache_data(ttl=3600)
def load_json(path: Path) -> Dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}

@st.cache_data(ttl=3600)
def query_app_db(sql: str) -> pd.DataFrame:
    con = connect_readonly(APP_DB)
    try:
        return con.execute(sql).df()
    finally:
        con.close()

def lookup_barcode(code: str) -> Optional[Dict[str, Any]]:
    clean = str(code).strip()
    if not clean:
        return None
    for db_path, tbl in [(APP_DB, "catalog_products"), (FULL_DB, "products_enriched")]:
        if not db_path.exists():
            continue
        con = connect_readonly(db_path)
        try:
            df = con.execute(
                f"""
                SELECT code, product_name, brands, shelf_life_class, packaging_tier,
                       storage_conditions, nutriscore_grade, ecoscore_grade, additives_n,
                       country_primary, days_to_expire, storage_temp_c, humidity_pct,
                       current_stock, daily_sales_velocity, unit_cost
                FROM {tbl}
                WHERE code = ?
                LIMIT 1
                """,
                [clean],
            ).df()
            if len(df) > 0:
                return df.iloc[0].to_dict()
        except Exception:
            pass
        finally:
            con.close()
    return None

def search_catalog(term: str, limit: int = 20) -> pd.DataFrame:
    clean = term.strip()
    if not clean:
        return query_app_db(
            f"SELECT code, product_name, brands, shelf_life_class, packaging_tier, additives_n, days_to_expire, storage_temp_c, humidity_pct, current_stock, daily_sales_velocity, unit_cost, nutriscore_grade, ecoscore_grade, storage_conditions, country_primary FROM catalog_products LIMIT {limit}"
        )
    con = connect_readonly(APP_DB)
    try:
        like_pat = f"%{clean}%"
        return con.execute(
            """
            SELECT code, product_name, brands, shelf_life_class, packaging_tier,
                   storage_conditions, nutriscore_grade, ecoscore_grade, additives_n,
                   country_primary, days_to_expire, storage_temp_c, humidity_pct,
                   current_stock, daily_sales_velocity, unit_cost
            FROM catalog_products
            WHERE code = ? OR product_name ILIKE ? OR brands ILIKE ?
            LIMIT ?
            """,
            [clean, like_pat, like_pat, limit],
        ).df()
    finally:
        con.close()

meta = load_json(META_JSON)
metrics = load_json(METRICS_JSON)
kpi_df = query_app_db("SELECT * FROM agg_kpi_global")
kpi = kpi_df.iloc[0].to_dict() if len(kpi_df) > 0 else {}
total_skus = int(kpi.get("total_skus", meta.get("enriched_row_count", 0)))

with st.sidebar:
    st.markdown("### ⚙️ Pengaturan Model AI")
    model_engine = st.selectbox(
        "Mesin Prediksi Aktif",
        options=["ensemble", "lightgbm", "pytorch"],
        format_func=lambda x: {
            "ensemble": "Ensemble (60% LightGBM + 40% PyTorch MLP)",
            "lightgbm": "Machine Learning (LightGBM)",
            "pytorch": "Deep Learning (PyTorch Tabular MLP)",
        }[x],
    )
    st.markdown("---")
    st.caption(
        f"**Sumber Data:** Open Food Facts (food.parquet)\n\n"
        f"**Total Baris Diproses:** {total_skus:,} SKU (100% tanpa sampling)\n\n"
        f"**Tanggal Referensi:** {meta.get('reference_date', '2026-12-29')}"
    )

st.markdown(
    f"""
<div class="hero-box">
    <h1>🥫 Sistem Pendeteksi & Prediksi Risiko Kedaluwarsa Pangan</h1>
    <p>Berbasis <b>{total_skus:,}</b> produk nyata Open Food Facts • DuckDB Columnar SQL • LightGBM + PyTorch Tabular MLP • Live Camera OCR & Barcode Scanner</p>
</div>
<div class="sim-banner">
    <b>Catatan Transparansi Data:</b> Katalog produk, merek, kategori, kemasan, Nutri-Score, Eco-Score, dan jumlah aditif berasal dari dataset asli <b>Open Food Facts</b>.
    Variabel operasional ritel/gudang (tanggal produksi/kedaluwarsa, suhu, kelembapan, stok, kecepatan penjualan, harga pokok, dan nilai kerugian) merupakan <b>DATA SIMULASI</b> berbasis aturan domain per kategori pangan.
</div>
""",
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4 = st.tabs([
    "📷 Live Camera Scanner",
    "📊 Dashboard & AI Insights",
    "📝 Input Manual & Batch CSV",
    "🎯 Rekomendasi Aksi (Prescriptive)",
])

with tab1:
    st.subheader("📷 Pemindai Kamera Langsung (OCR Tanggal EXP & Barcode)")
    st.caption("Gunakan kamera belakang smartphone untuk memotret label kedaluwarsa & barcode kemasan, atau unggah foto dari galeri.")
    col_in1, col_in2 = st.columns([1, 1])
    with col_in1:
        cam_photo = st.camera_input("Ambil Foto Kemasan (Kamera Langsung)")
    with col_in2:
        up_photo = st.file_uploader("Atau Unggah Foto dari Galeri (JPG/PNG)", type=["jpg", "jpeg", "png", "webp"])
        use_sample = st.button("🧪 Uji dengan Contoh Label Kemasan (Demo)")

    active_img: Optional[Image.Image] = None
    if cam_photo is not None:
        active_img = Image.open(cam_photo)
    elif up_photo is not None:
        active_img = Image.open(up_photo)
    elif use_sample and SAMPLE_LABEL_IMG.exists():
        active_img = Image.open(SAMPLE_LABEL_IMG)

    if active_img is not None:
        with st.spinner("Menjalankan pra-pemrosesan OpenCV, OCR Tesseract, dan pembacaan barcode..."):
            scan = scan_packaging_image(active_img)
        c_img1, c_img2 = st.columns([1, 1])
        with c_img1:
            st.image(active_img, caption="Foto Kemasan Asli", use_container_width=True)
        with c_img2:
            if scan.preprocessed_preview is not None:
                st.image(scan.preprocessed_preview, caption="Hasil Pra-pemrosesan OpenCV (CLAHE + Deskew + Adaptive Threshold)", use_container_width=True)

        matched_prod: Optional[Dict[str, Any]] = None
        detected_code = scan.barcodes[0]["code"] if scan.barcodes else ""
        if detected_code:
            matched_prod = lookup_barcode(detected_code)

        st.markdown("#### 🔍 Hasil Ekstraksi Otomatis")
        r1, r2, r3 = st.columns(3)
        with r1:
            st.metric("Barcode Terdeteksi", detected_code if detected_code else "Tidak terbaca")
        with r2:
            st.metric("Tanggal EXP (OCR)", scan.expiry_date.isoformat() if scan.expiry_date else "Tidak terdeteksi")
        with r3:
            days_left_ocr = (scan.expiry_date - date.today()).days if scan.expiry_date else None
            st.metric("Sisa Hari ke EXP", f"{days_left_ocr} hari" if days_left_ocr is not None else "-")

        with st.expander("Lihat Teks Mentah OCR & Kandidat Tanggal"):
            st.code(scan.raw_ocr_text or "(Tidak ada teks terbaca)")
            if scan.all_detected_dates:
                st.dataframe(pd.DataFrame(scan.all_detected_dates), use_container_width=True)

        if matched_prod:
            st.success(f"Produk cocok di Open Food Facts: **{matched_prod['product_name']}** ({matched_prod['brands']}) — Kategori: {matched_prod['shelf_life_class']}")
        elif detected_code:
            st.warning(f"Barcode {detected_code} terbaca, namun belum ada di katalog lokal. Anda tetap dapat menjalankan prediksi risiko di bawah.")

        st.markdown("#### ⚡ Prediksi Risiko AI untuk Produk Terpindai")
        with st.form("scan_predict_form"):
            fc1, fc2 = st.columns(2)
            with fc1:
                p_class = st.selectbox(
                    "Kategori Pangan",
                    options=list(IDEAL_TEMP_MAP.keys()),
                    index=list(IDEAL_TEMP_MAP.keys()).index(matched_prod["shelf_life_class"]) if matched_prod and matched_prod["shelf_life_class"] in IDEAL_TEMP_MAP else 0,
                )
                p_pack = st.selectbox(
                    "Jenis Kemasan",
                    options=["can_glass_vacuum", "plastic_sealed", "paper_cardboard", "unknown_packaging"],
                    index=["can_glass_vacuum", "plastic_sealed", "paper_cardboard", "unknown_packaging"].index(matched_prod["packaging_tier"]) if matched_prod else 1,
                )
                p_days = st.number_input(
                    "Sisa Hari Menuju EXP (hari)",
                    min_value=-30,
                    max_value=730,
                    value=int(days_left_ocr) if days_left_ocr is not None else int(matched_prod["days_to_expire"]) if matched_prod else 10,
                )
                p_temp = st.number_input(
                    "Suhu Penyimpanan Aktual (°C)",
                    min_value=-30.0,
                    max_value=50.0,
                    value=float(matched_prod["storage_temp_c"]) if matched_prod else float(IDEAL_TEMP_MAP[p_class]),
                    step=0.5,
                )
            with fc2:
                p_hum = st.number_input("Kelembapan Gudang (%)", 15.0, 100.0, float(matched_prod["humidity_pct"]) if matched_prod else 65.0, step=1.0)
                p_stock = st.number_input("Stok Saat Ini (unit) [Simulasi/Aktual]", 1, 50000, int(matched_prod["current_stock"]) if matched_prod else 80)
                p_vel = st.number_input("Kecepatan Penjualan (unit/hari)", 0.1, 5000.0, float(matched_prod["daily_sales_velocity"]) if matched_prod else 6.0, step=0.5)
                p_cost = st.number_input("Harga Pokok per Unit (USD)", 0.1, 500.0, float(matched_prod["unit_cost"]) if matched_prod else 3.5, step=0.25)
            run_scan_pred = st.form_submit_button("🔮 Prediksi Risiko & Rekomendasi Aksi")

        if run_scan_pred:
            row_df = pd.DataFrame([{
                "shelf_life_class": p_class,
                "packaging_tier": p_pack,
                "storage_conditions": matched_prod["storage_conditions"] if matched_prod else "ambient_cool_dry",
                "nutriscore_grade": matched_prod["nutriscore_grade"] if matched_prod else "unknown",
                "ecoscore_grade": matched_prod["ecoscore_grade"] if matched_prod else "unknown",
                "country_primary": matched_prod["country_primary"] if matched_prod else "en:unknown",
                "additives_n": int(matched_prod["additives_n"]) if matched_prod else 2,
                "days_to_expire": float(p_days),
                "storage_temp_c": float(p_temp),
                "humidity_pct": float(p_hum),
                "current_stock": float(p_stock),
                "daily_sales_velocity": float(p_vel),
                "unit_cost": float(p_cost),
            }])
            pred_df = get_predictor().predict(row_df, engine=model_engine)
            prob = float(pred_df.loc[0, "waste_risk_prob"])
            rem_days = float(pred_df.loc[0, "pred_remaining_days"])
            rec = recommend_action(rem_days, prob, p_stock, p_vel, p_cost, p_class)
            st.markdown(
                f"""
            <div class="result-card">
                <h4>📌 Hasil Prediksi AI ({model_engine.upper()})</h4>
                <p><b>Probabilitas Risiko Waste (Tidak Terjual):</b> {prob*100:.1f}% (LightGBM: {pred_df.loc[0, 'waste_risk_prob_lgb']*100:.1f}% | PyTorch MLP: {pred_df.loc[0, 'waste_risk_prob_dl']*100:.1f}%)</p>
                <p><b>Estimasi Sisa Umur Simpan Aktual (Dinamis):</b> {rem_days:.1f} hari (Nominal label: {p_days} hari)</p>
                <p><b>Status Prioritas FEFO:</b> {rec['priority']} | <b>Rekomendasi Diskon:</b> {rec['markdown_pct']}%</p>
                <p><b>Aksi Preskriptif:</b> {rec['action']}</p>
                <p><b>Potensi Kerugian Berisiko:</b> ${rec['value_at_risk_usd']:,.2f} | <b>Estimasi Nilai Terselamatkan:</b> ${rec['estimated_salvaged_usd']:,.2f}</p>
            </div>
            """,
                unsafe_allow_html=True,
            )

with tab2:
    st.subheader("📊 Dashboard Monitoring Real-Time (Agregat 100% Data Penuh)")
    st.markdown(
        f"""
    <div class="kpi-grid">
        <div class="kpi-card"><div class="kpi-label">Total SKU Open Food Facts</div><div class="kpi-value">{int(kpi.get('total_skus', 0)):,}</div><div class="kpi-sub">100% data penuh tanpa sampling</div></div>
        <div class="kpi-card danger"><div class="kpi-label">Inventory at Risk (Simulasi)</div><div class="kpi-value">${float(kpi.get('total_inventory_at_risk_usd', 0))/1e6:,.2f}M</div><div class="kpi-sub">Potensi kerugian finansial</div></div>
        <div class="kpi-card"><div class="kpi-label">Rasio Risiko Waste</div><div class="kpi-value">{float(kpi.get('overall_waste_risk_pct', 0)):.2f}%</div><div class="kpi-sub">{int(kpi.get('total_at_risk_skus', 0)):,} SKU berisiko</div></div>
        <div class="kpi-card danger"><div class="kpi-label">Batch Kritis (1–7 Hari)</div><div class="kpi-value">{int(kpi.get('critical_7d_skus', 0)):,}</div><div class="kpi-sub">Prioritas tinggi FEFO</div></div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    cat_df = query_app_db("SELECT * FROM agg_category_vulnerability ORDER BY vulnerability_rank")
    risk_bucket_df = query_app_db("SELECT * FROM agg_inventory_at_risk ORDER BY expiry_bucket")
    add_pack_df = query_app_db("SELECT * FROM agg_additives_packaging")
    trend_df = query_app_db("SELECT * FROM agg_expiry_trend")
    temp_df = query_app_db("SELECT * FROM agg_temp_excursion")
    fefo_df = query_app_db("SELECT * FROM fefo_priority_top")

    g1, g2 = st.columns([1.2, 1])
    with g1:
        fig1 = px.bar(cat_df, x="shelf_life_class", y="total_risk_usd", color="waste_risk_pct", color_continuous_scale="YlOrRd", text_auto=".2s",
                      title="1. Nilai Kerugian Berisiko (USD) & Tingkat Kerentanan per Kategori [Simulasi]",
                      labels={"shelf_life_class": "Kategori Pangan", "total_risk_usd": "Inventory at Risk (USD)", "waste_risk_pct": "Risiko Waste (%)"})
        fig1.update_layout(height=400, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig1, use_container_width=True)
    with g2:
        fig2 = px.bar(risk_bucket_df, y="expiry_bucket", x="inventory_at_risk_usd", orientation="h", color="waste_risk_pct", color_continuous_scale="Tealgrn", text="share_of_total_risk_pct",
                      title="2. Segmentasi Risiko berdasarkan Sisa Hari Kedaluwarsa",
                      labels={"expiry_bucket": "Bucket Kedaluwarsa", "inventory_at_risk_usd": "Nilai Berisiko (USD)", "share_of_total_risk_pct": "Porsi (%)"})
        fig2.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig2.update_layout(height=400, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig2, use_container_width=True)

    g3, g4 = st.columns([1.15, 1])
    with g3:
        fig3 = px.area(trend_df, x="expiry_month", y="sku_count", color="shelf_life_class",
                       title="3. Proyeksi Tren Kedaluwarsa Bulanan per Kategori (2027–2028)",
                       labels={"expiry_month": "Bulan Kedaluwarsa", "sku_count": "Jumlah SKU", "shelf_life_class": "Kategori"})
        fig3.update_layout(height=390, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig3, use_container_width=True)
    with g4:
        fig4 = px.bar(temp_df, x="temp_excursion_bucket", y="waste_risk_pct", color="shelf_life_class", barmode="group",
                      title="4. Dampak Penyimpangan Suhu (Cold-Chain Excursion) terhadap Risiko Waste",
                      labels={"temp_excursion_bucket": "Penyimpangan Suhu", "waste_risk_pct": "Risiko Waste (%)", "shelf_life_class": "Kategori"})
        fig4.update_layout(height=390, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig4, use_container_width=True)

    piv = add_pack_df.pivot(index="packaging_tier", columns="additives_bucket", values="avg_actual_remaining_days")
    fig5 = px.imshow(piv, text_auto=".1f", aspect="auto", color_continuous_scale="Viridis",
                     title="5. Interaksi Jenis Kemasan & Jumlah Aditif terhadap Rata-rata Sisa Umur Simpan Aktual (Hari)",
                     labels=dict(x="Bucket Jumlah Aditif (additives_n)", y="Tier Kemasan", color="Rata-rata Hari"))
    fig5.update_layout(height=340, margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(fig5, use_container_width=True)

    if metrics:
        st.markdown("### 🤖 Perbandingan Performa Model ML (LightGBM) vs DL (PyTorch MLP) & Explainable AI (SHAP)")
        m_clf = metrics["classification"]
        m_reg = metrics["regression"]
        mc1, mc2 = st.columns([1, 1])
        with mc1:
            comp_clf = pd.DataFrame([
                {"Metrik": "ROC-AUC", "LightGBM": m_clf["lightgbm"]["roc_auc"], "PyTorch MLP": m_clf["pytorch_mlp"]["roc_auc"]},
                {"Metrik": "PR-AUC", "LightGBM": m_clf["lightgbm"]["pr_auc"], "PyTorch MLP": m_clf["pytorch_mlp"]["pr_auc"]},
                {"Metrik": "F1-Score", "LightGBM": m_clf["lightgbm"]["f1"], "PyTorch MLP": m_clf["pytorch_mlp"]["f1"]},
                {"Metrik": "Accuracy", "LightGBM": m_clf["lightgbm"]["accuracy"], "PyTorch MLP": m_clf["pytorch_mlp"]["accuracy"]},
            ]).melt(id_vars="Metrik", var_name="Model", value_name="Skor")
            fig6 = px.bar(comp_clf, x="Metrik", y="Skor", color="Model", barmode="group", text_auto=".4f",
                          title="6. Klasifikasi Risiko Waste — LightGBM vs PyTorch MLP (Test Set 20%)",
                          color_discrete_map={"LightGBM": "#0F766E", "PyTorch MLP": "#D97706"})
            fig6.update_yaxes(range=[0.5, 1.02])
            fig6.update_layout(height=370, margin=dict(l=10, r=10, t=50, b=10))
            st.plotly_chart(fig6, use_container_width=True)
        with mc2:
            fig_roc = go.Figure()
            fig_roc.add_trace(go.Scatter(x=m_clf["lightgbm"]["roc_curve_sample"]["fpr"], y=m_clf["lightgbm"]["roc_curve_sample"]["tpr"],
                                         name=f"LightGBM (AUC={m_clf['lightgbm']['roc_auc']:.4f})", line=dict(color="#0F766E", width=3)))
            fig_roc.add_trace(go.Scatter(x=m_clf["pytorch_mlp"]["roc_curve_sample"]["fpr"], y=m_clf["pytorch_mlp"]["roc_curve_sample"]["tpr"],
                                         name=f"PyTorch MLP (AUC={m_clf['pytorch_mlp']['roc_auc']:.4f})", line=dict(color="#D97706", width=2.5, dash="dash")))
            fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Random", line=dict(color="#94A3B8", dash="dot")))
            fig_roc.update_layout(title="7. Kurva ROC — Klasifikasi Risiko Kedaluwarsa", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate", height=370, margin=dict(l=10, r=10, t=50, b=10))
            st.plotly_chart(fig_roc, use_container_width=True)

        s1, s2 = st.columns([1, 1])
        with s1:
            shap_c_df = pd.DataFrame(m_clf["shap_importance"]).head(10).iloc[::-1]
            fig_sc = px.bar(shap_c_df, x="mean_abs_shap", y="feature", orientation="h",
                            title="8. Explainable AI (TreeSHAP) — Fitur Utama Klasifikasi Risiko Waste",
                            labels={"mean_abs_shap": "Mean |SHAP Value|", "feature": "Fitur"}, color="mean_abs_shap", color_continuous_scale="Teal")
            fig_sc.update_layout(height=360, showlegend=False, margin=dict(l=10, r=10, t=50, b=10))
            st.plotly_chart(fig_sc, use_container_width=True)
        with s2:
            shap_r_df = pd.DataFrame(m_reg["shap_importance"]).head(10).iloc[::-1]
            fig_sr = px.bar(shap_r_df, x="mean_abs_shap", y="feature", orientation="h",
                            title=f"9. Explainable AI (TreeSHAP) — Regresi Umur Simpan (LGB R²={m_reg['lightgbm']['r2']:.4f}, DL R²={m_reg['pytorch_mlp']['r2']:.4f})",
                            labels={"mean_abs_shap": "Mean |SHAP Value| (Hari)", "feature": "Fitur"}, color="mean_abs_shap", color_continuous_scale="Oranges")
            fig_sr.update_layout(height=360, showlegend=False, margin=dict(l=10, r=10, t=50, b=10))
            st.plotly_chart(fig_sr, use_container_width=True)

    st.markdown("### 🚨 Filter Batch Kritis Berbasis Prioritas FEFO")
    f_col1, f_col2 = st.columns([1, 1])
    with f_col1:
        sel_cats = st.multiselect("Filter Kategori Pangan", options=sorted(fefo_df["shelf_life_class"].unique().tolist()), default=sorted(fefo_df["shelf_life_class"].unique().tolist())[:4])
    with f_col2:
        max_days = st.slider("Maksimum Sisa Hari ke EXP", 1, 14, 7)
    filtered_fefo = fefo_df[(fefo_df["shelf_life_class"].isin(sel_cats)) & (fefo_df["days_to_expire"] <= max_days)].head(100)
    st.dataframe(filtered_fefo[["global_fefo_priority", "code", "product_name", "brands", "shelf_life_class", "expiry_date", "days_to_expire", "storage_temp_c", "current_stock", "inventory_at_risk_usd"]], use_container_width=True, hide_index=True)

with tab3:
    st.subheader("📝 Input Produk Manual (Pencarian Katalog Instan) & Upload Batch CSV")
    search_q = st.text_input("🔎 Cari Produk dari Katalog Open Food Facts (Barcode atau Nama Produk)", placeholder="Contoh: Nutella, Milk, atau barcode EAN-13...")
    matches = search_catalog(search_q, limit=15)
    selected_row: Optional[Dict[str, Any]] = None
    if len(matches) > 0:
        opts = [f"{r['code']} — {r['product_name'][:50]} ({r['brands'][:25]}) [{r['shelf_life_class']}]" for _, r in matches.iterrows()]
        chosen_idx = st.selectbox("Pilih Produk untuk Mengisi Form Otomatis", range(len(opts)), format_func=lambda i: opts[i])
        selected_row = matches.iloc[chosen_idx].to_dict()

    with st.form("manual_form"):
        m1, m2 = st.columns(2)
        with m1:
            m_name = st.text_input("Nama Produk", value=selected_row["product_name"] if selected_row else "Susu Segar UHT 1L")
            m_class = st.selectbox("Kategori Pangan", options=list(IDEAL_TEMP_MAP.keys()), index=list(IDEAL_TEMP_MAP.keys()).index(selected_row["shelf_life_class"]) if selected_row else 2)
            m_pack = st.selectbox("Tier Kemasan", options=["can_glass_vacuum", "plastic_sealed", "paper_cardboard", "unknown_packaging"], index=["can_glass_vacuum", "plastic_sealed", "paper_cardboard", "unknown_packaging"].index(selected_row["packaging_tier"]) if selected_row else 0)
            m_add = st.number_input("Jumlah Aditif (additives_n)", 0, 50, int(selected_row["additives_n"]) if selected_row else 2)
            m_exp = st.date_input("Tanggal Kedaluwarsa", value=date.today() + timedelta(days=max(1, int(selected_row["days_to_expire"]))) if selected_row else date.today() + timedelta(days=8))
        with m2:
            m_temp = st.number_input("Suhu Gudang (°C)", -30.0, 50.0, float(selected_row["storage_temp_c"]) if selected_row else 6.0, step=0.5)
            m_hum = st.number_input("Kelembapan (%)", 15.0, 100.0, float(selected_row["humidity_pct"]) if selected_row else 75.0, step=1.0)
            m_stock = st.number_input("Stok Saat Ini (unit)", 1, 100000, int(selected_row["current_stock"]) if selected_row else 120)
            m_vel = st.number_input("Kecepatan Penjualan (unit/hari)", 0.1, 10000.0, float(selected_row["daily_sales_velocity"]) if selected_row else 8.0, step=0.5)
            m_cost = st.number_input("Harga Pokok per Unit (USD)", 0.1, 500.0, float(selected_row["unit_cost"]) if selected_row else 2.8, step=0.25)
        submit_manual = st.form_submit_button("🚀 Jalankan Prediksi Risiko AI")

    if submit_manual:
        days_left_m = (m_exp - date.today()).days
        in_df = pd.DataFrame([{
            "product_name": m_name,
            "shelf_life_class": m_class,
            "packaging_tier": m_pack,
            "storage_conditions": selected_row["storage_conditions"] if selected_row else "ambient_cool_dry",
            "nutriscore_grade": selected_row["nutriscore_grade"] if selected_row else "unknown",
            "ecoscore_grade": selected_row["ecoscore_grade"] if selected_row else "unknown",
            "country_primary": selected_row["country_primary"] if selected_row else "en:unknown",
            "additives_n": m_add,
            "days_to_expire": days_left_m,
            "storage_temp_c": m_temp,
            "humidity_pct": m_hum,
            "current_stock": m_stock,
            "daily_sales_velocity": m_vel,
            "unit_cost": m_cost,
        }])
        out_df = get_predictor().predict(in_df, engine=model_engine)
        out_df = apply_prescriptive_dataframe(out_df)
        r = out_df.iloc[0]
        st.success(f"**{m_name}** — Probabilitas Risiko Waste: **{r['waste_risk_prob']*100:.1f}%** | Sisa Umur Simpan Aktual: **{r['pred_remaining_days']:.1f} hari** | Diskon Disarankan: **{r['markdown_pct']}%** ({r['priority']})")
        st.info(f"Rekomendasi Aksi: {r['action']} | Estimasi Nilai Terselamatkan: ${r['estimated_salvaged_usd']:,.2f}")

    st.markdown("---")
    st.markdown("#### 📂 Upload Batch CSV untuk Prediksi Massal")
    template_df = matches.head(5)[["code", "product_name", "shelf_life_class", "packaging_tier", "storage_conditions", "nutriscore_grade", "ecoscore_grade", "country_primary", "additives_n", "days_to_expire", "storage_temp_c", "humidity_pct", "current_stock", "daily_sales_velocity", "unit_cost"]]
    st.download_button("⬇️ Unduh Template Batch CSV (5 Contoh Produk Nyata)", data=template_df.to_csv(index=False).encode("utf-8"), file_name="template_batch_expiry.csv", mime="text/csv")

    csv_file = st.file_uploader("Unggah File CSV Batch Produk", type=["csv"])
    if csv_file is not None:
        batch_df = pd.read_csv(csv_file)
        req_cols = {"shelf_life_class", "packaging_tier", "additives_n", "days_to_expire", "storage_temp_c", "humidity_pct", "current_stock", "daily_sales_velocity", "unit_cost"}
        missing = req_cols - set(batch_df.columns)
        if missing:
            st.error(f"Kolom wajib tidak ditemukan pada CSV: {sorted(missing)}")
        else:
            for opt_col, default_val in [("storage_conditions", "ambient_cool_dry"), ("nutriscore_grade", "unknown"), ("ecoscore_grade", "unknown"), ("country_primary", "en:unknown")]:
                if opt_col not in batch_df.columns:
                    batch_df[opt_col] = default_val
            pred_batch = get_predictor().predict(batch_df, engine=model_engine)
            pred_batch = apply_prescriptive_dataframe(pred_batch)
            st.dataframe(pred_batch, use_container_width=True, hide_index=True)
            st.download_button("⬇️ Unduh Hasil Prediksi Batch (CSV)", data=pred_batch.to_csv(index=False).encode("utf-8"), file_name="hasil_prediksi_batch_expiry.csv", mime="text/csv")

with tab4:
    st.subheader("🎯 Prescriptive AI — Dynamic Markdown Pricing & Redistribusi FEFO")
    st.caption("Menghasilkan rekomendasi persentase diskon dinamis dan unit redistribusi antar-gudang secara otomatis untuk batch prioritas FEFO (berbasis data operasional simulasi).")
    p_col1, p_col2 = st.columns([1, 1])
    with p_col1:
        pres_cat = st.selectbox("Pilih Kategori Prioritas", options=["SEMUA"] + sorted(fefo_df["shelf_life_class"].unique().tolist()))
    with p_col2:
        temp_shock = st.slider("Simulasi Kenaikan Suhu Gudang (+°C)", 0.0, 10.0, 0.0, step=0.5)

    work_fefo = fefo_df.copy()
    if pres_cat != "SEMUA":
        work_fefo = work_fefo[work_fefo["shelf_life_class"] == pres_cat]
    work_fefo = work_fefo.head(150).copy()
    work_fefo["storage_temp_c"] = work_fefo["storage_temp_c"] + temp_shock
    for opt_col, default_val in [("nutriscore_grade", "unknown"), ("ecoscore_grade", "unknown"), ("country_primary", "en:unknown"), ("additives_n", 2)]:
        if opt_col not in work_fefo.columns:
            work_fefo[opt_col] = default_val

    pres_df = get_predictor().predict(work_fefo, engine=model_engine)
    pres_df = apply_prescriptive_dataframe(pres_df)

    tot_risk = float(pres_df["value_at_risk_usd"].sum())
    tot_salvaged = float(pres_df["estimated_salvaged_usd"].sum())
    tot_redist = int(pres_df["redistribute_units"].sum())
    avg_disc = float(pres_df["markdown_pct"].mean())

    st.markdown(
        f"""
    <div class="kpi-grid">
        <div class="kpi-card danger"><div class="kpi-label">Nilai Berisiko (Batch Terseleksi)</div><div class="kpi-value">${tot_risk:,.2f}</div><div class="kpi-sub">{len(pres_df)} batch kritis FEFO</div></div>
        <div class="kpi-card"><div class="kpi-label">Estimasi Nilai Terselamatkan</div><div class="kpi-value">${tot_salvaged:,.2f}</div><div class="kpi-sub">{(tot_salvaged / max(tot_risk, 1.0))*100:.1f}% recovery</div></div>
        <div class="kpi-card"><div class="kpi-label">Rata-rata Diskon Dinamis</div><div class="kpi-value">{avg_disc:.1f}%</div><div class="kpi-sub">Optimasi markdown harga</div></div>
        <div class="kpi-card"><div class="kpi-label">Total Unit Redistribusi</div><div class="kpi-value">{tot_redist:,}</div><div class="kpi-sub">Transfer ke gerai high-traffic</div></div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    disp_cols = ["code", "product_name", "shelf_life_class", "days_to_expire", "pred_remaining_days", "waste_risk_prob", "priority", "markdown_pct", "redistribute_units", "value_at_risk_usd", "estimated_salvaged_usd", "action"]
    st.dataframe(pres_df[disp_cols], use_container_width=True, hide_index=True)

    e1, e2 = st.columns(2)
    with e1:
        st.download_button("⬇️ Ekspor Rekomendasi Aksi ke CSV", data=pres_df[disp_cols].to_csv(index=False).encode("utf-8"), file_name="rekomendasi_prescriptive_fefo.csv", mime="text/csv")
    with e2:
        xlsx_buf = io.BytesIO()
        with pd.ExcelWriter(xlsx_buf, engine="openpyxl") as writer:
            pres_df[disp_cols].to_excel(writer, index=False, sheet_name="Prescriptive_FEFO")
        st.download_button("⬇️ Ekspor Rekomendasi Aksi ke Excel (.xlsx)", data=xlsx_buf.getvalue(), file_name="rekomendasi_prescriptive_fefo.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")