"""
Tahap 4: Pembuatan Grafik Publikasi & Buku Panduan Penggunaan Aplikasi (guide_book_aplikasi.pdf)
Menggunakan ReportLab + font DejaVu UTF-8 agar rapi, profesional, dan bebas error karakter.
"""
from __future__ import annotations
import json
from pathlib import Path
import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image as RLImage, PageBreak, Paragraph, Preformatted, SimpleDocTemplate, Spacer, Table, TableStyle

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"
APP_DB = DATA_DIR / "off_expiry_app.duckdb"
PDF_PATH = BASE_DIR / "guide_book_aplikasi.pdf"

pdfmetrics.registerFont(TTFont("DejaVu", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont("DejaVu-Bold", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"))
pdfmetrics.registerFont(TTFont("DejaVu-Mono", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"))

TEAL = colors.HexColor("#0F766E")
TEAL_DARK = colors.HexColor("#134E4A")
SLATE = colors.HexColor("#0F172A")
MUTED = colors.HexColor("#475569")
AMBER_BG = colors.HexColor("#FFFBEB")
AMBER_BORDER = colors.HexColor("#D97706")
LIGHT_BG = colors.HexColor("#F1F5F9")
BORDER = colors.HexColor("#CBD5E1")

def generate_figures(meta: dict, metrics: dict) -> dict[str, Path]:
    con = duckdb.connect(str(APP_DB), read_only=True)
    cat_df = con.execute("SELECT * FROM agg_category_vulnerability ORDER BY total_risk_usd DESC").df()
    con.close()
    plt.rcParams["font.family"] = "DejaVu Sans"
    figs: dict[str, Path] = {}

    # 1. Architecture diagram
    fig, ax = plt.subplots(figsize=(10, 3.2), dpi=180)
    ax.set_xlim(0, 10); ax.set_ylim(0, 3.2); ax.axis("off")
    boxes = [
        (0.2, 1.0, 1.75, 1.35, "#0F766E", "1. Akuisisi Data\nOpen Food Facts\n4,88 Juta SKU\n(food.parquet 7,9GB)"),
        (2.25, 1.0, 1.75, 1.35, "#115E59", "2. DuckDB ETL\nColumn Pruning\n& Domain Shelf-Life\nEnrichment (SQL)"),
        (4.3, 1.0, 1.8, 1.35, "#0369A1", "3. Full-Scale AI\nLightGBM + PyTorch\nTabular MLP\n(Train 3,91M rows)"),
        (6.4, 1.0, 1.65, 1.35, "#B45309", "4. Live Vision\nOpenCV CLAHE +\nTesseract OCR +\npyzbar Barcode"),
        (8.3, 1.0, 1.55, 1.35, "#1E293B", "5. Mobile App\nStreamlit UI\nDashboard FEFO\n& Prescriptive AI"),
    ]
    for x, y, w, h, col, txt in boxes:
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.14", facecolor=col, edgecolor="none")
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, txt, color="white", ha="center", va="center", fontsize=7.8, fontweight="bold")
    for x_start in [2.02, 4.07, 6.17, 8.12]:
        ax.annotate("", xy=(x_start + 0.18, 1.68), xytext=(x_start - 0.02, 1.68), arrowprops=dict(arrowstyle="->", color="#334155", lw=2.0))
    ax.text(5.0, 2.8, "Arsitektur End-to-End: Sistem Pendeteksi & Prediksi Risiko Kedaluwarsa Pangan", ha="center", va="center", fontsize=11, fontweight="bold", color="#0F172A")
    ax.text(5.0, 0.38, "Output Portabel: off_expiry_app.duckdb (13,4 MB) + Model Terlatih (LightGBM & PyTorch) + Aplikasi Mobile Streamlit", ha="center", va="center", fontsize=8.5, color="#475569", style="italic")
    p_arch = ASSETS_DIR / "fig1_architecture.png"
    plt.tight_layout(); plt.savefig(p_arch, dpi=180, bbox_inches="tight"); plt.close(fig)
    figs["arch"] = p_arch

    # 2. Category Vulnerability & Inventory at Risk
    fig, ax1 = plt.subplots(figsize=(9.5, 4.2), dpi=180)
    x = np.arange(len(cat_df))
    ax1.bar(x, cat_df["total_risk_usd"] / 1e6, color="#0F766E", alpha=0.88)
    ax1.set_ylabel("Inventory at Risk (Juta USD) [Simulasi]", color="#0F766E", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cat_df["shelf_life_class"], rotation=28, ha="right", fontsize=8.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax2 = ax1.twinx()
    ax2.plot(x, cat_df["waste_risk_pct"], color="#DC2626", marker="o", linewidth=2.2)
    ax2.set_ylabel("Rasio Risiko Waste (%)", color="#DC2626", fontweight="bold")
    ax2.set_ylim(0, 105)
    for i, pct in enumerate(cat_df["waste_risk_pct"]):
        ax2.annotate(f"{pct:.1f}%", (i, pct + 3.2), ha="center", fontsize=7.5, color="#B91C1C", fontweight="bold")
    ax1.set_title("Potensi Kerugian Finansial & Kerentanan Risiko Waste per Kategori (4,88 Juta SKU, Data Operasional Simulasi)", fontsize=10, fontweight="bold", pad=12)
    p_cat = ASSETS_DIR / "fig2_category_risk.png"
    plt.tight_layout(); plt.savefig(p_cat, dpi=180, bbox_inches="tight"); plt.close(fig)
    figs["cat"] = p_cat

    # 3. ML vs DL Metrics + ROC Curve
    m_c = metrics["classification"]
    fig, (ax_bar, ax_roc) = plt.subplots(1, 2, figsize=(10.0, 4.0), dpi=180)
    labels = ["ROC-AUC", "PR-AUC", "F1-Score", "Accuracy"]
    lgb_v = [m_c["lightgbm"]["roc_auc"], m_c["lightgbm"]["pr_auc"], m_c["lightgbm"]["f1"], m_c["lightgbm"]["accuracy"]]
    dl_v = [m_c["pytorch_mlp"]["roc_auc"], m_c["pytorch_mlp"]["pr_auc"], m_c["pytorch_mlp"]["f1"], m_c["pytorch_mlp"]["accuracy"]]
    xi = np.arange(len(labels)); w = 0.35
    ax_bar.bar(xi - w / 2, lgb_v, w, label="LightGBM", color="#0F766E")
    ax_bar.bar(xi + w / 2, dl_v, w, label="PyTorch MLP", color="#D97706")
    ax_bar.set_ylim(0.90, 1.015)
    ax_bar.set_xticks(xi); ax_bar.set_xticklabels(labels, fontsize=8.5)
    ax_bar.set_title("Perbandingan Klasifikasi (Test 977.913 Baris)", fontsize=9.5, fontweight="bold")
    ax_bar.legend(fontsize=8); ax_bar.grid(axis="y", linestyle="--", alpha=0.35)
    for i, (v1, v2) in enumerate(zip(lgb_v, dl_v)):
        ax_bar.text(i - w / 2, v1 + 0.002, f"{v1:.4f}", ha="center", fontsize=6.8)
        ax_bar.text(i + w / 2, v2 + 0.002, f"{v2:.4f}", ha="center", fontsize=6.8)
    ax_roc.plot(m_c["lightgbm"]["roc_curve_sample"]["fpr"], m_c["lightgbm"]["roc_curve_sample"]["tpr"], color="#0F766E", lw=2.4, label=f"LightGBM (AUC={m_c['lightgbm']['roc_auc']:.4f})")
    ax_roc.plot(m_c["pytorch_mlp"]["roc_curve_sample"]["fpr"], m_c["pytorch_mlp"]["roc_curve_sample"]["tpr"], color="#D97706", lw=2.0, linestyle="--", label=f"PyTorch MLP (AUC={m_c['pytorch_mlp']['roc_auc']:.4f})")
    ax_roc.plot([0, 1], [0, 1], color="#94A3B8", linestyle=":", lw=1.2)
    ax_roc.set_xlabel("False Positive Rate", fontsize=8.5); ax_roc.set_ylabel("True Positive Rate", fontsize=8.5)
    ax_roc.set_title("Kurva ROC — Prediksi Risiko Waste", fontsize=9.5, fontweight="bold")
    ax_roc.legend(loc="lower right", fontsize=8); ax_roc.grid(alpha=0.3)
    p_mldl = ASSETS_DIR / "fig3_ml_vs_dl.png"
    plt.tight_layout(); plt.savefig(p_mldl, dpi=180, bbox_inches="tight"); plt.close(fig)
    figs["mldl"] = p_mldl

    # 4. SHAP Feature Importance
    fig, (ax_s1, ax_s2) = plt.subplots(1, 2, figsize=(10.0, 4.0), dpi=180)
    sc = pd.DataFrame(metrics["classification"]["shap_importance"]).head(8).iloc[::-1]
    sr = pd.DataFrame(metrics["regression"]["shap_importance"]).head(8).iloc[::-1]
    ax_s1.barh(sc["feature"], sc["mean_abs_shap"], color="#0F766E")
    ax_s1.set_title("TreeSHAP — Klasifikasi Risiko Waste", fontsize=9.5, fontweight="bold")
    ax_s1.set_xlabel("Mean |SHAP Value|", fontsize=8.5); ax_s1.tick_params(axis="y", labelsize=8); ax_s1.grid(axis="x", linestyle="--", alpha=0.35)
    ax_s2.barh(sr["feature"], sr["mean_abs_shap"], color="#D97706")
    ax_s2.set_title("TreeSHAP — Regresi Sisa Umur Simpan (Hari)", fontsize=9.5, fontweight="bold")
    ax_s2.set_xlabel("Mean |SHAP Value| (Hari)", fontsize=8.5); ax_s2.tick_params(axis="y", labelsize=8); ax_s2.grid(axis="x", linestyle="--", alpha=0.35)
    p_shap = ASSETS_DIR / "fig4_shap.png"
    plt.tight_layout(); plt.savefig(p_shap, dpi=180, bbox_inches="tight"); plt.close(fig)
    figs["shap"] = p_shap
    return figs

def header_footer(canvas, doc):
    canvas.saveState()
    if doc.page > 1:
        canvas.setStrokeColor(BORDER); canvas.setLineWidth(0.6)
        canvas.line(2.0 * cm, A4[1] - 1.7 * cm, A4[0] - 2.0 * cm, A4[1] - 1.7 * cm)
        canvas.setFont("DejaVu", 8); canvas.setFillColor(MUTED)
        canvas.drawString(2.0 * cm, A4[1] - 1.45 * cm, "Buku Panduan Aplikasi — Expiration Detection & Shelf-Life Risk System")
        canvas.drawRightString(A4[0] - 2.0 * cm, 1.3 * cm, f"Halaman {doc.page}")
        canvas.drawString(2.0 * cm, 1.3 * cm, "Open Food Facts (4,88 Juta SKU) • DuckDB • LightGBM & PyTorch • Streamlit Mobile-First")
    canvas.restoreState()

def build_pdf() -> None:
    meta = json.loads((DATA_DIR / "stage1_metadata.json").read_text(encoding="utf-8"))
    metrics = json.loads((MODELS_DIR / "metrics_and_shap.json").read_text(encoding="utf-8"))
    sql_sum = json.loads((DATA_DIR / "sql_analytics_summary.json").read_text(encoding="utf-8").replace("NaN", "null"))
    figs = generate_figures(meta, metrics)

    doc = SimpleDocTemplate(str(PDF_PATH), pagesize=A4, leftMargin=2.0*cm, rightMargin=2.0*cm, topMargin=2.1*cm, bottomMargin=2.0*cm,
                            title="Buku Panduan Penggunaan — Sistem Pendeteksi & Prediksi Risiko Kedaluwarsa Produk Pangan",
                            author="Muammar Barraq Alghozi — Data Science & AI Portfolio")
    styles = getSampleStyleSheet()
    s_title = ParagraphStyle("TitleID", parent=styles["Title"], fontName="DejaVu-Bold", fontSize=22, leading=28, textColor=TEAL_DARK, alignment=TA_LEFT, spaceAfter=10)
    s_sub = ParagraphStyle("SubID", parent=styles["Normal"], fontName="DejaVu", fontSize=11.5, leading=16, textColor=MUTED, spaceAfter=18)
    s_h1 = ParagraphStyle("H1ID", parent=styles["Heading1"], fontName="DejaVu-Bold", fontSize=15, leading=20, textColor=TEAL_DARK, spaceBefore=14, spaceAfter=8)
    s_h2 = ParagraphStyle("H2ID", parent=styles["Heading2"], fontName="DejaVu-Bold", fontSize=11.5, leading=15, textColor=SLATE, spaceBefore=10, spaceAfter=5)
    s_body = ParagraphStyle("BodyID", parent=styles["Normal"], fontName="DejaVu", fontSize=9.5, leading=14.2, textColor=SLATE, alignment=TA_JUSTIFY, spaceAfter=6)
    s_bullet = ParagraphStyle("BulletID", parent=s_body, leftIndent=14, bulletIndent=4, spaceAfter=4)
    s_note = ParagraphStyle("NoteID", parent=s_body, fontName="DejaVu", fontSize=8.8, leading=13, backColor=AMBER_BG, borderColor=AMBER_BORDER, borderWidth=0.8, borderPadding=8, textColor=colors.HexColor("#92400E"))
    s_code = ParagraphStyle("CodeID", parent=styles["Code"], fontName="DejaVu-Mono", fontSize=7.6, leading=10.5, backColor=LIGHT_BG, borderColor=BORDER, borderWidth=0.5, borderPadding=6, textColor=SLATE)
    s_cap = ParagraphStyle("CapID", parent=styles["Normal"], fontName="DejaVu", fontSize=8.2, leading=11, textColor=MUTED, alignment=TA_CENTER, spaceAfter=10)

    s_th = ParagraphStyle("TH", fontName="DejaVu-Bold", fontSize=7.8, leading=10.5, textColor=colors.white)
    s_td = ParagraphStyle("TD", fontName="DejaVu", fontSize=7.8, leading=10.5, textColor=SLATE)
    def make_table(data, col_widths):
        wrapped = [[Paragraph(str(c), s_th if r_i == 0 else s_td) for c in row] for r_i, row in enumerate(data)]
        t = Table(wrapped, colWidths=col_widths, repeatRows=1)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), TEAL), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "DejaVu-Bold"), ("FONTSIZE", (0, 0), (-1, 0), 8.2),
            ("FONTNAME", (0, 1), (-1, -1), "DejaVu"), ("FONTSIZE", (0, 1), (-1, -1), 8.0),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
            ("GRID", (0, 0), (-1, -1), 0.4, BORDER), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ]))
        return t

    story = []
    # COVER
    story.append(Spacer(1, 1.4 * cm))
    story.append(Paragraph("BUKU PANDUAN PENGGUNAAN & DOKUMENTASI TEKNIS", ParagraphStyle("Kicker", fontName="DejaVu-Bold", fontSize=10, textColor=TEAL, spaceAfter=8)))
    story.append(Paragraph("Sistem & Aplikasi Pendeteksi serta Prediksi Risiko Kedaluwarsa Produk Pangan", s_title))
    story.append(Paragraph("Expiration Detection & Shelf-Life Risk System — End-to-End Big Data, SQL DuckDB, Machine Learning, Deep Learning & Live Camera OCR", s_sub))
    story.append(Spacer(1, 0.5 * cm))
    cover_meta = [
        ["Parameter Proyek", "Spesifikasi Aktual"],
        ["Sumber Dataset Publik", "Open Food Facts (Hugging Face: openfoodfacts/product-database/food.parquet)"],
        ["Skala Data Diproses", f"{meta['enriched_row_count']:,} baris produk penuh (100% tanpa sampling; 7,90 GB mentah)"],
        ["Mesin Analitik & Penyimpanan", "DuckDB Disk-Backed (.duckdb + ZSTD Parquet) — ETL selesai dalam 12,0 detik"],
        ["Model Prediktif (ML & DL)", "LightGBM + PyTorch Tabular MLP (Train 3.906.683 baris | Test 977.913 baris)"],
        ["Computer Vision & Scanner", "OpenCV (CLAHE, Deskew, Adaptive Threshold) + Tesseract OCR + pyzbar EAN-13"],
        ["Antarmuka Aplikasi", "Streamlit Mobile-First UI (4 Tab Interaktif + Ekspor CSV/Excel)"],
        ["Tanggal Referensi & Versi", f"{meta['reference_date']} — Edisi Portofolio Data Science & AI"],
    ]
    story.append(make_table(cover_meta, [5.5 * cm, 11.5 * cm]))
    story.append(Spacer(1, 0.8 * cm))
    story.append(Paragraph("<b>PERNYATAAN TRANSPARANSI DATA:</b> Identitas produk (barcode, nama, merek, kategori, kemasan, Nutri-Score, Eco-Score, jumlah aditif, dan negara) berasal 100% dari dataset asli Open Food Facts. Variabel operasional ritel/gudang (tanggal produksi, tanggal kedaluwarsa, suhu, kelembapan, stok, kecepatan penjualan, harga pokok, serta nilai kerugian finansial) tidak tersedia di Open Food Facts sehingga <b>disimulasikan secara deterministik</b> berdasarkan aturan domain per kategori pangan.", s_note))
    story.append(PageBreak())

    # TOC
    story.append(Paragraph("Daftar Isi", s_h1))
    toc_rows = [
        ["Bab", "Judul Bagian", "Cakupan Utama"],
        ["Bab 1", "Pengenalan Aplikasi & Arsitektur Sistem", "Alur kerja 4,88 juta data OFF, DuckDB, ML/DL, Live OCR & temuan SQL"],
        ["Bab 2", "Panduan Instalasi, Deployment & Akses Mobile", "Dependensi sistem, pip install, streamlit run, izin kamera HTTPS di HP"],
        ["Bab 3", "Panduan Penggunaan Setiap Fitur Aplikasi", "Live Camera Scanner, Dashboard FEFO, Input Manual/CSV, Prescriptive AI"],
        ["Bab 4", "Dokumentasi Teknis & Bedah Kode", "Query SQL, arsitektur ML/DL, anti-leakage, OpenCV+OCR, struktur app.py"],
    ]
    story.append(make_table(toc_rows, [2.0 * cm, 6.8 * cm, 8.2 * cm]))
    story.append(Spacer(1, 0.6 * cm))

    # BAB 1
    story.append(Paragraph("Bab 1: Pengenalan Aplikasi & Arsitektur Sistem", s_h1))
    story.append(Paragraph("Pemborosan pangan (<i>food waste</i>) akibat produk kedaluwarsa di gudang dan rak ritel merupakan salah satu penyebab utama kerugian finansial di industri FMCG. Sistem ini dibangun secara <i>end-to-end</i> untuk menggabungkan katalog produk pangan terbesar di dunia (<b>Open Food Facts</b>, 4.884.596 produk penuh) dengan pemrosesan kolumnar <b>DuckDB</b>, model prediktif <b>Machine Learning (LightGBM)</b> serta <b>Deep Learning (PyTorch Tabular MLP)</b>, dan pemindai kemasan berbasis kamera smartphone (<b>OpenCV + Tesseract OCR + pyzbar</b>).", s_body))
    story.append(RLImage(str(figs["arch"]), width=16.8 * cm, height=5.4 * cm))
    story.append(Paragraph("Gambar 1.1 — Arsitektur End-to-End dari 4,88 Juta Baris Open Food Facts hingga Aplikasi Mobile Streamlit.", s_cap))
    story.append(Paragraph("1.1 Penyesuaian Skema Data Asli Open Food Facts", s_h2))
    story.append(Paragraph("• <b>product_name:</b> Pada file Parquet Hugging Face, kolom ini bertipe bersarang <code>LIST&lt;STRUCT(lang, text)&gt;</code>. Pipeline SQL mengekstrak nama produk dengan prioritas <code>lang='main'</code>, lalu <code>'en'</code>, lalu elemen pertama.", s_bullet))
    story.append(Paragraph("• <b>ecoscore_grade:</b> Di skema terbaru Open Food Facts, kolom ini bernama <code>environmental_score_grade</code> dan dialiaskan ke <code>ecoscore_grade</code>.", s_bullet))
    story.append(Paragraph("• <b>storage_conditions:</b> Tidak tersedia di skema Parquet resmi sehingga diturunkan secara deterministik dari kategori pangan (mis. <code>frozen_minus18c</code>, <code>chilled_0_4c</code>, <code>chilled_2_6c</code>, <code>ambient_cool_dry</code>).", s_bullet))
    story.append(Paragraph("1.2 Ringkasan Temuan Utama SQL (4.884.596 SKU — Operasional Simulasi)", s_h2))
    cat_rows = [["Rank", "Kategori Pangan", "Total SKU", "Risiko Waste (%)", "Inventory at Risk (USD)", "Porsi Risiko (%)"]]
    for r in sql_sum["agg_category_vulnerability"]:
        cat_rows.append([str(r["vulnerability_rank"]), r["shelf_life_class"], f"{int(r['total_skus']):,}", f"{r['waste_risk_pct']:.2f}%", f"${r['total_risk_usd']:,.0f}", f"{r['financial_risk_share_pct']:.2f}%"])
    story.append(make_table(cat_rows, [1.2 * cm, 4.0 * cm, 2.7 * cm, 2.7 * cm, 3.8 * cm, 2.6 * cm]))
    story.append(Spacer(1, 0.35 * cm))
    story.append(RLImage(str(figs["cat"]), width=16.5 * cm, height=7.3 * cm))
    story.append(Paragraph("Gambar 1.2 — Distribusi Nilai Kerugian Berisiko & Tingkat Kerentanan per Kategori Pangan (Data Operasional Simulasi).", s_cap))
    story.append(PageBreak())

    # BAB 2
    story.append(Paragraph("Bab 2: Panduan Instalasi, Deployment & Akses Mobile", s_h1))
    story.append(Paragraph("Paket aplikasi telah dirancang portabel dengan database kompak <code>data/off_expiry_app.duckdb</code> (13,4 MB, memuat seluruh agregat 4,88 juta SKU serta 252.000 katalog produk lintas 9 kategori) dan model AI terlatih di folder <code>models/</code> sehingga dapat langsung dijalankan tanpa harus mengunduh ulang file Parquet 7,90 GB.", s_body))
    story.append(Paragraph("2.1 Instalasi Dependensi Sistem & Python", s_h2))
    story.append(Preformatted("# 1. Dependensi sistem (Ubuntu/Debian Linux untuk OCR & Barcode)\nsudo apt-get update && sudo apt-get install -y tesseract-ocr tesseract-ocr-ind libzbar0\n\n# 2. Buat virtual environment & instal pustaka Python\npython3 -m venv .venv\nsource .venv/bin/activate\npip install --upgrade pip\npip install -r requirements.txt\n\n# 3. Jalankan aplikasi Streamlit\nstreamlit run app.py --server.port 8501", s_code))
    story.append(Paragraph("2.2 Membangun Ulang Full Database (Opsional — 4,88 Juta Baris)", s_h2))
    story.append(Paragraph("Jika ingin mereproduksi seluruh pipeline dari awal pada komputer dengan RAM >= 12 GB dan ruang disk >= 20 GB:", s_body))
    story.append(Preformatted("# Unduh dataset penuh Open Food Facts (7,90 GB)\ncurl -L -o data/food.parquet \\\n  \"https://huggingface.co/datasets/openfoodfacts/product-database/resolve/main/food.parquet\"\n\n# Jalankan ETL penuh (DuckDB) dan pelatihan model ML/DL penuh\npython src/stage1_etl.py\npython src/stage2_analytics_and_ml.py", s_code))
    story.append(Paragraph("2.3 Akses via Browser Smartphone & Izin Kamera (HTTPS)", s_h2))
    story.append(Paragraph("Browser modern (Chrome Android & Safari iOS) mewajibkan koneksi <b>HTTPS</b> (atau <code>localhost</code>) agar komponen kamera <code>st.camera_input</code> diizinkan mengakses kamera belakang HP. Gunakan salah satu dari 3 cara berikut:", s_body))
    story.append(Paragraph("• <b>Opsi 1 — Streamlit Community Cloud (Gratis & HTTPS Otomatis):</b> Unggah paket proyek (<code>app.py</code>, <code>requirements.txt</code>, <code>packages.txt</code> berisi <code>tesseract-ocr</code> dan <code>libzbar0</code>, <code>src/</code>, <code>models/</code>, dan <code>data/off_expiry_app.duckdb</code>) ke GitHub, lalu deploy di <i>share.streamlit.io</i>.", s_bullet))
    story.append(Paragraph("• <b>Opsi 2 — Cloudflare Tunnel (Instan dari Laptop):</b> Jalankan <code>cloudflared tunnel --url http://localhost:8501</code>. Cloudflare akan memberikan URL <code>https://*.trycloudflare.com</code> yang langsung mendukung izin kamera di smartphone.", s_bullet))
    story.append(Paragraph("• <b>Opsi 3 — ngrok:</b> Jalankan <code>ngrok http 8501</code> dan buka tautan <code>https://</code> pada browser HP Anda.", s_bullet))
    story.append(PageBreak())

    # BAB 3
    story.append(Paragraph("Bab 3: Panduan Penggunaan Setiap Fitur Aplikasi", s_h1))
    story.append(Paragraph("3.1 Tab 1 — Live Camera Scanner (OCR Tanggal EXP & Barcode)", s_h2))
    story.append(Paragraph("1. Klik tombol <b>Take Photo</b> pada komponen kamera (atau pilih <b>Unggah Foto dari Galeri</b> / klik tombol <b>Uji dengan Contoh Label Kemasan</b>).<br/>2. Sistem menjalankan pra-pemrosesan OpenCV (CLAHE contrast enhancement, deskewing, bilateral filter, dan Gaussian adaptive thresholding) untuk membaca cetakan EXP/MFG serta barcode EAN-13.<br/>3. Jika barcode cocok dengan database Open Food Facts, nama produk, merek, kategori, jenis kemasan, dan jumlah aditif akan terisi otomatis. Tekan <b>Prediksi Risiko &amp; Rekomendasi Aksi</b> untuk melihat probabilitas risiko waste, estimasi sisa umur simpan dinamis, dan saran diskon.", s_body))
    sample_img = ASSETS_DIR / "sample_label_test.png"
    if sample_img.exists():
        story.append(RLImage(str(sample_img), width=11.5 * cm, height=7.1 * cm))
        story.append(Paragraph("Gambar 3.1 — Contoh Label Kemasan Uji (Barcode EAN-13 Nyata: 0193968901448 — Low-fat 1% Milk) yang Lulus Uji OCR & pyzbar 100%.", s_cap))
    story.append(Paragraph("3.2 Tab 2 — Dashboard Monitoring Real-Time & Visualisasi AI", s_h2))
    story.append(Paragraph("Menampilkan 4 kartu KPI utama responsif (Total SKU 4.884.596, Inventory at Risk simulasi $903,87 juta, Rasio Risiko Waste 46,39%, dan 894.244 Batch Kritis 1–7 Hari), diikuti oleh 9 grafik interaktif Plotly (kerentanan kategori, segmentasi bucket hari, proyeksi tren bulanan, dampak penyimpangan suhu cold-chain, heatmap interaksi aditif & kemasan, komparasi ML vs DL, kurva ROC, serta TreeSHAP) dan filter tabel prioritas FEFO.", s_body))
    story.append(Paragraph("3.3 Tab 3 — Input Produk Manual & Batch CSV", s_h2))
    story.append(Paragraph("Pengguna dapat mencari produk secara instan dari katalog DuckDB berdasarkan barcode atau nama produk untuk mengisi formulir otomatis, atau mengunduh template CSV, mengisi data batch gudang baru, mengunggahnya kembali, dan mengunduh hasil prediksi lengkap dengan rekomendasi diskon.", s_body))
    story.append(Paragraph("3.4 Tab 4 — Rekomendasi Aksi Otomatis (Prescriptive AI)", s_h2))
    story.append(Paragraph("Menerapkan aturan harga dinamis (<i>Dynamic Markdown Pricing</i>: 0%, 10%, 20%, 35%, hingga Flash Sale 50% untuk batch kritis &lt;= 2 hari) serta usulan jumlah unit redistribusi antar-gudang. Tersedia slider simulasi kenaikan suhu gudang (+0°C hingga +10°C) dan tombol ekspor instan ke <b>CSV</b> dan <b>Excel (.xlsx)</b>.", s_body))
    story.append(PageBreak())

    # BAB 4
    story.append(Paragraph("Bab 4: Dokumentasi Teknis & Bedah Kode", s_h1))
    story.append(Paragraph("4.1 Pipeline DuckDB SQL (Mengapa Dipilih, Cara Kerja, Target Output)", s_h2))
    story.append(Paragraph("• <b>Mengapa dipilih:</b> Pandas tradisional akan kehabisan RAM (15 GB) saat memuat 7,90 GB Parquet berisi 4,88 juta baris dengan 111 kolom bersarang. DuckDB mengeksekusi query kolumnar vektorisasi berbasis disk (<i>out-of-core</i>) dengan <i>column pruning</i> hanya pada 12 kolom relevan.<br/>• <b>Cara kerja:</b> File <code>src/stage1_etl.py</code> menjalankan CTE bertingkat (<code>base → classified → params → operational → final_calc</code>) menggunakan hash deterministik per <code>code</code> untuk reproduktibilitas 100%, kemudian menjalankan 4 query analitis di folder <code>sql/</code> menggunakan <code>RANK()</code>, <code>SUM() OVER()</code>, <code>CORR()</code>, dan <code>ROW_NUMBER() OVER (PARTITION BY shelf_life_class ORDER BY days_to_expire ASC)</code>.<br/>• <b>Target output:</b> <code>off_expiry_full.duckdb</code> (356 MB), <code>off_enriched_full.parquet</code> (222,7 MB ZSTD), dan <code>off_expiry_app.duckdb</code> (13,4 MB) yang memuat tabel agregat siap-tampil.", s_body))
    story.append(Paragraph("4.2 Arsitektur Model ML (LightGBM) vs DL (PyTorch Tabular MLP) & Anti-Leakage", s_h2))
    story.append(Paragraph("• <b>Kebijakan Anti-Leakage:</b> Pembagian Train (80% = 3.906.683 baris) dan Test (20% = 977.913 baris) dilakukan secara deterministik sebelum normalisasi. <b>Task A (Klasifikasi)</b> memakai 15 fitur hulu observable dan <i>tidak pernah</i> memakai <code>actual_remaining_shelf_life</code> maupun <code>inventory_at_risk_usd</code>. <b>Task B (Regresi)</b> hanya memakai 11 fitur produk dan lingkungan penyimpanan tanpa <code>waste_risk_flag</code>.<br/>• <b>LightGBM:</b> Histogram GBDT (<code>max_bin=127, num_leaves=63, n_estimators=220</code>) dengan dukungan fitur kategorikal natif dan <i>exact TreeSHAP</i> (<code>pred_contrib=True</code>).<br/>• <b>PyTorch Tabular MLP:</b> Arsitektur <code>Entity Embeddings → Linear(128)+BN+ReLU+Dropout(0.2) → Linear(64)+BN+ReLU+Dropout(0.15) → Linear(32)+BN+ReLU → Linear(1)</code>, dilatih 5 epoch pada seluruh 3,91 juta baris train dengan <code>batch_size=16384</code>, <code>AdamW</code>, dan <code>CosineAnnealingLR</code>.", s_body))
    mc = metrics["classification"]; mr = metrics["regression"]
    met_rows = [
        ["Tugas Prediksi", "Model", "ROC-AUC / R²", "PR-AUC / MAE", "F1 / RMSE", "Accuracy / MedAE"],
        ["Task A: Waste Risk (Clf)", "LightGBM", f"{mc['lightgbm']['roc_auc']:.5f}", f"{mc['lightgbm']['pr_auc']:.5f}", f"{mc['lightgbm']['f1']:.5f}", f"{mc['lightgbm']['accuracy']:.5f}"],
        ["Task A: Waste Risk (Clf)", "PyTorch MLP", f"{mc['pytorch_mlp']['roc_auc']:.5f}", f"{mc['pytorch_mlp']['pr_auc']:.5f}", f"{mc['pytorch_mlp']['f1']:.5f}", f"{mc['pytorch_mlp']['accuracy']:.5f}"],
        ["Task B: Shelf-Life (Reg)", "LightGBM", f"R²={mr['lightgbm']['r2']:.5f}", f"MAE={mr['lightgbm']['mae_days']:.2f} hr", f"RMSE={mr['lightgbm']['rmse_days']:.2f} hr", f"MedAE={mr['lightgbm']['median_ae_days']:.2f} hr"],
        ["Task B: Shelf-Life (Reg)", "PyTorch MLP", f"R²={mr['pytorch_mlp']['r2']:.5f}", f"MAE={mr['pytorch_mlp']['mae_days']:.2f} hr", f"RMSE={mr['pytorch_mlp']['rmse_days']:.2f} hr", f"MedAE={mr['pytorch_mlp']['median_ae_days']:.2f} hr"],
    ]
    story.append(make_table(met_rows, [3.9 * cm, 2.5 * cm, 2.6 * cm, 2.7 * cm, 2.7 * cm, 2.6 * cm]))
    story.append(Spacer(1, 0.3 * cm))
    story.append(RLImage(str(figs["mldl"]), width=16.5 * cm, height=6.6 * cm))
    story.append(Paragraph("Gambar 4.1 — Perbandingan Performa LightGBM vs PyTorch Tabular MLP pada 977.913 Baris Test Set.", s_cap))
    story.append(RLImage(str(figs["shap"]), width=16.5 * cm, height=6.6 * cm))
    story.append(Paragraph("Gambar 4.2 — Explainable AI (Global TreeSHAP) untuk Task A (Klasifikasi Risiko) & Task B (Regresi Umur Simpan).", s_cap))
    story.append(Paragraph("4.3 Pipeline Computer Vision (OpenCV + Tesseract OCR + pyzbar) & Struktur app.py", s_h2))
    story.append(Paragraph("• <b>src/ocr_scanner.py:</b> Mengonversi foto kamera ke grayscale, meningkatkan kontras cetakan tanggal dengan CLAHE (<code>clipLimit=2.2</code>), mengoreksi kemiringan dengan <code>cv2.minAreaRect</code>, menerapkan <code>adaptiveThreshold</code> Gaussian, lalu menjalankan Tesseract OCR dan parser Regex multibahasa (ID/EN: <i>EXP, Best Before, Use By, MFG, Baik Digunakan Sebelum</i>) sekaligus <code>pyzbar</code> (+ fallback <code>cv2.barcode.BarcodeDetector</code>).<br/>• <b>app.py:</b> Memakai <code>@st.cache_resource</code> untuk memuat model LightGBM & PyTorch satu kali dan <code>@st.cache_data</code> untuk membaca tabel agregat dari <code>off_expiry_app.duckdb</code> sehingga waktu muat halaman &lt; 1 detik bahkan pada perangkat mobile. Custom CSS media-query mengatur ulang grid KPI menjadi 2 kolom pada tablet dan 1 kolom vertikal pada layar HP sempit (&lt;= 460px).", s_body))

    doc.build(story, onFirstPage=header_footer, onLaterPages=header_footer)
    print(f"[Stage 4] PDF berhasil dibuat: {PDF_PATH} ({PDF_PATH.stat().st_size / 1e3:.1f} KB)")

if __name__ == "__main__":
    build_pdf()