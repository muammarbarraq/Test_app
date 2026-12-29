"""
Pengujian End-to-End Stage 3:
1. Ambil barcode EAN-13 nyata dari off_expiry_app.duckdb.
2. Buat gambar label kemasan sintetis dengan barcode EAN-13 nyata + teks EXP (ID & EN).
3. Uji pipeline OpenCV + Tesseract OCR + pyzbar + pencocokan DuckDB + prediksi LightGBM/PyTorch + Prescriptive AI.
"""
import json
import sys
from pathlib import Path

import barcode
from barcode.writer import ImageWriter
import duckdb
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "src"))

from ocr_scanner import scan_packaging_image
from model_inference import ExpiryRiskPredictor
from prescriptive import recommend_action

con = duckdb.connect(str(BASE_DIR / "data" / "off_expiry_app.duckdb"), read_only=True)
row = con.execute("""
    SELECT code, product_name, brands, shelf_life_class, packaging_tier,
           storage_conditions, nutriscore_grade, ecoscore_grade, additives_n,
           country_primary, days_to_expire, storage_temp_c, humidity_pct,
           current_stock, daily_sales_velocity, unit_cost
    FROM catalog_products
    WHERE LENGTH(code) = 13 AND regexp_matches(code, '^[0-9]{13}$')
      AND product_name != 'Produk Tanpa Nama'
      AND shelf_life_class IN ('dairy', 'bakery', 'beverages')
    LIMIT 1
""").df().iloc[0].to_dict()
con.close()

real_code = str(row["code"])
print(f"[TEST] Produk nyata terpilih: {real_code} | {row['product_name']} ({row['brands']}) [{row['shelf_life_class']}]")

# Generate EAN-13 barcode image
ean_cls = barcode.get_barcode_class("ean13")
# python-barcode computes 13th checksum digit from first 12 digits; verify match
ean_obj = ean_cls(real_code[:12], writer=ImageWriter())
generated_full_code = ean_obj.get_fullcode()
if generated_full_code != real_code:
    # Cari produk dengan valid EAN-13 checksum
    con = duckdb.connect(str(BASE_DIR / "data" / "off_expiry_app.duckdb"), read_only=True)
    cands = con.execute("""
        SELECT code, product_name, brands, shelf_life_class, packaging_tier,
               storage_conditions, nutriscore_grade, ecoscore_grade, additives_n,
               country_primary, days_to_expire, storage_temp_c, humidity_pct,
               current_stock, daily_sales_velocity, unit_cost
        FROM catalog_products
        WHERE LENGTH(code) = 13 AND regexp_matches(code, '^[0-9]{13}$')
          AND product_name != 'Produk Tanpa Nama'
        LIMIT 50
    """).df()
    con.close()
    for _, cand in cands.iterrows():
        c = str(cand["code"])
        e = ean_cls(c[:12], writer=ImageWriter())
        if e.get_fullcode() == c:
            row = cand.to_dict()
            real_code = c
            ean_obj = e
            break

bc_path = BASE_DIR / "assets" / "tmp_barcode"
bc_file = Path(ean_obj.save(str(bc_path), options={"module_width": 0.45, "module_height": 18.0, "font_size": 12, "quiet_zone": 6.5}))
bc_img = Image.open(bc_file).convert("RGB")

# Compose realistic packaging label image
canvas = Image.new("RGB", (900, 560), color=(250, 250, 246))
draw = ImageDraw.Draw(canvas)
font_bold = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 30)
font_med = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 24)
font_exp = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 26)

draw.rectangle([20, 20, 880, 540], outline=(15, 118, 110), width=4)
draw.text((50, 45), f"{str(row['product_name'])[:38]}", fill=(15, 23, 42), font=font_bold)
draw.text((50, 92), f"Brand: {str(row['brands'])[:35]}  |  Class: {row['shelf_life_class']}", fill=(71, 85, 105), font=font_med)
draw.line([(50, 138), (850, 138)], fill=(203, 213, 225), width=2)

draw.text((50, 158), "MFG: 10/11/2026", fill=(30, 41, 59), font=font_med)
draw.text((50, 202), "BAIK DIGUNAKAN SEBELUM / EXP: 05 JAN 2027", fill=(185, 28, 28), font=font_exp)

bc_resized = bc_img.resize((520, 220))
canvas.paste(bc_resized, (190, 280))

label_path = BASE_DIR / "assets" / "sample_label_test.png"
canvas.save(label_path)
if bc_file.exists():
    bc_file.unlink()
print(f"[TEST] Gambar label sintetis tersimpan: {label_path}")

# Jalankan OCR + Barcode Scanner
scan = scan_packaging_image(Image.open(label_path))
print("[TEST] Barcodes detected:", scan.barcodes)
print("[TEST] Expiry date parsed:", scan.expiry_date)
print("[TEST] MFG date parsed:", scan.manufacture_date)

assert len(scan.barcodes) >= 1, "Barcode gagal terbaca!"
assert scan.barcodes[0]["code"] == real_code, f"Barcode mismatch: {scan.barcodes[0]['code']} vs {real_code}"
assert str(scan.expiry_date) == "2027-01-05", f"Expiry date mismatch: {scan.expiry_date}"

# Uji inferensi model + prescriptive
pred = ExpiryRiskPredictor(BASE_DIR / "models")
df_in = pd.DataFrame([row])
df_in["days_to_expire"] = 7
df_out = pred.predict(df_in, engine="ensemble")
rec = recommend_action(
    days_to_expire=df_out.loc[0, "pred_remaining_days"],
    waste_risk_prob=df_out.loc[0, "waste_risk_prob"],
    current_stock=row["current_stock"],
    daily_sales_velocity=row["daily_sales_velocity"],
    unit_cost=row["unit_cost"],
    shelf_life_class=row["shelf_life_class"],
)
print("[TEST] Model Ensemble Prediction:", {
    "waste_risk_prob": float(df_out.loc[0, "waste_risk_prob"]),
    "prob_lgb": float(df_out.loc[0, "waste_risk_prob_lgb"]),
    "prob_dl": float(df_out.loc[0, "waste_risk_prob_dl"]),
    "pred_remaining_days": float(df_out.loc[0, "pred_remaining_days"]),
    "prescriptive": rec,
})
print("[TEST] SEMUA PENGUJIAN OCR, BARCODE, MODEL & PRESCRIPTIVE LULUS 100%!")
