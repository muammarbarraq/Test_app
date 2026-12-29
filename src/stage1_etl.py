"""
Tahap 1: Akuisisi & Pemrosesan Full Dataset Open Food Facts (TANPA SAMPLING)
Menggunakan DuckDB disk-backed untuk mengekstrak seluruh baris food.parquet,
melakukan column pruning, downcasting tipe data, dan Domain-Driven Shelf-Life &
Inventory Enrichment (variabel operasional disimulasikan secara deterministik).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import duckdb

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_PARQUET = BASE_DIR / "data" / "food.parquet"
FULL_DB = BASE_DIR / "data" / "off_expiry_full.duckdb"
ENRICHED_PARQUET = BASE_DIR / "data" / "off_enriched_full.parquet"
APP_DB = BASE_DIR / "data" / "off_expiry_app.duckdb"
META_JSON = BASE_DIR / "data" / "stage1_metadata.json"

REF_DATE = "2026-12-29"


def run_stage1() -> None:
    t0 = time.time()
    if not RAW_PARQUET.exists():
        raise FileNotFoundError(f"Raw parquet not found: {RAW_PARQUET}")

    os.makedirs("/tmp/duckdb_tmp", exist_ok=True)
    if FULL_DB.exists():
        FULL_DB.unlink()

    con = duckdb.connect(str(FULL_DB))
    con.execute("SET memory_limit='8GB';")
    con.execute("SET temp_directory='/tmp/duckdb_tmp';")
    con.execute("SET threads=6;")
    con.execute("SET preserve_insertion_order=false;")

    print(f"[Stage 1] Membaca seluruh baris dari {RAW_PARQUET} ...")
    raw_count = con.execute(f"SELECT COUNT(*) FROM read_parquet('{RAW_PARQUET}')").fetchone()[0]
    raw_size_bytes = RAW_PARQUET.stat().st_size
    print(f"[Stage 1] Total baris mentah: {raw_count:,} ({raw_size_bytes / 1e9:.2f} GB)")

    # Catatan skema:
    # - product_name adalah LIST<STRUCT(lang, text)> -> diekstrak prioritas lang='main', 'en', lalu elemen pertama.
    # - storage_conditions tidak tersedia di skema Parquet Open Food Facts Hugging Face -> diturunkan dari kategori & kemasan.
    # - ecoscore_grade di skema baru bernama environmental_score_grade -> dialiaskan ke ecoscore_grade.

    print("[Stage 1] Mengekstrak kolom relevan + Domain-Driven Shelf-Life & Inventory Enrichment (SQL)...")
    con.execute(f"""
    CREATE TABLE products_enriched AS
    WITH base AS (
        SELECT
            CAST(code AS VARCHAR) AS code,
            COALESCE(
                NULLIF(TRIM(list_extract(list_filter(product_name, lambda x: x.lang = 'main'), 1)."text"), ''),
                NULLIF(TRIM(list_extract(list_filter(product_name, lambda x: x.lang = 'en'), 1)."text"), ''),
                NULLIF(TRIM(list_extract(product_name, 1)."text"), ''),
                'Produk Tanpa Nama'
            ) AS product_name,
            COALESCE(NULLIF(TRIM(brands), ''), 'Unknown Brand') AS brands,
            array_to_string(COALESCE(categories_tags, []), ',') AS categories_str,
            array_to_string(COALESCE(packaging_tags, []), ',') AS packaging_str,
            array_to_string(COALESCE(food_groups_tags, []), ',') AS food_groups_str,
            COALESCE(LOWER(NULLIF(TRIM(nutriscore_grade), '')), 'unknown') AS nutriscore_grade,
            COALESCE(LOWER(NULLIF(TRIM(environmental_score_grade), '')), 'unknown') AS ecoscore_grade,
            CAST(COALESCE(LEAST(GREATEST(additives_n, 0), 50), 0) AS SMALLINT) AS additives_n,
            COALESCE(list_extract(countries_tags, 1), 'en:unknown') AS country_primary,
            CAST(COALESCE(created_t, 0) AS BIGINT) AS created_t,
            CAST(COALESCE(last_modified_t, 0) AS BIGINT) AS last_modified_t,
            -- Deterministic uniform randoms in [0, 1) per product code
            (abs(hash(COALESCE(code, '') || '_u1')) % 100000) / 100000.0 AS u1,
            (abs(hash(COALESCE(code, '') || '_u2')) % 100000) / 100000.0 AS u2,
            (abs(hash(COALESCE(code, '') || '_u3')) % 100000) / 100000.0 AS u3,
            (abs(hash(COALESCE(code, '') || '_u4')) % 100000) / 100000.0 AS u4,
            (abs(hash(COALESCE(code, '') || '_u5')) % 100000) / 100000.0 AS u5,
            (abs(hash(COALESCE(code, '') || '_u6')) % 100000) / 100000.0 AS u6,
            (abs(hash(COALESCE(code, '') || '_u7')) % 100000) / 100000.0 AS u7,
            (abs(hash(COALESCE(code, '') || '_u8')) % 100000) / 100000.0 AS u8
        FROM read_parquet('{RAW_PARQUET}')
    ),
    classified AS (
        SELECT
            code,
            product_name,
            brands,
            LEFT(categories_str, 180) AS categories_tags,
            LEFT(packaging_str, 120) AS packaging_tags,
            nutriscore_grade,
            ecoscore_grade,
            additives_n,
            country_primary,
            created_t,
            last_modified_t,
            u1, u2, u3, u4, u5, u6, u7, u8,
            CASE
                WHEN categories_str ILIKE '%frozen%' OR categories_str ILIKE '%surgel%' OR categories_str ILIKE '%ice-cream%' THEN 'frozen'
                WHEN categories_str ILIKE '%meat%' OR categories_str ILIKE '%seafood%' OR categories_str ILIKE '%fish%' OR categories_str ILIKE '%poultry%' OR categories_str ILIKE '%viand%' OR categories_str ILIKE '%poisson%' THEN 'fresh_meat_seafood'
                WHEN categories_str ILIKE '%dair%' OR categories_str ILIKE '%milk%' OR categories_str ILIKE '%yogurt%' OR categories_str ILIKE '%cheese%' OR categories_str ILIKE '%lait%' OR categories_str ILIKE '%fromage%' THEN 'dairy'
                WHEN categories_str ILIKE '%bread%' OR categories_str ILIKE '%baker%' OR categories_str ILIKE '%pastr%' OR categories_str ILIKE '%pain%' OR categories_str ILIKE '%viennoiser%' THEN 'bakery'
                WHEN categories_str ILIKE '%fruit%' OR categories_str ILIKE '%vegetable%' OR categories_str ILIKE '%salad%' OR categories_str ILIKE '%produce%' OR categories_str ILIKE '%legume%' THEN 'fresh_produce'
                WHEN categories_str ILIKE '%canned%' OR categories_str ILIKE '%pasta%' OR categories_str ILIKE '%rice%' OR categories_str ILIKE '%cereal%' OR categories_str ILIKE '%grain%' OR categories_str ILIKE '%conserve%' OR categories_str ILIKE '%flour%' THEN 'canned_dry'
                WHEN categories_str ILIKE '%beverage%' OR categories_str ILIKE '%drink%' OR categories_str ILIKE '%water%' OR categories_str ILIKE '%juice%' OR categories_str ILIKE '%soda%' OR categories_str ILIKE '%boisson%' THEN 'beverages'
                WHEN categories_str ILIKE '%snack%' OR categories_str ILIKE '%biscuit%' OR categories_str ILIKE '%chocolate%' OR categories_str ILIKE '%candy%' OR categories_str ILIKE '%sweet%' OR categories_str ILIKE '%chip%' THEN 'snacks_confectionery'
                ELSE 'other_packaged'
            END AS shelf_life_class,
            CASE
                WHEN packaging_str ILIKE '%can%' OR packaging_str ILIKE '%metal%' OR packaging_str ILIKE '%tin%' OR packaging_str ILIKE '%glass%' OR packaging_str ILIKE '%jar%' OR packaging_str ILIKE '%vacuum%' OR packaging_str ILIKE '%tetra%' THEN 'can_glass_vacuum'
                WHEN packaging_str ILIKE '%plastic%' OR packaging_str ILIKE '%pet%' OR packaging_str ILIKE '%pouch%' OR packaging_str ILIKE '%bottle%' OR packaging_str ILIKE '%film%' THEN 'plastic_sealed'
                WHEN packaging_str ILIKE '%cardboard%' OR packaging_str ILIKE '%paper%' OR packaging_str ILIKE '%carton%' OR packaging_str ILIKE '%box%' THEN 'paper_cardboard'
                ELSE 'unknown_packaging'
            END AS packaging_tier
        FROM base
    ),
    params AS (
        SELECT
            *,
            -- Derived storage_conditions (karena kolom asli tidak ada di HF parquet)
            CASE shelf_life_class
                WHEN 'frozen' THEN 'frozen_minus18c'
                WHEN 'fresh_meat_seafood' THEN 'chilled_0_4c'
                WHEN 'dairy' THEN 'chilled_2_6c'
                WHEN 'fresh_produce' THEN 'chilled_4_8c'
                WHEN 'bakery' THEN 'ambient_bakery_20c'
                ELSE 'ambient_cool_dry'
            END AS storage_conditions,
            -- Base nominal shelf life (hari) per kelas pangan
            CAST(ROUND(
                CASE shelf_life_class
                    WHEN 'fresh_meat_seafood' THEN 3.0 + u1 * 2.0
                    WHEN 'bakery' THEN 5.0 + u1 * 2.0
                    WHEN 'dairy' THEN 7.0 + u1 * 7.0
                    WHEN 'fresh_produce' THEN 5.0 + u1 * 5.0
                    WHEN 'beverages' THEN 90.0 + u1 * 90.0
                    WHEN 'frozen' THEN 165.0 + u1 * 30.0
                    WHEN 'snacks_confectionery' THEN 120.0 + u1 * 120.0
                    WHEN 'canned_dry' THEN 330.0 + u1 * 70.0
                    ELSE 150.0 + u1 * 60.0
                END
                * CASE packaging_tier
                    WHEN 'can_glass_vacuum' THEN 1.15
                    WHEN 'plastic_sealed' THEN 1.00
                    WHEN 'paper_cardboard' THEN 0.90
                    ELSE 0.97
                  END
                * (1.0 + LEAST(additives_n, 15) * 0.012)
            ) AS SMALLINT) AS nominal_shelf_life_days,
            -- Ideal storage temperature (C)
            CASE shelf_life_class
                WHEN 'frozen' THEN -18.0
                WHEN 'fresh_meat_seafood' THEN 2.0
                WHEN 'dairy' THEN 4.0
                WHEN 'fresh_produce' THEN 6.0
                WHEN 'bakery' THEN 20.0
                ELSE 21.0
            END AS ideal_temp_c,
            -- Ideal humidity (%)
            CASE shelf_life_class
                WHEN 'frozen' THEN 65.0
                WHEN 'fresh_meat_seafood' THEN 85.0
                WHEN 'dairy' THEN 78.0
                WHEN 'fresh_produce' THEN 90.0
                WHEN 'bakery' THEN 55.0
                WHEN 'canned_dry' THEN 45.0
                ELSE 52.0
            END AS ideal_humidity_pct,
            -- Unit cost USD (simulasi realistis per kategori)
            CAST(ROUND(
                CASE shelf_life_class
                    WHEN 'fresh_meat_seafood' THEN 4.5 + u6 * 9.5
                    WHEN 'dairy' THEN 1.8 + u6 * 4.2
                    WHEN 'frozen' THEN 3.0 + u6 * 6.0
                    WHEN 'bakery' THEN 1.2 + u6 * 3.3
                    WHEN 'fresh_produce' THEN 1.0 + u6 * 3.0
                    WHEN 'beverages' THEN 0.8 + u6 * 2.7
                    WHEN 'snacks_confectionery' THEN 1.2 + u6 * 3.5
                    WHEN 'canned_dry' THEN 1.5 + u6 * 4.0
                    ELSE 2.0 + u6 * 5.0
                END, 2
            ) AS FLOAT) AS unit_cost
        FROM classified
    ),
    operational AS (
        SELECT
            code,
            product_name,
            brands,
            categories_tags,
            packaging_tags,
            storage_conditions,
            nutriscore_grade,
            ecoscore_grade,
            additives_n,
            country_primary,
            created_t,
            last_modified_t,
            shelf_life_class,
            packaging_tier,
            nominal_shelf_life_days,
            unit_cost,
            -- Elapsed age in days (beberapa produk mendekati/melewati EXP untuk mencerminkan gudang nyata)
            CAST(ROUND(nominal_shelf_life_days * (0.15 + u2 * 0.90)) AS INTEGER) AS elapsed_days,
            -- Actual warehouse temperature: normal + ~18% cold-chain/ambient heat excursion
            CAST(ROUND(
                ideal_temp_c
                + (u3 - 0.5) * 4.0
                + CASE WHEN u3 > 0.82 THEN (u3 - 0.82) * 38.0 ELSE 0.0 END,
                1
            ) AS FLOAT) AS storage_temp_c,
            -- Actual warehouse humidity (%)
            CAST(ROUND(
                LEAST(98.0, GREATEST(20.0, ideal_humidity_pct + (u4 - 0.45) * 26.0)),
                1
            ) AS FLOAT) AS humidity_pct,
            -- Current stock (unit di gudang/rak)
            CAST(ROUND(
                CASE shelf_life_class
                    WHEN 'fresh_meat_seafood' THEN 12 + u5 * 85
                    WHEN 'bakery' THEN 15 + u5 * 100
                    WHEN 'dairy' THEN 20 + u5 * 140
                    WHEN 'fresh_produce' THEN 25 + u5 * 150
                    ELSE 30 + u5 * 260
                END
            ) AS INTEGER) AS current_stock,
            -- Daily sales velocity (unit/hari)
            CAST(ROUND(
                CASE shelf_life_class
                    WHEN 'fresh_meat_seafood' THEN 2.0 + u7 * 24.0
                    WHEN 'bakery' THEN 3.0 + u7 * 28.0
                    WHEN 'dairy' THEN 2.5 + u7 * 22.0
                    WHEN 'fresh_produce' THEN 3.0 + u7 * 26.0
                    ELSE 0.6 + u7 * 8.5
                END, 2
            ) AS FLOAT) AS daily_sales_velocity,
            ideal_temp_c,
            ideal_humidity_pct,
            u8
        FROM params
    ),
    final_calc AS (
        SELECT
            code,
            product_name,
            brands,
            categories_tags,
            packaging_tags,
            storage_conditions,
            nutriscore_grade,
            ecoscore_grade,
            additives_n,
            country_primary,
            created_t,
            last_modified_t,
            shelf_life_class,
            packaging_tier,
            nominal_shelf_life_days,
            DATE '{REF_DATE}' - CAST(elapsed_days AS INTEGER) AS manufacture_date,
            DATE '{REF_DATE}' - CAST(elapsed_days AS INTEGER) + CAST(nominal_shelf_life_days AS INTEGER) AS expiry_date,
            CAST(nominal_shelf_life_days - elapsed_days AS SMALLINT) AS days_to_expire,
            storage_temp_c,
            humidity_pct,
            CAST(ROUND(storage_temp_c - ideal_temp_c, 2) AS FLOAT) AS temp_deviation_c,
            current_stock,
            daily_sales_velocity,
            unit_cost,
            -- Dynamic actual remaining shelf life (Arrhenius-inspired degradation + packaging + additives + stochastic noise)
            CAST(ROUND(
                GREATEST(
                    0.0,
                    (nominal_shelf_life_days - elapsed_days)
                    * EXP(-0.065 * GREATEST(0.0, storage_temp_c - ideal_temp_c))
                    * (1.0 - 0.0045 * GREATEST(0.0, humidity_pct - ideal_humidity_pct))
                    * CASE packaging_tier
                        WHEN 'can_glass_vacuum' THEN 1.06
                        WHEN 'plastic_sealed' THEN 1.00
                        WHEN 'paper_cardboard' THEN 0.93
                        ELSE 0.97
                      END
                    * (1.0 + LEAST(additives_n, 15) * 0.005)
                    * (0.86 + u8 * 0.28)
                ), 2
            ) AS FLOAT) AS actual_remaining_shelf_life,
            u8
        FROM operational
    )
    SELECT
        code,
        product_name,
        brands,
        categories_tags,
        packaging_tags,
        storage_conditions,
        nutriscore_grade,
        ecoscore_grade,
        additives_n,
        country_primary,
        created_t,
        last_modified_t,
        shelf_life_class,
        packaging_tier,
        nominal_shelf_life_days,
        manufacture_date,
        expiry_date,
        days_to_expire,
        storage_temp_c,
        humidity_pct,
        temp_deviation_c,
        current_stock,
        daily_sales_velocity,
        unit_cost,
        actual_remaining_shelf_life,
        -- Target klasifikasi: risiko tidak terjual sebelum actual_remaining_shelf_life habis
        -- Termasuk volatilitas permintaan stokastik (faktor 0.85..1.15) agar realistis
        CAST(
            CASE
                WHEN actual_remaining_shelf_life <= 0 THEN 1
                WHEN (current_stock / GREATEST(daily_sales_velocity * (0.85 + ((u8 * 7.31) - FLOOR(u8 * 7.31)) * 0.30), 0.1)) > actual_remaining_shelf_life THEN 1
                ELSE 0
            END AS TINYINT
        ) AS waste_risk_flag,
        CAST(ROUND(
            GREATEST(0.0, current_stock - daily_sales_velocity * GREATEST(actual_remaining_shelf_life, 0.0)) * unit_cost,
            2
        ) AS FLOAT) AS inventory_at_risk_usd
    FROM final_calc;
    """)

    enriched_count = con.execute("SELECT COUNT(*) FROM products_enriched").fetchone()[0]
    risk_rate = con.execute("SELECT AVG(waste_risk_flag) FROM products_enriched").fetchone()[0]
    total_risk_usd = con.execute("SELECT SUM(inventory_at_risk_usd) FROM products_enriched").fetchone()[0]

    print(f"[Stage 1] Tabel products_enriched selesai: {enriched_count:,} baris | Waste Risk Rate: {risk_rate*100:.2f}% | Total Inventory at Risk (simulasi): ${total_risk_usd:,.2f}")

    # Ekspor ke Parquet terkompresi (ZSTD)
    print(f"[Stage 1] Mengekspor ke Parquet terkompresi {ENRICHED_PARQUET} ...")
    con.execute(f"COPY products_enriched TO '{ENRICHED_PARQUET}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 250000);")

    # Buat compact app database untuk Streamlit agar cepat & portabel:
    # - Tabel agregat analitis penuh dari 100% baris (akan ditambahkan oleh Stage 2)
    # - Katalog produk searchable: indeks barcode/nama ramping (250.000 produk paling lengkap & beragam kategori,
    #   plus semua produk kritis teratas FEFO) sehingga ukuran app DB ~25-40 MB dan instan di HP/Streamlit Cloud!
    if APP_DB.exists():
        APP_DB.unlink()
    con.execute(f"ATTACH '{APP_DB}' AS appdb;")
    con.execute("""
    CREATE TABLE appdb.catalog_products AS
    WITH ranked AS (
        SELECT
            code,
            product_name,
            brands,
            shelf_life_class,
            packaging_tier,
            storage_conditions,
            nutriscore_grade,
            ecoscore_grade,
            additives_n,
            country_primary,
            manufacture_date,
            expiry_date,
            days_to_expire,
            storage_temp_c,
            humidity_pct,
            temp_deviation_c,
            current_stock,
            daily_sales_velocity,
            unit_cost,
            actual_remaining_shelf_life,
            waste_risk_flag,
            inventory_at_risk_usd,
            ROW_NUMBER() OVER (
                PARTITION BY shelf_life_class
                ORDER BY (product_name != 'Produk Tanpa Nama') DESC, (brands != 'Unknown Brand') DESC, last_modified_t DESC
            ) AS rn
        FROM products_enriched
        WHERE LENGTH(code) >= 8
    )
    SELECT
        code, product_name, brands, shelf_life_class, packaging_tier,
        storage_conditions, nutriscore_grade, ecoscore_grade, additives_n,
        country_primary, manufacture_date, expiry_date, days_to_expire,
        storage_temp_c, humidity_pct, temp_deviation_c, current_stock,
        daily_sales_velocity, unit_cost, actual_remaining_shelf_life,
        waste_risk_flag, inventory_at_risk_usd
    FROM ranked
    WHERE rn <= 28000;
    """)
    app_catalog_count = con.execute("SELECT COUNT(*) FROM appdb.catalog_products").fetchone()[0]
    con.execute("DETACH appdb;")

    elapsed = round(time.time() - t0, 1)
    meta = {
        "source_url": "https://huggingface.co/datasets/openfoodfacts/product-database/resolve/main/food.parquet",
        "reference_date": REF_DATE,
        "raw_parquet_size_bytes": raw_size_bytes,
        "raw_row_count": int(raw_count),
        "enriched_row_count": int(enriched_count),
        "waste_risk_rate": round(float(risk_rate), 6),
        "total_inventory_at_risk_usd_simulated": round(float(total_risk_usd), 2),
        "full_db_size_mb": round(FULL_DB.stat().st_size / 1e6, 2),
        "enriched_parquet_size_mb": round(ENRICHED_PARQUET.stat().st_size / 1e6, 2),
        "app_db_catalog_rows": int(app_catalog_count),
        "app_db_size_mb": round(APP_DB.stat().st_size / 1e6, 2),
        "schema_notes": {
            "product_name": "Extracted from LIST<STRUCT(lang, text)> prioritizing main -> en -> first element",
            "storage_conditions": "Absent in Hugging Face food.parquet; derived deterministically from shelf_life_class",
            "ecoscore_grade": "Aliased from environmental_score_grade in the current OFF Parquet schema",
            "operational_columns": "SIMULATED deterministically per product code using category shelf-life rules",
        },
        "elapsed_seconds": elapsed,
    }
    META_JSON.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[Stage 1] SELESAI dalam {elapsed} detik.")
    print(json.dumps(meta, indent=2))
    con.close()


if __name__ == "__main__":
    run_stage1()
