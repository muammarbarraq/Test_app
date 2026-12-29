-- Query 01: Total Potensi Kerugian Finansial (Inventory at Risk) & Segmentasi Risiko
-- Catatan: Variabel operasional (stok, kecepatan penjualan, harga pokok, suhu) merupakan DATA SIMULASI berbasis aturan kategori.
WITH risk_tiers AS (
    SELECT
        CASE
            WHEN days_to_expire <= 0 THEN '0_Kadaluwarsa (<=0 hari)'
            WHEN days_to_expire <= 3 THEN '1_Kritis (1-3 hari)'
            WHEN days_to_expire <= 7 THEN '2_Mendesak (4-7 hari)'
            WHEN days_to_expire <= 30 THEN '3_Waspada (8-30 hari)'
            ELSE '4_Aman (>30 hari)'
        END AS expiry_bucket,
        waste_risk_flag,
        current_stock,
        unit_cost,
        inventory_at_risk_usd,
        actual_remaining_shelf_life
    FROM products_enriched
),
agg AS (
    SELECT
        expiry_bucket,
        COUNT(*) AS sku_count,
        SUM(waste_risk_flag) AS at_risk_skus,
        ROUND(100.0 * AVG(waste_risk_flag), 2) AS waste_risk_pct,
        ROUND(SUM(current_stock * unit_cost), 2) AS total_inventory_value_usd,
        ROUND(SUM(inventory_at_risk_usd), 2) AS inventory_at_risk_usd,
        ROUND(AVG(actual_remaining_shelf_life), 2) AS avg_actual_remaining_days
    FROM risk_tiers
    GROUP BY expiry_bucket
)
SELECT
    expiry_bucket,
    sku_count,
    at_risk_skus,
    waste_risk_pct,
    total_inventory_value_usd,
    inventory_at_risk_usd,
    ROUND(100.0 * inventory_at_risk_usd / NULLIF(SUM(inventory_at_risk_usd) OVER (), 0), 2) AS share_of_total_risk_pct,
    avg_actual_remaining_days
FROM agg
ORDER BY expiry_bucket;
