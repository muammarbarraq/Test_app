-- Query 03: Korelasi Bahan Pengawet/Aditif (additives_n) & Kemasan terhadap Umur Simpan
WITH bucketed AS (
    SELECT
        packaging_tier,
        CASE
            WHEN additives_n = 0 THEN '0_Tanpa_Aditif'
            WHEN additives_n BETWEEN 1 AND 3 THEN '1_Rendah (1-3)'
            WHEN additives_n BETWEEN 4 AND 7 THEN '2_Sedang (4-7)'
            ELSE '3_Tinggi (8+)'
        END AS additives_bucket,
        additives_n,
        nominal_shelf_life_days,
        actual_remaining_shelf_life,
        waste_risk_flag,
        inventory_at_risk_usd
    FROM products_enriched
)
SELECT
    packaging_tier,
    additives_bucket,
    COUNT(*) AS sku_count,
    ROUND(AVG(nominal_shelf_life_days), 1) AS avg_nominal_days,
    ROUND(AVG(actual_remaining_shelf_life), 1) AS avg_actual_remaining_days,
    ROUND(100.0 * AVG(waste_risk_flag), 2) AS waste_risk_pct,
    ROUND(CORR(CAST(additives_n AS DOUBLE), CAST(nominal_shelf_life_days AS DOUBLE)), 4) AS corr_additives_nominal_sl,
    ROUND(CORR(CAST(additives_n AS DOUBLE), CAST(actual_remaining_shelf_life AS DOUBLE)), 4) AS corr_additives_actual_sl
FROM bucketed
GROUP BY packaging_tier, additives_bucket
ORDER BY packaging_tier, additives_bucket;
