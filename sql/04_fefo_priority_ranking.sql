-- Query 04: Prioritas Distribusi FEFO (First Expired, First Out) — Top Batch Kritis per Kategori
WITH fefo_candidates AS (
    SELECT
        code,
        product_name,
        brands,
        shelf_life_class,
        packaging_tier,
        storage_conditions,
        expiry_date,
        days_to_expire,
        storage_temp_c,
        humidity_pct,
        current_stock,
        daily_sales_velocity,
        unit_cost,
        actual_remaining_shelf_life,
        waste_risk_flag,
        inventory_at_risk_usd,
        ROW_NUMBER() OVER (
            PARTITION BY shelf_life_class
            ORDER BY days_to_expire ASC, inventory_at_risk_usd DESC
        ) AS fefo_rank_in_category,
        DENSE_RANK() OVER (
            ORDER BY days_to_expire ASC, inventory_at_risk_usd DESC
        ) AS global_fefo_priority
    FROM products_enriched
    WHERE days_to_expire BETWEEN 1 AND 14
      AND waste_risk_flag = 1
      AND product_name != 'Produk Tanpa Nama'
)
SELECT
    global_fefo_priority,
    fefo_rank_in_category,
    code,
    product_name,
    brands,
    shelf_life_class,
    packaging_tier,
    storage_conditions,
    expiry_date,
    days_to_expire,
    storage_temp_c,
    humidity_pct,
    current_stock,
    daily_sales_velocity,
    unit_cost,
    actual_remaining_shelf_life,
    inventory_at_risk_usd
FROM fefo_candidates
WHERE fefo_rank_in_category <= 100
ORDER BY shelf_life_class, fefo_rank_in_category;
