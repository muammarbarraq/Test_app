"""
Tahap 2: Analisis SQL (100% Data Penuh) & Pemodelan Machine Learning (LightGBM) +
Deep Learning (PyTorch Tabular MLP) pada Seluruh Dataset Open Food Facts.
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, Any, List

import duckdb
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    median_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_inference import (
    CAT_COLS,
    CLF_FEATURES,
    CLF_NUM_COLS,
    REG_FEATURES,
    REG_NUM_COLS,
    TabularMLP,
)

BASE_DIR = Path(__file__).resolve().parent.parent
FULL_DB = BASE_DIR / "data" / "off_expiry_full.duckdb"
APP_DB = BASE_DIR / "data" / "off_expiry_app.duckdb"
SQL_DIR = BASE_DIR / "sql"
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"

torch.set_num_threads(8)


def run_sql_analytics(con: duckdb.DuckDBPyConnection) -> Dict[str, Any]:
    print("[Stage 2] Menjalankan Query Analitis DuckDB SQL pada 100% data penuh...")
    con.execute(f"ATTACH '{APP_DB}' AS appdb;")

    sql_files = [
        ("agg_inventory_at_risk", SQL_DIR / "01_inventory_at_risk.sql"),
        ("agg_category_vulnerability", SQL_DIR / "02_category_vulnerability.sql"),
        ("agg_additives_packaging", SQL_DIR / "03_additives_packaging_correlation.sql"),
        ("fefo_priority_top", SQL_DIR / "04_fefo_priority_ranking.sql"),
    ]

    summaries: Dict[str, Any] = {}
    for tbl_name, path in sql_files:
        query = path.read_text(encoding="utf-8").strip().rstrip(";")
        con.execute(f"DROP TABLE IF EXISTS appdb.{tbl_name};")
        con.execute(f"CREATE TABLE appdb.{tbl_name} AS {query};")
        df = con.execute(f"SELECT * FROM appdb.{tbl_name}").df()
        print(f"  -> {tbl_name}: {len(df)} baris")
        summaries[tbl_name] = df.head(25).to_dict(orient="records")

    # Tabel agregat tambahan untuk grafik dashboard (dari 100% data penuh)
    extra_queries = {
        "agg_kpi_global": """
            SELECT
                COUNT(*) AS total_skus,
                SUM(waste_risk_flag) AS total_at_risk_skus,
                ROUND(100.0 * AVG(waste_risk_flag), 2) AS overall_waste_risk_pct,
                ROUND(SUM(current_stock * unit_cost), 2) AS total_inventory_value_usd,
                ROUND(SUM(inventory_at_risk_usd), 2) AS total_inventory_at_risk_usd,
                SUM(CASE WHEN days_to_expire <= 7 AND days_to_expire > 0 THEN 1 ELSE 0 END) AS critical_7d_skus,
                SUM(CASE WHEN days_to_expire <= 0 THEN 1 ELSE 0 END) AS expired_skus,
                ROUND(AVG(actual_remaining_shelf_life), 2) AS avg_actual_remaining_days,
                ROUND(CORR(CAST(additives_n AS DOUBLE), CAST(actual_remaining_shelf_life AS DOUBLE)), 4) AS global_corr_additives_sl
            FROM products_enriched
        """,
        "agg_expiry_trend": """
            SELECT
                DATE_TRUNC('month', expiry_date) AS expiry_month,
                shelf_life_class,
                COUNT(*) AS sku_count,
                SUM(waste_risk_flag) AS at_risk_skus,
                ROUND(SUM(inventory_at_risk_usd), 2) AS risk_usd
            FROM products_enriched
            WHERE expiry_date BETWEEN DATE '2026-12-01' AND DATE '2028-02-01'
            GROUP BY 1, 2
            ORDER BY 1, 2
        """,
        "agg_temp_excursion": """
            SELECT
                shelf_life_class,
                CASE
                    WHEN temp_deviation_c <= 0 THEN '0_Ideal (<=0C)'
                    WHEN temp_deviation_c <= 3 THEN '1_Ringan (0-3C)'
                    WHEN temp_deviation_c <= 6 THEN '2_Sedang (3-6C)'
                    ELSE '3_Ekstrem (>6C)'
                END AS temp_excursion_bucket,
                COUNT(*) AS sku_count,
                ROUND(AVG(days_to_expire), 2) AS avg_nominal_days_left,
                ROUND(AVG(actual_remaining_shelf_life), 2) AS avg_actual_days_left,
                ROUND(100.0 * AVG(waste_risk_flag), 2) AS waste_risk_pct
            FROM products_enriched
            GROUP BY 1, 2
            ORDER BY 1, 2
        """,
        "agg_top_countries": """
            SELECT
                country_primary,
                COUNT(*) AS sku_count,
                ROUND(100.0 * AVG(waste_risk_flag), 2) AS waste_risk_pct,
                ROUND(SUM(inventory_at_risk_usd), 2) AS total_risk_usd
            FROM products_enriched
            GROUP BY 1
            ORDER BY sku_count DESC
            LIMIT 15
        """,
        "agg_nutri_eco": """
            SELECT
                nutriscore_grade,
                ecoscore_grade,
                COUNT(*) AS sku_count,
                ROUND(100.0 * AVG(waste_risk_flag), 2) AS waste_risk_pct,
                ROUND(AVG(actual_remaining_shelf_life), 2) AS avg_actual_days
            FROM products_enriched
            WHERE nutriscore_grade IN ('a','b','c','d','e','unknown')
              AND ecoscore_grade IN ('a','b','c','d','e','unknown')
            GROUP BY 1, 2
            ORDER BY sku_count DESC
        """,
    }
    for tbl_name, q in extra_queries.items():
        con.execute(f"DROP TABLE IF EXISTS appdb.{tbl_name};")
        con.execute(f"CREATE TABLE appdb.{tbl_name} AS {q};")
        if tbl_name == "agg_kpi_global":
            summaries[tbl_name] = con.execute(f"SELECT * FROM appdb.{tbl_name}").df().to_dict(orient="records")[0]

    con.execute("DETACH appdb;")
    (DATA_DIR / "sql_analytics_summary.json").write_text(
        json.dumps(summaries, indent=2, default=str), encoding="utf-8"
    )
    print("[Stage 2] Agregat SQL tersimpan ke appdb & sql_analytics_summary.json.")
    return summaries


def train_torch_mlp(
    x_cat_tr: np.ndarray,
    x_num_tr: np.ndarray,
    y_tr: np.ndarray,
    x_cat_va: np.ndarray,
    x_num_va: np.ndarray,
    y_va: np.ndarray,
    cards: List[int],
    task: str,
    epochs: int = 5,
    batch_size: int = 16384,
) -> tuple[TabularMLP, np.ndarray, List[Dict[str, float]]]:
    """Melatih PyTorch Tabular MLP pada seluruh baris train split menggunakan mini-batch efisien."""
    model = TabularMLP(cards, x_num_tr.shape[1], task=task)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.BCEWithLogitsLoss() if task == "classification" else nn.HuberLoss(delta=5.0)

    n_train = len(y_tr)
    rng = np.random.default_rng(42)
    history = []

    for ep in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        perm = rng.permutation(n_train)
        running_loss = 0.0
        n_batches = 0

        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            bc = torch.from_numpy(x_cat_tr[idx])
            bn = torch.from_numpy(x_num_tr[idx])
            by = torch.from_numpy(y_tr[idx])

            optimizer.zero_grad(set_to_none=True)
            out = model(bc, bn)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        avg_loss = running_loss / max(1, n_batches)
        history.append({"epoch": ep, "train_loss": round(avg_loss, 5), "sec": round(time.time() - t_ep, 1)})
        print(f"    [PyTorch {task}] Epoch {ep}/{epochs} | loss={avg_loss:.5f} | {history[-1]['sec']}s")

    # Evaluasi pada seluruh test set secara mini-batch
    model.eval()
    preds = np.zeros(len(y_va), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(y_va), batch_size * 2):
            end = min(len(y_va), start + batch_size * 2)
            bc = torch.from_numpy(x_cat_va[start:end])
            bn = torch.from_numpy(x_num_va[start:end])
            out = model(bc, bn)
            if task == "classification":
                out = torch.sigmoid(out)
            preds[start:end] = out.numpy()

    return model, preds, history


def run_ml_dl(con: duckdb.DuckDBPyConnection) -> None:
    t0 = time.time()
    print("[Stage 2] Memuat matriks fitur penuh (100% dataset tanpa sampling) ke NumPy float32...")

    # Top 15 countries untuk encoding kategori yang stabil
    top_countries = [
        r[0]
        for r in con.execute(
            "SELECT country_primary FROM products_enriched GROUP BY 1 ORDER BY COUNT(*) DESC LIMIT 15"
        ).fetchall()
    ]
    top_countries_sql = ", ".join(f"'{c.replace(chr(39), '')}'" for c in top_countries)

    # Ambil daftar unik untuk setiap kolom kategorikal
    cat_maps: Dict[str, Dict[str, int]] = {}
    for col in CAT_COLS:
        if col == "country_top":
            vals = top_countries + ["other"]
        else:
            vals = [r[0] for r in con.execute(f"SELECT DISTINCT {col} FROM products_enriched ORDER BY 1").fetchall()]
        cat_maps[col] = {str(v): i for i, v in enumerate(vals)}

    # Bangun ekspresi CASE integer langsung di DuckDB agar ekstraksi 4M+ baris hemat RAM (~250 MB total!)
    def sql_encode(col_expr: str, cmap: Dict[str, int]) -> str:
        cases = " ".join(f"WHEN '{k.replace(chr(39), '')}' THEN {v}" for k, v in cmap.items())
        return f"CAST(CASE {col_expr} {cases} ELSE {len(cmap)} END AS SMALLINT)"

    c_exprs = [
        f"{sql_encode('shelf_life_class', cat_maps['shelf_life_class'])} AS c0",
        f"{sql_encode('packaging_tier', cat_maps['packaging_tier'])} AS c1",
        f"{sql_encode('storage_conditions', cat_maps['storage_conditions'])} AS c2",
        f"{sql_encode('nutriscore_grade', cat_maps['nutriscore_grade'])} AS c3",
        f"{sql_encode('ecoscore_grade', cat_maps['ecoscore_grade'])} AS c4",
        f"{sql_encode(f'CASE WHEN country_primary IN ({top_countries_sql}) THEN country_primary ELSE \'other\' END', cat_maps['country_top'])} AS c5",
    ]

    query = f"""
    SELECT
        {', '.join(c_exprs)},
        CAST(additives_n AS FLOAT) AS additives_n,
        CAST(days_to_expire AS FLOAT) AS days_to_expire,
        CAST(storage_temp_c AS FLOAT) AS storage_temp_c,
        CAST(humidity_pct AS FLOAT) AS humidity_pct,
        CAST(temp_deviation_c AS FLOAT) AS temp_deviation_c,
        CAST(current_stock AS FLOAT) AS current_stock,
        CAST(daily_sales_velocity AS FLOAT) AS daily_sales_velocity,
        CAST(unit_cost AS FLOAT) AS unit_cost,
        CAST(current_stock / GREATEST(daily_sales_velocity, 0.1) AS FLOAT) AS stock_to_velocity_days,
        CAST(waste_risk_flag AS TINYINT) AS y_clf,
        CAST(actual_remaining_shelf_life AS FLOAT) AS y_reg,
        CAST(CASE WHEN abs(hash(COALESCE(code, '') || '_split42')) % 10 < 8 THEN 1 ELSE 0 END AS TINYINT) AS is_train
    FROM products_enriched
    """

    tbl = con.execute(query).fetchnumpy()
    n_total = len(tbl["y_clf"])
    is_train = tbl["is_train"] == 1
    is_test = ~is_train
    n_train = int(is_train.sum())
    n_test = int(is_test.sum())
    print(f"[Stage 2] Total baris dimuat: {n_total:,} | Train (80%): {n_train:,} | Test (20%): {n_test:,}")

    x_cat_all = np.column_stack([tbl[f"c{i}"].astype(np.int64) for i in range(6)])
    x_num_clf_all = np.column_stack([tbl[c].astype(np.float32) for c in CLF_NUM_COLS])
    x_num_reg_all = x_num_clf_all[:, : len(REG_NUM_COLS)]
    y_clf_all = tbl["y_clf"].astype(np.float32)
    y_reg_all = tbl["y_reg"].astype(np.float32)
    del tbl
    gc.collect()

    # StandardScaler parameters hanya dihitung dari TRAIN split (anti-leakage!)
    clf_mean = x_num_clf_all[is_train].mean(axis=0).astype(np.float32)
    clf_std = np.maximum(x_num_clf_all[is_train].std(axis=0), 1e-6).astype(np.float32)
    reg_mean = clf_mean[: len(REG_NUM_COLS)]
    reg_std = clf_std[: len(REG_NUM_COLS)]

    prep = {
        "top_countries": top_countries,
        "cat_maps": cat_maps,
        "clf_features": CLF_FEATURES,
        "reg_features": REG_FEATURES,
        "clf_scaler": {"mean": clf_mean, "std": clf_std},
        "reg_scaler": {"mean": reg_mean, "std": reg_std},
    }
    joblib.dump(prep, MODELS_DIR / "preprocessor.joblib")

    cards = [len(cat_maps[c]) for c in CAT_COLS]
    results: Dict[str, Any] = {
        "dataset_rows_total": n_total,
        "train_rows": n_train,
        "test_rows": n_test,
        "anti_leakage_policy": (
            "Task A (Waste Risk Classification) menggunakan 15 fitur hulu observable dan TIDAK menggunakan "
            "actual_remaining_shelf_life maupun inventory_at_risk_usd. Task B (Dynamic Shelf-Life Regression) "
            "hanya menggunakan 11 fitur produk & lingkungan penyimpanan dan TIDAK menggunakan waste_risk_flag."
        ),
    }

    # =========================================================================
    # TASK A: WASTE RISK CLASSIFICATION (LightGBM + PyTorch MLP on 100% Train)
    # =========================================================================
    print("[Stage 2] Melatih Task A — LightGBM Waste Risk Classifier (100% train split)...")
    t_a = time.time()
    X_lgb_c_tr = np.hstack([x_cat_all[is_train].astype(np.float32), x_num_clf_all[is_train]])
    X_lgb_c_te = np.hstack([x_cat_all[is_test].astype(np.float32), x_num_clf_all[is_test]])
    y_c_tr = y_clf_all[is_train]
    y_c_te = y_clf_all[is_test]

    lgb_clf = lgb.LGBMClassifier(
        n_estimators=220,
        learning_rate=0.07,
        num_leaves=63,
        max_bin=127,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        min_child_samples=100,
        n_jobs=8,
        random_state=42,
        verbose=-1,
    )
    lgb_clf.fit(X_lgb_c_tr, y_c_tr, categorical_feature=list(range(len(CAT_COLS))))
    prob_lgb = lgb_clf.predict_proba(X_lgb_c_te)[:, 1]
    joblib.dump(lgb_clf, MODELS_DIR / "lgb_waste_clf.joblib")
    print(f"  -> LightGBM Classifier selesai ({time.time() - t_a:.1f}s)")

    # Exact TreeSHAP (pred_contrib=True) pada 25.000 sampel test
    rng = np.random.default_rng(42)
    shap_idx = rng.choice(n_test, size=min(25000, n_test), replace=False)
    shap_vals_c = lgb_clf.predict(X_lgb_c_te[shap_idx], pred_contrib=True)[:, :-1]
    shap_imp_c = [
        {"feature": CLF_FEATURES[i], "mean_abs_shap": round(float(np.mean(np.abs(shap_vals_c[:, i]))), 5)}
        for i in range(len(CLF_FEATURES))
    ]
    shap_imp_c.sort(key=lambda d: d["mean_abs_shap"], reverse=True)

    del X_lgb_c_tr, X_lgb_c_te
    gc.collect()

    print("[Stage 2] Melatih Task A — PyTorch Tabular MLP Classifier (100% train split)...")
    x_num_c_tr_s = (x_num_clf_all[is_train] - clf_mean) / clf_std
    x_num_c_te_s = (x_num_clf_all[is_test] - clf_mean) / clf_std
    torch_clf, prob_dl, hist_c = train_torch_mlp(
        x_cat_all[is_train], x_num_c_tr_s, y_c_tr,
        x_cat_all[is_test], x_num_c_te_s, y_c_te,
        cards=cards, task="classification", epochs=5, batch_size=16384
    )
    torch.save(torch_clf.state_dict(), MODELS_DIR / "torch_waste_clf.pt")
    del x_num_c_tr_s, x_num_c_te_s
    gc.collect()

    def eval_clf(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, Any]:
        y_pred = (y_prob >= 0.5).astype(np.int32)
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        step = max(1, len(fpr) // 60)
        return {
            "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 5),
            "pr_auc": round(float(average_precision_score(y_true, y_prob)), 5),
            "f1": round(float(f1_score(y_true, y_pred)), 5),
            "precision": round(float(precision_score(y_true, y_pred)), 5),
            "recall": round(float(recall_score(y_true, y_pred)), 5),
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 5),
            "log_loss": round(float(log_loss(y_true, np.clip(y_prob, 1e-6, 1 - 1e-6))), 5),
            "roc_curve_sample": {
                "fpr": [round(float(x), 4) for x in fpr[::step]],
                "tpr": [round(float(x), 4) for x in tpr[::step]],
            },
        }

    results["classification"] = {
        "lightgbm": eval_clf(y_c_te, prob_lgb),
        "pytorch_mlp": eval_clf(y_c_te, prob_dl),
        "pytorch_history": hist_c,
        "shap_importance": shap_imp_c,
    }
    print("  [Metrics Task A] LightGBM AUC:", results["classification"]["lightgbm"]["roc_auc"],
          "F1:", results["classification"]["lightgbm"]["f1"],
          "| PyTorch MLP AUC:", results["classification"]["pytorch_mlp"]["roc_auc"],
          "F1:", results["classification"]["pytorch_mlp"]["f1"])

    # =========================================================================
    # TASK B: DYNAMIC SHELF-LIFE REGRESSION (LightGBM + PyTorch MLP on 100% Train)
    # =========================================================================
    print("[Stage 2] Melatih Task B — LightGBM Shelf-Life Regressor (100% train split)...")
    t_b = time.time()
    X_lgb_r_tr = np.hstack([x_cat_all[is_train].astype(np.float32), x_num_reg_all[is_train]])
    X_lgb_r_te = np.hstack([x_cat_all[is_test].astype(np.float32), x_num_reg_all[is_test]])
    y_r_tr = y_reg_all[is_train]
    y_r_te = y_reg_all[is_test]

    lgb_reg = lgb.LGBMRegressor(
        n_estimators=220,
        learning_rate=0.07,
        num_leaves=63,
        max_bin=127,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        min_child_samples=100,
        n_jobs=8,
        random_state=42,
        verbose=-1,
    )
    lgb_reg.fit(X_lgb_r_tr, y_r_tr, categorical_feature=list(range(len(CAT_COLS))))
    pred_lgb_r = np.maximum(0.0, lgb_reg.predict(X_lgb_r_te))
    joblib.dump(lgb_reg, MODELS_DIR / "lgb_shelflife_reg.joblib")
    print(f"  -> LightGBM Regressor selesai ({time.time() - t_b:.1f}s)")

    # Exact TreeSHAP untuk regresi
    shap_vals_r = lgb_reg.predict(X_lgb_r_te[shap_idx], pred_contrib=True)[:, :-1]
    shap_imp_r = [
        {"feature": REG_FEATURES[i], "mean_abs_shap": round(float(np.mean(np.abs(shap_vals_r[:, i]))), 5)}
        for i in range(len(REG_FEATURES))
    ]
    shap_imp_r.sort(key=lambda d: d["mean_abs_shap"], reverse=True)

    del X_lgb_r_tr, X_lgb_r_te
    gc.collect()

    print("[Stage 2] Melatih Task B — PyTorch Tabular MLP Regressor (100% train split)...")
    x_num_r_tr_s = (x_num_reg_all[is_train] - reg_mean) / reg_std
    x_num_r_te_s = (x_num_reg_all[is_test] - reg_mean) / reg_std
    torch_reg, pred_dl_r, hist_r = train_torch_mlp(
        x_cat_all[is_train], x_num_r_tr_s, y_r_tr,
        x_cat_all[is_test], x_num_r_te_s, y_r_te,
        cards=cards, task="regression", epochs=5, batch_size=16384
    )
    torch.save(torch_reg.state_dict(), MODELS_DIR / "torch_shelflife_reg.pt")

    def eval_reg(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
        return {
            "mae_days": round(float(mean_absolute_error(y_true, y_pred)), 4),
            "rmse_days": round(float(root_mean_squared_error(y_true, y_pred)), 4),
            "r2": round(float(r2_score(y_true, y_pred)), 5),
            "median_ae_days": round(float(median_absolute_error(y_true, y_pred)), 4),
        }

    results["regression"] = {
        "lightgbm": eval_reg(y_r_te, pred_lgb_r),
        "pytorch_mlp": eval_reg(y_r_te, pred_dl_r),
        "pytorch_history": hist_r,
        "shap_importance": shap_imp_r,
    }
    results["elapsed_seconds"] = round(time.time() - t0, 1)

    (MODELS_DIR / "metrics_and_shap.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("  [Metrics Task B] LightGBM MAE:", results["regression"]["lightgbm"]["mae_days"],
          "R2:", results["regression"]["lightgbm"]["r2"],
          "| PyTorch MLP MAE:", results["regression"]["pytorch_mlp"]["mae_days"],
          "R2:", results["regression"]["pytorch_mlp"]["r2"])
    print(f"[Stage 2] SELESAI total dalam {results['elapsed_seconds']}s.")


def main() -> None:
    os.makedirs("/tmp/duckdb_tmp", exist_ok=True)
    con = duckdb.connect(str(FULL_DB), read_only=False)
    con.execute("SET memory_limit='8GB';")
    con.execute("SET temp_directory='/tmp/duckdb_tmp';")
    con.execute("SET threads=6;")
    run_sql_analytics(con)
    run_ml_dl(con)
    con.close()


if __name__ == "__main__":
    main()
