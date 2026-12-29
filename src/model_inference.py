"""
Modul Bersama: Arsitektur PyTorch Tabular MLP & Pipeline Preprocessing / Inferensi
Digunakan oleh skrip pelatihan (stage2_analytics_and_ml.py) maupun aplikasi Streamlit (app.py).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd

_TORCH = None
_NN = None
_TABULAR_MLP_CLS = None


def _load_torch():
    """Impor PyTorch hanya saat inferensi/pelatihan benar-benar dibutuhkan."""
    global _TORCH, _NN
    if _TORCH is None:
        import torch
        import torch.nn as nn

        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except Exception:
            pass
        _TORCH = torch
        _NN = nn
    return _TORCH, _NN

CAT_COLS = [
    "shelf_life_class",
    "packaging_tier",
    "storage_conditions",
    "nutriscore_grade",
    "ecoscore_grade",
    "country_top",
]

REG_NUM_COLS = [
    "additives_n",
    "days_to_expire",
    "storage_temp_c",
    "humidity_pct",
    "temp_deviation_c",
]

CLF_NUM_COLS = REG_NUM_COLS + [
    "current_stock",
    "daily_sales_velocity",
    "unit_cost",
    "stock_to_velocity_days",
]

CLF_FEATURES = CAT_COLS + CLF_NUM_COLS
REG_FEATURES = CAT_COLS + REG_NUM_COLS

IDEAL_TEMP_MAP = {
    "frozen": -18.0,
    "fresh_meat_seafood": 2.0,
    "dairy": 4.0,
    "fresh_produce": 6.0,
    "bakery": 20.0,
    "beverages": 21.0,
    "snacks_confectionery": 21.0,
    "canned_dry": 21.0,
    "other_packaged": 21.0,
}


def _tabular_mlp_cls():
    """Bangun kelas TabularMLP setelah PyTorch tersedia (kompatibel dengan impor lama)."""
    global _TABULAR_MLP_CLS
    if _TABULAR_MLP_CLS is None:
        torch, nn = _load_torch()

        class TabularMLP(nn.Module):
            """Deep Learning Tabular MLP dengan Entity Embeddings, BatchNorm, dan Dropout."""

            def __init__(self, cat_cardinalities: List[int], num_features: int, task: str = "classification"):
                super().__init__()
                self.task = task
                self.embeddings = nn.ModuleList([
                    nn.Embedding(card + 1, min(8, max(3, (card + 1) // 2)))
                    for card in cat_cardinalities
                ])
                emb_dim = sum(e.embedding_dim for e in self.embeddings)
                in_dim = emb_dim + num_features

                self.net = nn.Sequential(
                    nn.Linear(in_dim, 128),
                    nn.BatchNorm1d(128),
                    nn.ReLU(),
                    nn.Dropout(0.20),
                    nn.Linear(128, 64),
                    nn.BatchNorm1d(64),
                    nn.ReLU(),
                    nn.Dropout(0.15),
                    nn.Linear(64, 32),
                    nn.BatchNorm1d(32),
                    nn.ReLU(),
                    nn.Linear(32, 1),
                )

            def forward(self, x_cat, x_num):
                embs = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
                x = torch.cat(embs + [x_num], dim=1)
                out = self.net(x).squeeze(-1)
                if self.task == "regression":
                    return torch.relu(out)
                return out

        _TABULAR_MLP_CLS = TabularMLP
    return _TABULAR_MLP_CLS


def __getattr__(name: str):
    if name == "TabularMLP":
        return _tabular_mlp_cls()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def prepare_features_df(df: pd.DataFrame, prep: Dict[str, Any], task: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Menyiapkan matriks fitur untuk LightGBM (X_lgb) serta PyTorch (x_cat, x_num_scaled).
    Anti-leakage: task='classification' tidak pernah memakai actual_remaining_shelf_life;
    task='regression' hanya memakai atribut produk + lingkungan penyimpanan.
    """
    work = df.copy()
    if "country_top" not in work.columns:
        top_c = set(prep["top_countries"])
        c_col = work.get("country_primary", pd.Series(["en:unknown"] * len(work)))
        work["country_top"] = c_col.where(c_col.isin(top_c), "other")

    if "temp_deviation_c" not in work.columns:
        ideal = work["shelf_life_class"].map(IDEAL_TEMP_MAP).fillna(21.0)
        work["temp_deviation_c"] = work["storage_temp_c"].astype(float) - ideal

    if task == "classification" and "stock_to_velocity_days" not in work.columns:
        vel = np.maximum(work["daily_sales_velocity"].astype(float).values, 0.1)
        work["stock_to_velocity_days"] = work["current_stock"].astype(float).values / vel

    cat_maps = prep["cat_maps"]
    x_cat = np.zeros((len(work), len(CAT_COLS)), dtype=np.int64)
    for idx, col in enumerate(CAT_COLS):
        cmap = cat_maps[col]
        unk_id = len(cmap)
        vals = work[col].astype(str).fillna("unknown").map(cmap).fillna(unk_id).astype(np.int64).values
        x_cat[:, idx] = vals

    num_cols = CLF_NUM_COLS if task == "classification" else REG_NUM_COLS
    x_num = np.zeros((len(work), len(num_cols)), dtype=np.float32)
    for idx, col in enumerate(num_cols):
        x_num[:, idx] = pd.to_numeric(work[col], errors="coerce").fillna(0.0).values.astype(np.float32)

    scaler_key = "clf_scaler" if task == "classification" else "reg_scaler"
    mean = prep[scaler_key]["mean"]
    std = prep[scaler_key]["std"]
    x_num_scaled = (x_num - mean) / std

    X_lgb = np.hstack([x_cat.astype(np.float32), x_num])
    return X_lgb, x_cat, x_num_scaled


class ExpiryRiskPredictor:
    """Wrapper inferensi terpadu (LightGBM + PyTorch MLP) untuk aplikasi Streamlit."""

    def __init__(self, models_dir: str | Path):
        mdir = Path(models_dir)
        self.prep = joblib.load(mdir / "preprocessor.joblib")
        self.lgb_clf = joblib.load(mdir / "lgb_waste_clf.joblib")
        self.lgb_reg = joblib.load(mdir / "lgb_shelflife_reg.joblib")

        torch, _nn = _load_torch()
        TabularMLP = _tabular_mlp_cls()
        cards = [len(self.prep["cat_maps"][c]) for c in CAT_COLS]
        self.torch_clf = TabularMLP(cards, len(CLF_NUM_COLS), task="classification")
        self.torch_clf.load_state_dict(torch.load(mdir / "torch_waste_clf.pt", map_location="cpu", weights_only=True))
        self.torch_clf.eval()

        self.torch_reg = TabularMLP(cards, len(REG_NUM_COLS), task="regression")
        self.torch_reg.load_state_dict(torch.load(mdir / "torch_shelflife_reg.pt", map_location="cpu", weights_only=True))
        self.torch_reg.eval()

    def predict(self, df: pd.DataFrame, engine: str = "ensemble") -> pd.DataFrame:
        X_lgb_c, x_cat_c, x_num_c = prepare_features_df(df, self.prep, "classification")
        X_lgb_r, x_cat_r, x_num_r = prepare_features_df(df, self.prep, "regression")

        prob_lgb = self.lgb_clf.predict_proba(X_lgb_c)[:, 1]
        sl_lgb = np.maximum(0.0, self.lgb_reg.predict(X_lgb_r))

        torch, _nn = _load_torch()
        with torch.no_grad():
            logits = self.torch_clf(torch.from_numpy(x_cat_c), torch.from_numpy(x_num_c))
            prob_dl = torch.sigmoid(logits).numpy()
            sl_dl = self.torch_reg(torch.from_numpy(x_cat_r), torch.from_numpy(x_num_r)).numpy()

        if engine == "lightgbm":
            prob, sl = prob_lgb, sl_lgb
        elif engine == "pytorch":
            prob, sl = prob_dl, sl_dl
        else:
            prob = 0.6 * prob_lgb + 0.4 * prob_dl
            sl = 0.6 * sl_lgb + 0.4 * sl_dl

        out = df.copy()
        out["waste_risk_prob_lgb"] = np.round(prob_lgb, 4)
        out["waste_risk_prob_dl"] = np.round(prob_dl, 4)
        out["waste_risk_prob"] = np.round(prob, 4)
        out["pred_remaining_days_lgb"] = np.round(sl_lgb, 2)
        out["pred_remaining_days_dl"] = np.round(sl_dl, 2)
        out["pred_remaining_days"] = np.round(sl, 2)
        return out
