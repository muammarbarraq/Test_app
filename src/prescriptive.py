"""
Mesin Rekomendasi Aksi Otomatis (Prescriptive AI):
- Dynamic Markdown Pricing (persentase diskon dinamis berbasis risiko kedaluwarsa & sisa hari)
- Redistribusi Stok Antar-Gudang berbasis FEFO (First Expired, First Out)
- Estimasi penyelamatan nilai inventaris (Inventory Value Salvaged)
"""
from __future__ import annotations

from typing import Dict, Any
import pandas as pd
import numpy as np


def recommend_action(
    days_to_expire: float,
    waste_risk_prob: float,
    current_stock: float,
    daily_sales_velocity: float,
    unit_cost: float,
    shelf_life_class: str = "other",
) -> Dict[str, Any]:
    """Menghitung rekomendasi diskon dinamis, redistribusi, dan proyeksi nilai terselamatkan."""
    days_left = max(0.0, float(days_to_expire))
    prob = float(np.clip(waste_risk_prob, 0.0, 1.0))
    stock = max(0.0, float(current_stock))
    vel = max(0.01, float(daily_sales_velocity))
    cost = max(0.0, float(unit_cost))

    days_of_supply = stock / vel
    expected_unsold = max(0.0, stock - vel * days_left)
    value_at_risk = expected_unsold * cost

    if days_left <= 0:
        markdown_pct = 0
        priority = "KADALUWARSA"
        action = "Karantina & Tarik dari Rak (Disposal / Biogas / Pakan Ternak sesuai SOP)"
        redistribute_units = 0
        uplift = 1.0
    elif days_left <= 2 or (prob >= 0.85 and days_left <= 5):
        markdown_pct = 50
        priority = "KRITIS (P1 - FEFO Segera)"
        action = "Flash Sale 50% + Donasi Food Bank jika tidak terserap dalam 24 jam"
        redistribute_units = int(round(expected_unsold * 0.4))
        uplift = 2.4
    elif days_left <= 7 or (prob >= 0.70 and days_left <= 14):
        markdown_pct = 35
        priority = "TINGGI (P2 - FEFO Prioritas)"
        action = "Diskon Dinamis 35% + Bundling Promo & Redistribusi ke Gerai High-Traffic"
        redistribute_units = int(round(expected_unsold * 0.35))
        uplift = 1.9
    elif prob >= 0.50 or days_of_supply > days_left * 1.25:
        markdown_pct = 20
        priority = "SEDANG (P3 - Pantau FEFO)"
        action = "Diskon Dinamis 20% + Tempatkan di Zona Display Depan (FEFO)"
        redistribute_units = int(round(expected_unsold * 0.25))
        uplift = 1.45
    elif prob >= 0.30:
        markdown_pct = 10
        priority = "WASPADA (P4)"
        action = "Promo Member 10% + Tunda Restock Otomatis"
        redistribute_units = 0
        uplift = 1.2
    else:
        markdown_pct = 0
        priority = "AMAN (Normal)"
        action = "Pertahankan Harga Normal & Rotasi FEFO Standar"
        redistribute_units = 0
        uplift = 1.0

    # Proyeksi tambahan unit terjual berkat diskon + redistribusi (estimasi elastisitas simulasi)
    projected_extra_sold = min(expected_unsold, vel * (uplift - 1.0) * days_left + redistribute_units * 0.6)
    recovery_rate = (1.0 - markdown_pct / 100.0) if markdown_pct > 0 else 1.0
    estimated_salvaged_value = projected_extra_sold * cost * recovery_rate

    return {
        "priority": priority,
        "markdown_pct": markdown_pct,
        "action": action,
        "redistribute_units": redistribute_units,
        "days_of_supply": round(days_of_supply, 1),
        "expected_unsold_units": int(round(expected_unsold)),
        "value_at_risk_usd": round(value_at_risk, 2),
        "estimated_salvaged_usd": round(estimated_salvaged_value, 2),
    }


def apply_prescriptive_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Menerapkan rekomendasi preskriptif secara vektor/baris ke DataFrame batch."""
    rows = []
    for _, r in df.iterrows():
        rec = recommend_action(
            days_to_expire=r.get("days_to_expire", 0),
            waste_risk_prob=r.get("waste_risk_prob", 0.5),
            current_stock=r.get("current_stock", 0),
            daily_sales_velocity=r.get("daily_sales_velocity", 1.0),
            unit_cost=r.get("unit_cost", 1.0),
            shelf_life_class=str(r.get("shelf_life_class", "other")),
        )
        rows.append(rec)
    rec_df = pd.DataFrame(rows, index=df.index)
    return pd.concat([df, rec_df], axis=1)
