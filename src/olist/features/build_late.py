from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.olist.data.audit import load_raw
from src.olist.data.clean import add_late_flag, parse_dates


def haversine(lat1: pd.Series, lon1: pd.Series, lat2: pd.Series, lon2: pd.Series) -> pd.Series:
    """Calcula la distancia en kilómetros entre dos coordenadas geográficas."""
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dl = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def build_dataset(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Construye la tabla de features por pedido sin fuga de datos futura."""
    o = add_late_flag(parse_dates(raw["orders"]))
    o["promised_days"] = (
        o["order_estimated_delivery_date"] - o["order_purchase_timestamp"]
    ).dt.total_seconds() / 86400
    o["purch_month"] = o["order_purchase_timestamp"].dt.month
    o["purch_dow"] = o["order_purchase_timestamp"].dt.dayofweek
    o["purch_hour"] = o["order_purchase_timestamp"].dt.hour

    # Artículos agregados por pedido (granularidad: 1 fila = 1 pedido)
    it = raw["items"].merge(raw["products"], on="product_id", how="left")
    it["volume_cm3"] = it["product_length_cm"] * it["product_height_cm"] * it["product_width_cm"]
    agg = (
        it.groupby("order_id")
        .agg(
            price=("price", "sum"),
            freight_value=("freight_value", "sum"),
            n_items=("order_item_id", "count"),
            n_sellers=("seller_id", "nunique"),
            seller_id=("seller_id", "first"),
            weight_g=("product_weight_g", "sum"),
            volume_cm3=("volume_cm3", "sum"),
            category=("product_category_name", "first"),
        )
        .reset_index()
    )
    agg["freight_ratio"] = agg["freight_value"] / agg["price"].clip(lower=1)

    # Geolocalización: promedio por prefijo de código postal
    g = (
        raw["geo"]
        .groupby("geolocation_zip_code_prefix")[["geolocation_lat", "geolocation_lng"]]
        .mean()
    )
    cust = raw["customers"].merge(
        g, left_on="customer_zip_code_prefix", right_index=True, how="left"
    )
    cust = cust.rename(columns={"geolocation_lat": "c_lat", "geolocation_lng": "c_lng"})
    sell = raw["sellers"].merge(g, left_on="seller_zip_code_prefix", right_index=True, how="left")
    sell = sell.rename(columns={"geolocation_lat": "s_lat", "geolocation_lng": "s_lng"})

    df = (
        o.merge(agg, on="order_id")
        .merge(
            cust[["customer_id", "customer_state", "c_lat", "c_lng"]],
            on="customer_id",
            how="left",
        )
        .merge(
            sell[["seller_id", "seller_state", "s_lat", "s_lng"]],
            on="seller_id",
            how="left",
        )
    )
    df["distance_km"] = haversine(df["c_lat"], df["c_lng"], df["s_lat"], df["s_lng"])
    df["same_state"] = (df["customer_state"] == df["seller_state"]).astype(int)

    # Historial previo del vendedor (sin incluir el pedido actual)
    df = df.sort_values("order_purchase_timestamp").reset_index(drop=True)
    df["seller_prev_late"] = df.groupby("seller_id")["late"].transform(
        lambda s: s.shift().expanding().mean()
    )
    df["seller_prev_orders"] = df.groupby("seller_id").cumcount()
    return df


if __name__ == "__main__":
    ds = build_dataset(load_raw())
    out_path = Path("data/processed/late_dataset.parquet")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_parquet(out_path, index=False)
    print(ds.shape, "| tasa de retraso:", round(ds["late"].mean() * 100, 2), "%")
