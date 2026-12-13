import joblib
import pandas as pd

CATS = ["customer_state", "seller_state", "category"]
BASE_NUMS = [
    "price",
    "freight_value",
    "n_items",
    "weight_g",
    "volume_cm3",
    "freight_ratio",
    "promised_days",
    "distance_km",
    "same_state",
    "purch_month",
    "purch_dow",
    "seller_prev_late",
    "seller_prev_orders",
]
ITER2_NUMS = ["is_weekend_purch", "purch_hour", "promised_per_100km"]
FEATURES = CATS + BASE_NUMS + ITER2_NUMS

raw_df = pd.read_parquet("data/processed/late_dataset.parquet").copy()
ts = pd.to_datetime(raw_df["order_purchase_timestamp"])
raw_df["order_purchase_timestamp"] = ts
raw_df = raw_df.sort_values("order_purchase_timestamp").reset_index(drop=True)

dist_100km_safe = (raw_df["distance_km"] / 100.0) + 1.0
raw_df["is_weekend_purch"] = (raw_df["purch_dow"] >= 5).astype(int)
raw_df["purch_hour"] = ts.dt.hour.astype(int)
raw_df["promised_per_100km"] = raw_df["promised_days"] / dist_100km_safe

cut = raw_df["order_purchase_timestamp"].quantile(0.8)
te = raw_df[raw_df["order_purchase_timestamp"] >= cut].copy().reset_index(drop=True)

model = joblib.load("models/late_model_v2_optuna.joblib")
te["prob_late"] = model.predict_proba(te[FEATURES])[:, 1]
te["y_true"] = te["late"].astype(int)

# Falsos negativos a umbral 0.15 (pedidos que SÍ llegaron tarde pero recibieron prob < 0.15)
fn = te[(te["y_true"] == 1) & (te["prob_late"] < 0.15)].copy()
fn = fn.sort_values("prob_late", ascending=True)

tp = te[(te["y_true"] == 1) & (te["prob_late"] >= 0.15)]
all_late = te[te["y_true"] == 1]

print(
    f"Total pedidos tarde en test: {len(all_late)} | FN (<0.15): {len(fn)} | TP (>=0.15): {len(tp)}"
)

cols_summary = [
    c
    for c in [
        "promised_days",
        "distance_km",
        "freight_ratio",
        "seller_prev_late",
        "seller_prev_orders",
        "promised_per_100km",
        "prob_late",
    ]
    if c in te.columns
]

print("\nPromedio en Falsos Negativos graves (prob < 0.15):")
print(fn[cols_summary].mean(numeric_only=True).round(3))

print("\nPromedio en Verdaderos Positivos (prob >= 0.15):")
print(tp[cols_summary].mean(numeric_only=True).round(3))

if "customer_state" in te.columns:
    print("\nTop 5 estados de cliente en FN:")
    print(fn["customer_state"].value_counts().head(5))

if "category" in te.columns:
    print("\nTop 5 categorías en FN:")
    print(fn["category"].value_counts().head(5))

print("\nTop 10 falsos negativos con menor probabilidad predicha:")
show_cols = [
    c
    for c in [
        "order_id",
        "customer_state",
        "seller_state",
        "category",
        "promised_days",
        "distance_km",
        "seller_prev_orders",
        "prob_late",
    ]
    if c in te.columns
]
print(fn[show_cols].head(10).to_string(index=False))
