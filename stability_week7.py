import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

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
raw_df["year_month"] = raw_df["order_purchase_timestamp"].dt.to_period("M").astype(str)

cut = raw_df["order_purchase_timestamp"].quantile(0.8)
te = raw_df[raw_df["order_purchase_timestamp"] >= cut].copy().reset_index(drop=True)

model = joblib.load("models/late_model_v2_optuna.joblib")
te["prob_late"] = model.predict_proba(te[FEATURES])[:, 1]
te["y_true"] = te["late"].astype(int)


def eval_group(df_grp):
    n = len(df_grp)
    prev = df_grp["y_true"].mean()
    if df_grp["y_true"].nunique() < 2:
        return pd.Series(
            {"n_orders": n, "prevalence": prev, "pr_auc": np.nan, "roc_auc": np.nan, "lift": np.nan}
        )
    pr = average_precision_score(df_grp["y_true"], df_grp["prob_late"])
    roc = roc_auc_score(df_grp["y_true"], df_grp["prob_late"])
    return pd.Series(
        {
            "n_orders": int(n),
            "prevalence": round(prev, 4),
            "pr_auc": round(pr, 4),
            "roc_auc": round(roc, 4),
            "lift": round(pr / prev, 2) if prev > 0 else np.nan,
        }
    )


print("=== Estabilidad por Mes en Test ===")
by_month = te.groupby("year_month").apply(eval_group, include_groups=False)
print(by_month.to_string())

print("\n=== Estabilidad por Top 8 Estados de Cliente en Test ===")
top_states = te["customer_state"].value_counts().head(8).index
by_state = (
    te[te["customer_state"].isin(top_states)]
    .groupby("customer_state")
    .apply(eval_group, include_groups=False)
)
print(by_state.sort_values("n_orders", ascending=False).to_string())
