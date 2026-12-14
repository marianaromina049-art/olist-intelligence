from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

base_dir = Path("/home/mariana/olist-intelligence/data/raw")
orders = pd.read_csv(
    base_dir / "olist_orders_dataset.csv",
    parse_dates=["order_purchase_timestamp"],
)
customers = pd.read_csv(base_dir / "olist_customers_dataset.csv")
items = pd.read_csv(base_dir / "olist_order_items_dataset.csv")

order_value = (
    items.groupby("order_id", as_index=False)["price"].sum().rename(columns={"price": "value"})
)

df = (
    orders[orders["order_status"] == "delivered"]
    .merge(customers[["customer_id", "customer_unique_id"]], on="customer_id", how="inner")
    .merge(order_value, on="order_id", how="inner")
)

snap = df["order_purchase_timestamp"].max() + pd.Timedelta(days=1)

rfm = df.groupby("customer_unique_id", as_index=True).agg(
    recency=("order_purchase_timestamp", lambda s: (snap - s.max()).days),
    frequency=("order_id", "nunique"),
    monetary=("value", "sum"),
)

one_time_share = (rfm["frequency"] == 1).mean()
print(f"Clientes únicos evaluados: {len(rfm):,}")
print(f"Proporción de clientes de una sola compra: {one_time_share:.1%}")

rfm_log = pd.DataFrame(
    {
        "recency": np.log1p(rfm["recency"]),
        "frequency": np.log1p(rfm["frequency"]),
        "monetary": np.log1p(rfm["monetary"]),
    },
    index=rfm.index,
)
X = StandardScaler().fit_transform(rfm_log)

print("\n=== Silhouette score por k ===")
for k in range(2, 8):
    labels = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X)
    score = silhouette_score(X, labels, sample_size=10000, random_state=42)
    print(f"k={k}: silhouette={score:.3f}")

rfm["segment"] = KMeans(n_clusters=4, n_init=10, random_state=42).fit_predict(X)

print("\n=== Resumen por segmento (k=4) ===")
summary = rfm.groupby("segment").agg(
    recency_mean=("recency", "mean"),
    frequency_mean=("frequency", "mean"),
    monetary_mean=("monetary", "mean"),
    size=("recency", "count"),
)
summary["pct_customers"] = summary["size"] / len(rfm)
print(summary.round(2).to_string())
