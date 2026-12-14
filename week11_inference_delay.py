from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

base_dir = Path("/home/mariana/olist-intelligence/data/raw")

orders = pd.read_csv(
    base_dir / "olist_orders_dataset.csv",
    parse_dates=["order_delivered_customer_date", "order_estimated_delivery_date"],
)
reviews = pd.read_csv(base_dir / "olist_order_reviews_dataset.csv")
customers = pd.read_csv(base_dir / "olist_customers_dataset.csv")
items = pd.read_csv(base_dir / "olist_order_items_dataset.csv")

items_agg = items.groupby("order_id", as_index=False).agg(
    price=("price", "sum"),
    freight_value=("freight_value", "sum"),
)

orders_clean = orders[
    (orders["order_status"] == "delivered")
    & orders["order_delivered_customer_date"].notna()
    & orders["order_estimated_delivery_date"].notna()
].copy()
orders_clean["late"] = (
    orders_clean["order_delivered_customer_date"] > orders_clean["order_estimated_delivery_date"]
).astype(int)

df_rev = (
    reviews[["order_id", "review_score"]]
    .dropna(subset=["review_score"])
    .groupby("order_id", as_index=False)["review_score"]
    .mean()
    .merge(orders_clean[["order_id", "customer_id", "late"]], on="order_id", how="inner")
    .merge(customers[["customer_id", "customer_state"]], on="customer_id", how="left")
    .merge(items_agg, on="order_id", how="inner")
    .dropna(subset=["late", "review_score", "price", "freight_value", "customer_state"])
)
df_rev["price"] = df_rev["price"].clip(lower=0)
df_rev["freight_value"] = df_rev["freight_value"].clip(lower=0)

a = df_rev.loc[df_rev["late"] == 1, "review_score"].to_numpy()
b = df_rev.loc[df_rev["late"] == 0, "review_score"].to_numpy()

u_stat, p_val = stats.mannwhitneyu(a, b, alternative="less")
print(f"Media tarde: {a.mean():.2f} | a tiempo: {b.mean():.2f}")
print(f"Mann-Whitney U (tarde < a tiempo): U={u_stat:.1f}, p={p_val:.4e}")

rng = np.random.default_rng(42)
diffs = np.array(
    [
        rng.choice(a, size=len(a), replace=True).mean()
        - rng.choice(b, size=len(b), replace=True).mean()
        for _ in range(2000)
    ]
)
ic_low, ic_high = np.percentile(diffs, [2.5, 97.5])
print(f"Diferencia media (tarde - a tiempo): {a.mean() - b.mean():.3f}")
print(f"IC95% bootstrap de la diferencia: [{ic_low:.3f}, {ic_high:.3f}]")

model = smf.ols(
    "review_score ~ late + np.log1p(price) + np.log1p(freight_value) + C(customer_state)",
    data=df_rev,
).fit(cov_type="HC3")

late_coef = model.params["late"]
late_ci = model.conf_int().loc["late"].tolist()
print(
    f"Coeficiente OLS 'late' (HC3): {late_coef:.3f} | IC95%: [{late_ci[0]:.3f}, {late_ci[1]:.3f}]"
)
