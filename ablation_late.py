import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

BASE_CATS = ["customer_state", "seller_state", "category"]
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

LGBM_PARAMS = dict(
    n_estimators=600,
    learning_rate=0.03,
    num_leaves=31,
    min_child_samples=40,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=42,
    n_jobs=-1,
    verbose=-1,
)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    ts = pd.to_datetime(out["order_purchase_timestamp"])
    out["order_purchase_timestamp"] = ts
    out = out.sort_values("order_purchase_timestamp").reset_index(drop=True)

    n_items_safe = out["n_items"].clip(lower=1)
    weight_kg_safe = (out["weight_g"] / 1000.0).clip(lower=0.05)
    dist_100km_safe = (out["distance_km"] / 100.0) + 1.0
    prev_orders_safe = out["seller_prev_orders"].clip(lower=1)

    # Iteración 1: +3 features de carga y costo unitario
    out["avg_item_price"] = out["price"] / n_items_safe
    out["avg_item_weight_g"] = out["weight_g"] / n_items_safe
    out["freight_per_kg"] = out["freight_value"] / weight_kg_safe

    # Iteración 2: +3 features temporales y relación promesa/distancia
    out["is_weekend_purch"] = (out["purch_dow"] >= 5).astype(int)
    out["purch_hour"] = ts.dt.hour.astype(int)
    out["promised_per_100km"] = out["promised_days"] / dist_100km_safe

    # Iteración 3: +3 features de historial acumulado del vendedor
    prev_late_rate = np.where(
        out["seller_prev_orders"] > 0,
        out["seller_prev_late"] / prev_orders_safe,
        0.0,
    )
    out["seller_prev_late_rate"] = prev_late_rate
    out["seller_high_volume"] = (out["seller_prev_orders"] >= 20).astype(int)
    out["seller_recent_risk"] = out["seller_prev_late_rate"] * out["distance_km"]

    return out


def make_pipe(cats: list[str], nums: list[str]) -> Pipeline:
    pre = ColumnTransformer(
        transformers=[
            (
                "cats",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    encoded_missing_value=-2,
                ),
                cats,
            ),
            ("nums", "passthrough", nums),
        ],
        remainder="drop",
    )
    return Pipeline(
        [
            ("prep", pre),
            ("model", LGBMClassifier(**LGBM_PARAMS)),
        ]
    )


def main() -> None:
    raw_df = pd.read_parquet("data/processed/late_dataset.parquet")
    df = build_features(raw_df)

    cut = df["order_purchase_timestamp"].quantile(0.8)
    tr = df[df["order_purchase_timestamp"] < cut].copy()
    te = df[df["order_purchase_timestamp"] >= cut].copy()

    y_tr = tr["late"].astype(int)
    y_te = te["late"].astype(int)
    prevalence = float(y_te.mean())

    iter_1_feats = ["avg_item_price", "avg_item_weight_g", "freight_per_kg"]
    iter_2_feats = ["is_weekend_purch", "purch_hour", "promised_per_100km"]
    iter_3_feats = [
        "seller_prev_late_rate",
        "seller_high_volume",
        "seller_recent_risk",
    ]

    steps = [
        ("ablation_0_base_13num", BASE_NUMS, []),
        ("ablation_1_plus_3load", BASE_NUMS + iter_1_feats, iter_1_feats),
        (
            "ablation_2_plus_6time_prom",
            BASE_NUMS + iter_1_feats + iter_2_feats,
            iter_2_feats,
        ),
        (
            "ablation_3_plus_9seller_hist",
            BASE_NUMS + iter_1_feats + iter_2_feats + iter_3_feats,
            iter_3_feats,
        ),
    ]

    mlflow.set_experiment("late-delivery")
    results = []
    prev_pr_auc = None
    prev_roc_auc = None

    for run_name, nums, added_feats in steps:
        cols = BASE_CATS + nums
        pipe = make_pipe(BASE_CATS, nums)
        pipe.fit(tr[cols], y_tr)
        probs = pipe.predict_proba(te[cols])[:, 1]

        roc_auc = float(roc_auc_score(y_te, probs))
        pr_auc = float(average_precision_score(y_te, probs))
        lift = pr_auc / prevalence

        delta_pr = 0.0 if prev_pr_auc is None else (pr_auc - prev_pr_auc)
        delta_roc = 0.0 if prev_roc_auc is None else (roc_auc - prev_roc_auc)

        with mlflow.start_run(run_name=run_name):
            mlflow.log_params(
                {
                    "ablation_step": run_name,
                    "n_cats": len(BASE_CATS),
                    "n_nums": len(nums),
                    "n_total_features": len(cols),
                    "added_features": ",".join(added_feats) if added_feats else "none",
                    **{k: v for k, v in LGBM_PARAMS.items() if k != "verbose"},
                }
            )
            mlflow.log_metrics(
                {
                    "roc_auc": roc_auc,
                    "pr_auc": pr_auc,
                    "prevalence": prevalence,
                    "lift_vs_prevalence": lift,
                    "delta_pr_auc_vs_prev": delta_pr,
                    "delta_roc_auc_vs_prev": delta_roc,
                }
            )
            mlflow.sklearn.log_model(
                pipe,
                name="model",
                skops_trusted_types=[
                    "numpy.dtype",
                    "collections.OrderedDict",
                    "lightgbm.basic.Booster",
                    "lightgbm.sklearn.LGBMClassifier",
                ],
            )

        results.append(
            {
                "run": run_name,
                "n_feats": len(cols),
                "roc_auc": round(roc_auc, 6),
                "pr_auc": round(pr_auc, 6),
                "delta_pr": round(delta_pr, 6),
                "lift": round(lift, 4),
            }
        )
        prev_pr_auc = pr_auc
        prev_roc_auc = roc_auc

    summary = pd.DataFrame(results)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
