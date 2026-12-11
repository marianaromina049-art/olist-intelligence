import joblib
import mlflow
import mlflow.sklearn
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

ITER2_NUMS = ["is_weekend_purch", "purch_hour", "promised_per_100km"]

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


def add_iter2_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    ts = pd.to_datetime(out["order_purchase_timestamp"])
    out["order_purchase_timestamp"] = ts
    out = out.sort_values("order_purchase_timestamp").reset_index(drop=True)

    dist_100km_safe = (out["distance_km"] / 100.0) + 1.0
    out["is_weekend_purch"] = (out["purch_dow"] >= 5).astype(int)
    out["purch_hour"] = ts.dt.hour.astype(int)
    out["promised_per_100km"] = out["promised_days"] / dist_100km_safe
    return out


def main() -> None:
    raw_df = pd.read_parquet("data/processed/late_dataset.parquet")
    df = add_iter2_features(raw_df)

    cut = df["order_purchase_timestamp"].quantile(0.8)
    tr = df[df["order_purchase_timestamp"] < cut].copy()
    te = df[df["order_purchase_timestamp"] >= cut].copy()

    nums = BASE_NUMS + ITER2_NUMS
    cols = BASE_CATS + nums
    y_tr = tr["late"].astype(int)
    y_te = te["late"].astype(int)

    pre = ColumnTransformer(
        transformers=[
            (
                "cats",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    encoded_missing_value=-2,
                ),
                BASE_CATS,
            ),
            ("nums", "passthrough", nums),
        ],
        remainder="drop",
    )

    pipe = Pipeline(
        [
            ("prep", pre),
            ("model", LGBMClassifier(**LGBM_PARAMS)),
        ]
    )

    pipe.fit(tr[cols], y_tr)
    probs = pipe.predict_proba(te[cols])[:, 1]

    roc_auc = float(roc_auc_score(y_te, probs))
    pr_auc = float(average_precision_score(y_te, probs))
    prevalence = float(y_te.mean())
    lift = pr_auc / prevalence

    joblib.dump(pipe, "models/late_model_iter2.joblib")

    mlflow.set_experiment("late-delivery")
    with mlflow.start_run(run_name="lgbm_v2_time_prom"):
        mlflow.log_params(
            {
                "feature_set": "base_plus_iter2_time_prom",
                "n_cats": len(BASE_CATS),
                "n_nums": len(nums),
                "n_total_features": len(cols),
                "added_features": ",".join(ITER2_NUMS),
                **{k: v for k, v in LGBM_PARAMS.items() if k != "verbose"},
            }
        )
        mlflow.log_metrics(
            {
                "roc_auc": roc_auc,
                "pr_auc": pr_auc,
                "prevalence": prevalence,
                "lift_vs_prevalence": lift,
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

    print(
        {
            "run_name": "lgbm_v2_time_prom",
            "n_total_features": len(cols),
            "roc_auc": round(roc_auc, 6),
            "pr_auc": round(pr_auc, 6),
            "prevalence": round(prevalence, 6),
            "lift_vs_prevalence": round(lift, 4),
        }
    )


if __name__ == "__main__":
    main()
