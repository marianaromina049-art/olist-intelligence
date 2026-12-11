from __future__ import annotations

from pathlib import Path

import joblib
import lightgbm as lgb
import mlflow
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

CATS = ["customer_state", "seller_state", "category"]
NUMS = [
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
FEATURES = CATS + NUMS


def make_pipe(**params: object) -> Pipeline:
    """Crea un Pipeline con ColumnTransformer (categóricas + numéricas) y LightGBM."""
    pre = ColumnTransformer(
        transformers=[
            (
                "cat",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
                CATS,
            ),
        ],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
    clf = lgb.LGBMClassifier(
        random_state=42,
        n_jobs=-1,
        verbose=-1,
        **params,
    )
    return Pipeline([("pre", pre), ("clf", clf)])


def main() -> None:
    df = pd.read_parquet("data/processed/late_dataset.parquet").sort_values(
        "order_purchase_timestamp"
    )
    cut = df["order_purchase_timestamp"].quantile(0.8)
    tr = df[df["order_purchase_timestamp"] < cut].copy()
    te = df[df["order_purchase_timestamp"] >= cut].copy()

    params: dict[str, int | float] = {
        "n_estimators": 600,
        "learning_rate": 0.03,
        "num_leaves": 31,
        "min_child_samples": 40,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
    }

    mlflow.set_experiment("late-delivery")
    with mlflow.start_run(run_name="lgbm_v1"):
        pipe = make_pipe(**params)
        pipe.fit(tr[FEATURES], tr["late"])

        probs = pipe.predict_proba(te[FEATURES])[:, 1]
        metrics = {
            "roc_auc": float(roc_auc_score(te["late"], probs)),
            "pr_auc": float(average_precision_score(te["late"], probs)),
            "prevalence": float(te["late"].mean()),
        }

        mlflow.log_params(params)
        mlflow.log_metrics(metrics)

        Path("models").mkdir(parents=True, exist_ok=True)
        model_path = Path("models/late_model.joblib")
        joblib.dump(pipe, model_path)
        mlflow.log_artifact(str(model_path))

        print({k: round(v, 4) for k, v in metrics.items()})


if __name__ == "__main__":
    main()
