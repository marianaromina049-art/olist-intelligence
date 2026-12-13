import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import optuna
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

optuna.logging.set_verbosity(optuna.logging.WARNING)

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
NUMS = BASE_NUMS + ITER2_NUMS
FEATURES = CATS + NUMS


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


def make_pipe(**lgbm_params) -> Pipeline:
    pre = ColumnTransformer(
        transformers=[
            (
                "cats",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    encoded_missing_value=-2,
                ),
                CATS,
            ),
            ("nums", "passthrough", NUMS),
        ],
        remainder="drop",
    )
    model = LGBMClassifier(
        random_state=42,
        n_jobs=4,
        verbose=-1,
        **lgbm_params,
    )
    return Pipeline(
        [
            ("prep", pre),
            ("model", model),
        ]
    )


def main() -> None:
    raw_df = pd.read_parquet("data/processed/late_dataset.parquet")
    df = add_iter2_features(raw_df)

    # Split cronológico 80/20: el test se reserva estrictamente hasta el final
    cut = df["order_purchase_timestamp"].quantile(0.8)
    tr = df[df["order_purchase_timestamp"] < cut].copy()
    te = df[df["order_purchase_timestamp"] >= cut].copy()

    X_tr = tr[FEATURES].reset_index(drop=True)
    y_tr = tr["late"].astype(int).reset_index(drop=True)
    X_te = te[FEATURES].reset_index(drop=True)
    y_te = te["late"].astype(int).reset_index(drop=True)

    tscv = TimeSeriesSplit(n_splits=4)

    def objective(trial: optuna.Trial) -> float:
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 150, 600),
            learning_rate=trial.suggest_float("learning_rate", 0.015, 0.1, log=True),
            num_leaves=trial.suggest_int("num_leaves", 15, 95),
            min_child_samples=trial.suggest_int("min_child_samples", 15, 100),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            subsample_freq=1,
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        )

        fold_scores = []
        for train_idx, val_idx in tscv.split(X_tr):
            pipe = make_pipe(**params)
            pipe.fit(X_tr.iloc[train_idx], y_tr.iloc[train_idx])
            probs_val = pipe.predict_proba(X_tr.iloc[val_idx])[:, 1]
            fold_scores.append(average_precision_score(y_tr.iloc[val_idx], probs_val))

        mean_pr_auc = float(np.mean(fold_scores))
        std_pr_auc = float(np.std(fold_scores))
        trial.set_user_attr("cv_pr_auc_std", std_pr_auc)
        return mean_pr_auc

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
    )
    study.optimize(objective, n_trials=20, show_progress_bar=True)

    best_cv_pr = float(study.best_value)
    best_cv_std = float(study.best_trial.user_attrs["cv_pr_auc_std"])

    # Entrenar con todos los datos de train y evaluar una sola vez en test
    best_pipe = make_pipe(**study.best_params)
    best_pipe.fit(X_tr, y_tr)
    test_probs = best_pipe.predict_proba(X_te)[:, 1]

    test_pr_auc = float(average_precision_score(y_te, test_probs))
    test_roc_auc = float(roc_auc_score(y_te, test_probs))
    prevalence = float(y_te.mean())
    lift = test_pr_auc / prevalence

    joblib.dump(best_pipe, "models/late_model_v2_optuna.joblib")

    mlflow.set_experiment("late-delivery")
    with mlflow.start_run(run_name="lgbm_v2_optuna"):
        mlflow.log_params(
            {
                "tuning_method": "optuna_tpe",
                "n_trials": 20,
                "cv_strategy": "TimeSeriesSplit(n_splits=4)",
                "n_features": len(FEATURES),
                **study.best_params,
            }
        )
        mlflow.log_metrics(
            {
                "cv_pr_auc_mean": best_cv_pr,
                "cv_pr_auc_std": best_cv_std,
                "test_pr_auc": test_pr_auc,
                "test_roc_auc": test_roc_auc,
                "test_prevalence": prevalence,
                "test_lift_vs_prevalence": lift,
            }
        )
        mlflow.sklearn.log_model(
            best_pipe,
            name="model",
            skops_trusted_types=[
                "numpy.dtype",
                "collections.OrderedDict",
                "lightgbm.basic.Booster",
                "lightgbm.sklearn.LGBMClassifier",
            ],
        )

    print("\n=== Mejor resultado en validación temporal (TimeSeriesSplit dentro de train) ===")
    print(f"CV PR-AUC media: {best_cv_pr:.6f} (+/- {best_cv_std:.6f} entre pliegues)")
    print("Mejores hiperparámetros:", study.best_params)
    print("\n=== Evaluación única en test ===")
    print(f"Test PR-AUC:  {test_pr_auc:.6f} (lift: {lift:.4f}x vs prevalencia {prevalence:.6f})")
    print(f"Test ROC-AUC: {test_roc_auc:.6f}")


if __name__ == "__main__":
    main()
