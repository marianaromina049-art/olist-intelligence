import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import recall_score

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
    te = df[df["order_purchase_timestamp"] >= cut].copy().reset_index(drop=True)

    pipe = joblib.load("models/late_model_v2_optuna.joblib")
    prep = pipe.named_steps["prep"]
    model = pipe.named_steps["model"]

    xs = te[FEATURES].sample(n=min(3000, len(te)), random_state=42).copy()
    xt_arr = prep.transform(xs)
    feat_names = prep.get_feature_names_out()
    xt = pd.DataFrame(xt_arr, columns=feat_names, index=xs.index)

    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(xt)
    if isinstance(sv, list):
        sv_pos = sv[1]
    elif isinstance(sv, np.ndarray) and sv.ndim == 3:
        sv_pos = sv[:, :, 1]
    else:
        sv_pos = sv

    mean_abs_shap = pd.Series(np.abs(sv_pos).mean(axis=0), index=feat_names).sort_values(
        ascending=False
    )
    print("=== Top 10 variables por importancia media absoluta |SHAP| ===")
    print(mean_abs_shap.head(10).round(5).to_string())

    plt.figure(figsize=(8, 5))
    shap.summary_plot(sv_pos, xt, show=False)
    plt.tight_layout()
    plt.savefig("reports/figures/shap_summary.png", dpi=150)
    plt.close()

    probs_xs = pipe.predict_proba(xs)[:, 1]
    y_xs = te.loc[xs.index, "late"].astype(int)

    idx_high = int(np.argmax(probs_xs))
    idx_low = int(np.argmin(probs_xs))
    med_prob = float(np.median(probs_xs))
    idx_mid = int(np.argmin(np.abs(probs_xs - med_prob)))

    chosen_positions = [
        ("Mayor riesgo predicho", idx_high),
        ("Menor riesgo predicho", idx_low),
        ("Riesgo intermedio / mediana", idx_mid),
    ]

    print("\n=== SHAP local: 3 pedidos concretos ===")
    for label, pos in chosen_positions:
        row_idx = xs.index[pos]
        prob_val = float(probs_xs[pos])
        y_val = int(y_xs.loc[row_idx])
        order_id = te.loc[row_idx, "order_id"] if "order_id" in te.columns else row_idx
        state_val = te.loc[row_idx, "customer_state"]
        dist_val = te.loc[row_idx, "distance_km"]
        prom_val = te.loc[row_idx, "promised_days"]

        s_row = pd.Series(sv_pos[pos], index=feat_names)
        top_pos = s_row.sort_values(ascending=False).head(3)
        top_neg = s_row.sort_values(ascending=True).head(2)

        print(
            f"\n[{label}] order_id={order_id} | state={state_val} | "
            f"dist={dist_val:.1f}km | promised={prom_val:.1f}d"
        )
        print(f"  y_true={y_val} | prob_late={prob_val:.4f}")
        print(
            "  Empujan a TARDE (+SHAP):",
            {k: round(float(v), 4) for k, v in top_pos.items()},
        )
        print(
            "  Empujan a A TIEMPO (-SHAP):",
            {k: round(float(v), 4) for k, v in top_neg.items()},
        )

    thr = 0.15
    te["prob_late"] = pipe.predict_proba(te[FEATURES])[:, 1]
    te["y_true"] = te["late"].astype(int)
    te["pred_flag"] = (te["prob_late"] >= thr).astype(int)

    top_states = te["customer_state"].value_counts().head(8).index
    rows_eq = []
    for st in top_states:
        sub = te[te["customer_state"] == st]
        n_ord = len(sub)
        n_late = int(sub["y_true"].sum())
        n_on_time = int((sub["y_true"] == 0).sum())
        fp = int(((sub["pred_flag"] == 1) & (sub["y_true"] == 0)).sum())
        fpr = (fp / n_on_time) if n_on_time > 0 else np.nan
        rec = (
            recall_score(sub["y_true"], sub["pred_flag"], zero_division=0) if n_late > 0 else np.nan
        )
        flag_rate = float(sub["pred_flag"].mean())
        rows_eq.append(
            {
                "state": st,
                "n_orders": n_ord,
                "late_rate": round(float(sub["y_true"].mean()), 4),
                "flag_rate": round(flag_rate, 4),
                "recall_0.15": round(float(rec), 4) if pd.notna(rec) else np.nan,
                "fp_count": fp,
                "fpr_0.15": round(float(fpr), 4) if pd.notna(fpr) else np.nan,
            }
        )

    eq_df = pd.DataFrame(rows_eq).sort_values("n_orders", ascending=False)
    print(f"\n=== Equidad regional (Top 8 estados, umbral={thr}) ===")
    print(eq_df.to_string(index=False))


if __name__ == "__main__":
    main()
