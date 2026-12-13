import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibrationDisplay, calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss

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
tr = raw_df[raw_df["order_purchase_timestamp"] < cut].copy()
te = raw_df[raw_df["order_purchase_timestamp"] >= cut].copy()

cal_cut = tr["order_purchase_timestamp"].quantile(0.8)
tr_fit = tr[tr["order_purchase_timestamp"] < cal_cut]
tr_cal = tr[tr["order_purchase_timestamp"] >= cal_cut]

model = joblib.load("models/late_model_v2_optuna.joblib")

cal_model = joblib.load("models/late_model_v2_optuna.joblib")
cal_model.fit(tr_fit[FEATURES], tr_fit["late"].astype(int))
p_cal_val = cal_model.predict_proba(tr_cal[FEATURES])[:, 1]

iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
iso.fit(p_cal_val, tr_cal["late"].astype(int))

y_te = te["late"].astype(int).to_numpy()
p_raw = model.predict_proba(te[FEATURES])[:, 1]
p_iso = iso.transform(p_raw)

print(
    f"Brier score sin calibrar: {brier_score_loss(y_te, p_raw):.6f} | "
    f"LogLoss: {log_loss(y_te, p_raw):.6f}"
)
print(
    f"Brier score isotónico:    {brier_score_loss(y_te, p_iso):.6f} | "
    f"LogLoss: {log_loss(y_te, p_iso):.6f}"
)
print(
    f"PR-AUC sin calibrar:      {average_precision_score(y_te, p_raw):.6f} | "
    f"PR-AUC isotónico: {average_precision_score(y_te, p_iso):.6f}"
)

frac_pos, mean_pred = calibration_curve(y_te, p_raw, n_bins=10, strategy="quantile")
tabla_cal = pd.DataFrame(
    {
        "bin": np.arange(1, len(frac_pos) + 1),
        "prob_media_predicha": np.round(mean_pred, 4),
        "fraccion_real_tarde": np.round(frac_pos, 4),
    }
)
print("\nTabla de calibración (deciles en test, sin calibrar):")
print(tabla_cal.to_string(index=False))

fig, ax = plt.subplots(figsize=(6, 5))
CalibrationDisplay.from_predictions(
    y_te, p_raw, n_bins=10, strategy="quantile", name="LGBM Optuna (raw)", ax=ax
)
CalibrationDisplay.from_predictions(
    y_te,
    p_iso,
    n_bins=10,
    strategy="quantile",
    name="LGBM Optuna (isotónica)",
    ax=ax,
)
ax.set_title("Curva de calibración — Set de prueba")
plt.tight_layout()
plt.savefig("reports/calibration_curve_week7.png", dpi=150)
print("\nGráfica guardada en reports/calibration_curve_week7.png")
