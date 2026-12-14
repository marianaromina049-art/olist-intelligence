import joblib
import matplotlib.pyplot as plt
import numpy as np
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

# Supuestos explícitos (ajustables):
# c_late: costo promedio de un pedido tardío no mitigado (ej. reembolso/cupón/soporte/churn)
# c_action: costo unitario de acción preventiva (ej. prioridad de despacho o notificación/gestión)
# eff: fracción de pedidos tardíos marcados que logramos evitar/mitigar al intervenir a tiempo
C_LATE = 15.0
C_ACTION = 2.0
EFF = 0.40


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


def net_benefit(
    y: np.ndarray,
    p: np.ndarray,
    thr: float,
    c_late: float = C_LATE,
    c_action: float = C_ACTION,
    eff: float = EFF,
) -> float:
    flag = p >= thr
    saved = float(((flag) & (y == 1)).sum()) * c_late * eff
    cost = float(flag.sum()) * c_action
    return saved - cost


def main() -> None:
    raw_df = pd.read_parquet("data/processed/late_dataset.parquet")
    df = add_iter2_features(raw_df)

    cut = df["order_purchase_timestamp"].quantile(0.8)
    te = df[df["order_purchase_timestamp"] >= cut].copy().reset_index(drop=True)

    pipe = joblib.load("models/late_model_v2_optuna.joblib")
    y = te["late"].astype(int).to_numpy()
    p = pipe.predict_proba(te[FEATURES])[:, 1]

    thrs = np.linspace(0.01, 0.90, 90)
    nb = np.array([net_benefit(y, p, float(t)) for t in thrs])

    best_idx = int(np.argmax(nb))
    t_best = float(thrs[best_idx])
    best_nb = float(nb[best_idx])
    nb_no_model = 0.0

    flagged = p >= t_best
    print(
        f"Supuestos -> c_late={C_LATE}, c_action={C_ACTION}, eff={EFF} "
        f"(umbral de equilibrio teórico = {(C_ACTION / (C_LATE * EFF)):.4f})"
    )
    print(
        f"Umbral óptimo: {t_best:.2f} | Beneficio neto en test: {best_nb:.2f} "
        f"(vs {nb_no_model:.2f} sin intervención)"
    )
    print(
        f"Pedidos intervenidos: {int(flagged.sum())} ({flagged.mean():.2%}) | "
        f"Tardíos capturados: {int(((flagged) & (y == 1)).sum())}/{int(y.sum())}"
    )

    plt.figure(figsize=(7, 4.5))
    plt.plot(thrs, nb, label="Beneficio neto (con modelo)", linewidth=2)
    plt.axhline(0.0, color="gray", linestyle=":", label="Sin intervención (0)")
    plt.axvline(
        t_best,
        color="red",
        linestyle="--",
        label=f"Umbral óptimo ({t_best:.2f})",
    )
    plt.xlabel("Umbral de probabilidad")
    plt.ylabel("Beneficio neto en set de prueba")
    plt.title("Curva de costo-beneficio — Predicción de retrasos (Olist)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("reports/figures/cost_benefit_curve.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
