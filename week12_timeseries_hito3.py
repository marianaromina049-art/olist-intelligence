from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

base_dir = Path("/home/mariana/olist-intelligence/data/raw")
reports_dir = Path("/home/mariana/olist-intelligence/reports")
reports_dir.mkdir(exist_ok=True)

orders = pd.read_csv(
    base_dir / "olist_orders_dataset.csv",
    parse_dates=["order_purchase_timestamp"],
)
items = pd.read_csv(base_dir / "olist_order_items_dataset.csv")

# 1. Serie semanal de ingresos en el rango confiable (ene 2017 - ago 2018)
merged = orders.merge(items, on="order_id", how="inner")
merged = merged[merged["order_status"] != "canceled"].copy()
merged["ts"] = pd.to_datetime(merged["order_purchase_timestamp"])

weekly = (
    merged.set_index("ts")["price"]
    .resample("W-SUN")
    .sum()
    .loc["2017-01-01":"2018-08-19"]
    .astype(float)
)

start_dt = weekly.index.min().date()
end_dt = weekly.index.max().date()
print(f"Semanas en rango confiable: {len(weekly)} ({start_dt} a {end_dt})")
w_mean = weekly.mean()
w_max = weekly.max()
w_max_dt = weekly.idxmax().date()
print(f"Ingreso semanal medio: {w_mean:,.2f} | Máximo: {w_max:,.2f} ({w_max_dt})")

# Gráfica de serie semanal con eventos (incluyendo Black Friday 2017)
bf_2017 = pd.Timestamp("2017-11-24")
bf_week = weekly.index[weekly.index.get_indexer([bf_2017], method="nearest")[0]]

fig, ax = plt.subplots(figsize=(11, 4.5))
ax.plot(
    weekly.index, weekly.values, marker="o", markersize=3, linewidth=1.6, label="Ingresos semanales"
)
ax.axvline(bf_week, color="crimson", linestyle="--", linewidth=1.2, label="Black Friday 2017")
ax.annotate(
    f"Black Friday 2017\n({weekly.loc[bf_week]:,.0f})",
    xy=(bf_week, weekly.loc[bf_week]),
    xytext=(12, -25),
    textcoords="offset points",
    fontsize=8.5,
    color="crimson",
)
ax.set_title("Serie Semanal de Ingresos Olist (Ene 2017 - Ago 2018)")
ax.set_ylabel("Ingresos (BRL)")
ax.grid(alpha=0.25)
ax.legend()
fig.tight_layout()
fig.savefig(reports_dir / "week12_weekly_revenue.png", dpi=150)
plt.close(fig)


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.abs(y_true) + np.abs(y_pred)
    mask = denom > 0
    if not np.any(mask):
        return 0.0
    return float(np.mean(2.0 * np.abs(y_pred[mask] - y_true[mask]) / denom[mask]) * 100.0)


def naive_forecast(train: pd.Series, h: int) -> np.ndarray:
    return np.repeat(float(train.iloc[-1]), h)


def ets_forecast(train: pd.Series, h: int) -> np.ndarray:
    model = ExponentialSmoothing(
        train,
        trend="add",
        damped_trend=True,
        initialization_method="estimated",
    ).fit()
    return np.asarray(model.forecast(h).values, dtype=float)


def build_features_for_idx(history: pd.Series, target_date: pd.Timestamp) -> dict[str, float]:
    vals = history.to_numpy(dtype=float)
    n = len(vals)
    lag_1 = vals[-1] if n >= 1 else np.nan
    lag_2 = vals[-2] if n >= 2 else lag_1
    lag_4 = vals[-4] if n >= 4 else lag_1
    lag_8 = vals[-8] if n >= 8 else lag_4
    roll_mean_4 = float(np.mean(vals[-4:])) if n >= 4 else float(np.mean(vals))
    week_of_year = float(target_date.isocalendar().week)
    # Black Friday 2017 (24 nov 2017) y ventana de noviembre
    is_bf_2017 = float((target_date.year == 2017) and (abs((target_date - bf_2017).days) <= 4))
    return {
        "lag_1": lag_1,
        "lag_2": lag_2,
        "lag_4": lag_4,
        "lag_8": lag_8,
        "roll_mean_4": roll_mean_4,
        "week_of_year": week_of_year,
        "is_bf_2017": is_bf_2017,
    }


def make_supervised_dataset(series: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    rows = []
    targets = []
    # Empezamos desde el índice 8 para tener rezagos hasta lag_8 completos
    for i in range(8, len(series)):
        hist = series.iloc[:i]
        dt = series.index[i]
        rows.append(build_features_for_idx(hist, dt))
        targets.append(float(series.iloc[i]))
    return pd.DataFrame(rows), pd.Series(targets, index=series.index[8:])


def lgbm_recursive_forecast(train: pd.Series, future_index: pd.DatetimeIndex) -> np.ndarray:
    X_tr, y_tr = make_supervised_dataset(train)
    model = lgb.LGBMRegressor(
        n_estimators=120,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=5,
        random_state=42,
        verbose=-1,
    )
    model.fit(X_tr, y_tr)

    sim_series = train.copy()
    preds = []
    for dt in future_index:
        feat_row = pd.DataFrame([build_features_for_idx(sim_series, dt)])
        y_hat = float(model.predict(feat_row)[0])
        y_hat = max(0.0, y_hat)
        preds.append(y_hat)
        sim_series = pd.concat([sim_series, pd.Series([y_hat], index=[dt])])
    return np.asarray(preds, dtype=float)


def backtest(
    series: pd.Series,
    model_fn,
    start: int = 60,
    h: int = 4,
    step: int = 4,
) -> tuple[float, float, list[dict]]:
    maes = []
    smapes = []
    records = []

    for t in range(start, len(series) - h + 1, step):
        tr = series.iloc[:t]
        te = series.iloc[t : t + h]
        f = (
            model_fn(tr, h)
            if model_fn in (naive_forecast, ets_forecast)
            else lgbm_recursive_forecast(tr, te.index)
        )
        y_true = te.to_numpy(dtype=float)

        mae_fold = float(np.mean(np.abs(y_true - f)))
        smape_fold = smape(y_true, f)
        maes.append(mae_fold)
        smapes.append(smape_fold)

        for dt, yt, yp in zip(te.index, y_true, f, strict=True):
            records.append(
                {
                    "fold_origin": series.index[t - 1],
                    "date": dt,
                    "actual": yt,
                    "forecast": yp,
                    "error": yt - yp,
                }
            )

    return float(np.mean(maes)), float(np.mean(smapes)), records


naive_mae, naive_smape, _ = backtest(weekly, naive_forecast, start=60, h=4, step=4)
ets_mae, ets_smape, ets_records = backtest(weekly, ets_forecast, start=60, h=4, step=4)
lgb_mae, lgb_smape, lgb_records = backtest(weekly, lgbm_recursive_forecast, start=60, h=4, step=4)

print("\n=== Resultados Backtesting (start=60, h=4, step=4) ===")
print(f"Naive      -> MAE: {naive_mae:,.0f} | sMAPE: {naive_smape:.1f}%")
print(f"ETS damped -> MAE: {ets_mae:,.0f} | sMAPE: {ets_smape:.1f}%")
print(f"LightGBM   -> MAE: {lgb_mae:,.0f} | sMAPE: {lgb_smape:.1f}%")

# Gráfica de pronóstico con banda empírica de error (IC ~95% basado en residuos del backtesting)
ets_df = pd.DataFrame(ets_records)
res_std = float(ets_df["error"].std(ddof=1)) if len(ets_df) > 1 else 0.0
margin = 1.96 * res_std

fig, ax = plt.subplots(figsize=(11, 4.5))
ax.plot(weekly.index, weekly.values, color="black", linewidth=1.6, label="Real (semanal)")
ax.plot(
    ets_df["date"],
    ets_df["forecast"],
    "o--",
    color="tab:blue",
    label="ETS amortiguada (backtest h=4)",
)
ax.fill_between(
    ets_df["date"],
    np.maximum(0.0, ets_df["forecast"] - margin),
    ets_df["forecast"] + margin,
    color="tab:blue",
    alpha=0.18,
    label="Intervalo aproximado (±1.96·SD residuos)",
)
ax.set_title("Pronóstico Recursivo a 4 Semanas con Intervalo de Incertidumbre")
ax.set_ylabel("Ingresos (BRL)")
ax.grid(alpha=0.25)
ax.legend()
fig.tight_layout()
fig.savefig(reports_dir / "week12_forecast_interval.png", dpi=150)
plt.close(fig)
