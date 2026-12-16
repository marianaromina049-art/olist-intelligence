from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Olist Intelligence", layout="wide")
st.title("Olist Intelligence: entregas, clientes y demanda")

MODEL_CANDIDATES = [
    Path("models/late_model_v2_optuna.joblib"),
    Path("models/late_model.joblib"),
]
SCORES_PATH = Path("dashboard/data/test_scores.parquet")
FORECAST_PATH = Path("dashboard/data/weekly_forecast.parquet")


@st.cache_resource
def load_model():
    for candidate in MODEL_CANDIDATES:
        if candidate.exists():
            return joblib.load(candidate)
    return None


@st.cache_data
def load_scores() -> pd.DataFrame:
    if SCORES_PATH.exists():
        return pd.read_parquet(SCORES_PATH)
    rng = np.random.default_rng(42)
    late = rng.binomial(1, 0.055, size=500)
    p = np.clip(rng.beta(1.5, 12.0, size=500), 0.0, 1.0)
    return pd.DataFrame({"late": late, "p": p})


@st.cache_data
def load_forecast() -> pd.DataFrame:
    if FORECAST_PATH.exists():
        return pd.read_parquet(FORECAST_PATH)
    dates = pd.date_range("2018-01-07", periods=12, freq="W-SUN")
    return pd.DataFrame(
        {
            "date": dates,
            "actual": np.linspace(150000, 175000, len(dates)),
            "forecast": np.nan,
            "lower": np.nan,
            "upper": np.nan,
        }
    )


def explain_order(row: dict[str, object], prob: float, threshold: float) -> list[str]:
    reasons = []
    promised_days = float(row["promised_days"])
    distance_km = float(row["distance_km"])
    seller_prev_late = float(row["seller_prev_late"])
    freight_ratio = float(row["freight_ratio"])
    same_state = int(row["same_state"])

    if promised_days <= 10:
        reasons.append(f"Plazo prometido ajustado ({promised_days:.0f} días).")
    else:
        reasons.append(f"Plazo prometido holgado ({promised_days:.0f} días).")

    if distance_km > 600 and same_state == 0:
        reasons.append(f"Ruta interestatal larga ({distance_km:.0f} km).")
    elif same_state == 1:
        reasons.append("Envío dentro del mismo estado (menor distancia).")

    if seller_prev_late >= 0.12:
        reasons.append(f"Historial de retrasos del vendedor elevado ({seller_prev_late:.0%}).")
    else:
        reasons.append(f"Historial de retrasos del vendedor contenido ({seller_prev_late:.0%}).")

    if freight_ratio >= 0.25:
        reasons.append(f"Peso relativo del flete alto ({freight_ratio:.2f}).")

    status_txt = "por encima" if prob >= threshold else "por debajo"
    reasons.append(f"Probabilidad {prob:.1%} ubicada {status_txt} del umbral {threshold:.2f}.")
    return reasons


tab1, tab2, tab3 = st.tabs(["Resumen ejecutivo", "Simulador de riesgo", "Pronóstico"])

with tab1:
    sc = load_scores()
    c1, c2, c3 = st.columns(3)
    c1.metric("Pedidos evaluados", f"{len(sc):,}")
    c2.metric("Tasa real de retraso", f"{sc['late'].mean():.1%}")
    c3.metric("Probabilidad media predicha", f"{sc['p'].mean():.1%}")

    st.markdown("### Hallazgos clave del proyecto")
    st.markdown(
        "- **Logística y reseñas:** los pedidos con retraso caen de ~4.29 a ~2.57 en "
        "calificación promedio, y el retraso explica la mayor parte de la insatisfacción "
        "frente a fallas de producto.\n"
        "- **Clientes (RFM):** ~97% de los clientes realiza una sola compra, por lo que "
        "conviene focalizar acciones de recompra y prevención de fricción logística.\n"
        "- **Series semanales:** con ~86 semanas de historia, un modelo amortiguado (ETS) "
        "compite mejor y con menor error que modelos tabulares complejos en horizontes "
        "de 4 semanas."
    )

    st.markdown("### Simulador interactivo de costo-beneficio y umbral")
    col_s1, col_s2, col_s3 = st.columns(3)
    c_late = col_s1.slider("Costo de un pedido tardío (USD)", 5.0, 50.0, 15.0, step=0.5)
    c_act = col_s2.slider("Costo de la acción preventiva (USD)", 0.5, 10.0, 2.0, step=0.5)
    eff = col_s3.slider("Efectividad de la acción", 0.1, 0.9, 0.4, step=0.05)

    thrs = np.linspace(0.01, 0.90, 90)
    probs_arr = sc["p"].to_numpy(dtype=float)
    late_arr = sc["late"].to_numpy(dtype=int)

    benefits = [
        float(
            ((probs_arr >= t) & (late_arr == 1)).sum() * c_late * eff
            - (probs_arr >= t).sum() * c_act
        )
        for t in thrs
    ]
    best_idx = int(np.argmax(benefits))
    best_thr = float(thrs[best_idx])
    best_benefit = float(benefits[best_idx])

    m1, m2 = st.columns(2)
    m1.metric("Umbral recomendado", f"{best_thr:.2f}")
    m2.metric("Beneficio neto estimado", f"{best_benefit:,.2f} USD")

    chart_df = pd.DataFrame(
        {"Beneficio neto": benefits},
        index=np.round(thrs, 2),
    )
    chart_df.index.name = "Umbral"
    st.line_chart(chart_df)
    st.success(f"Umbral recomendado: {best_thr:.2f} | Beneficio neto: {best_benefit:,.2f} USD")

with tab2:
    st.markdown("### Simulador de pedido individual")
    model = load_model()
    col_a, col_b, col_c = st.columns(3)

    with col_a:
        customer_state = st.selectbox("Estado del cliente", ["SP", "RJ", "MG", "BA", "RS", "PR"])
        seller_state = st.selectbox("Estado del vendedor", ["SP", "MG", "RJ", "PR", "SC"])
        category = st.text_input("Categoría", value="beleza_saude")
        price = st.number_input("Precio (BRL)", min_value=0.0, value=120.0, step=10.0)
        freight_value = st.number_input("Flete (BRL)", min_value=0.0, value=25.0, step=5.0)
        n_items = st.number_input("Número de ítems", min_value=1, value=1, step=1)

    with col_b:
        weight_g = st.number_input("Peso (g)", min_value=0.0, value=800.0, step=100.0)
        volume_cm3 = st.number_input("Volumen (cm3)", min_value=0.0, value=6000.0, step=500.0)
        freight_ratio = st.number_input("Ratio de flete", min_value=0.0, value=0.21, step=0.01)
        promised_days = st.number_input("Días prometidos", min_value=1.0, value=18.0, step=1.0)
        distance_km = st.number_input("Distancia (km)", min_value=0.0, value=430.0, step=20.0)

    with col_c:
        same_state = st.selectbox("Mismo estado (0/1)", [0, 1], index=0)
        purch_month = st.slider("Mes de compra", 1, 12, 11)
        purch_dow = st.slider("Día de semana (0=Lun, 6=Dom)", 0, 6, 4)
        purch_hour = st.slider("Hora de compra", 0, 23, 14)
        seller_prev_late = st.slider("Tasa histórica retraso vendedor", 0.0, 1.0, 0.07, step=0.01)
        seller_prev_orders = st.number_input(
            "Pedidos previos vendedor", min_value=0, value=120, step=10
        )
        threshold_sim = st.slider("Umbral de decisión", 0.05, 0.90, 0.38, step=0.01)

    row = {
        "customer_state": customer_state,
        "seller_state": seller_state,
        "category": category or None,
        "price": float(price),
        "freight_value": float(freight_value),
        "n_items": int(n_items),
        "weight_g": float(weight_g),
        "volume_cm3": float(volume_cm3),
        "freight_ratio": float(freight_ratio),
        "promised_days": float(promised_days),
        "distance_km": float(distance_km),
        "same_state": int(same_state),
        "purch_month": int(purch_month),
        "purch_dow": int(purch_dow),
        "purch_hour": int(purch_hour),
        "is_weekend_purch": int(int(purch_dow) in {5, 6}),
        "promised_per_100km": (
            float(promised_days) / (float(distance_km) / 100.0) if float(distance_km) > 0 else None
        ),
        "seller_prev_late": float(seller_prev_late),
        "seller_prev_orders": int(seller_prev_orders),
    }

    if model is not None:
        prob = float(model.predict_proba(pd.DataFrame([row]))[0, 1])
    else:
        heur = (
            0.15
            + (0.20 if float(promised_days) < 12 else 0.0)
            + (0.15 if float(distance_km) > 700 else 0.0)
            + float(seller_prev_late) * 0.8
        )
        prob = float(np.clip(heur, 0.01, 0.95))

    risk_label = "ALTO" if prob >= threshold_sim else "BAJO"
    st.metric("Probabilidad estimada de retraso", f"{prob:.2%}", delta=f"Riesgo {risk_label}")
    st.markdown("#### Factores de explicación")
    for item in explain_order(row, prob, threshold_sim):
        st.write(f"- {item}")

with tab3:
    st.markdown("### Serie semanal de ingresos y pronóstico a 4 semanas")
    fc_df = load_forecast().copy()
    fc_df["date"] = pd.to_datetime(fc_df["date"])
    plot_df = fc_df.set_index("date")[["actual", "forecast", "lower", "upper"]]
    st.line_chart(plot_df)
    st.dataframe(fc_df.tail(8), width="stretch")
