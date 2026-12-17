# Olist Intelligence — Predicción de retrasos, clientes y demanda [![CI](https://github.com/marianaromina049-art/olist-intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/marianaromina049-art/olist-intelligence/actions/workflows/ci.yml) ![Python](https://img.shields.io/badge/python-3.11-blue.svg) ![FastAPI](https://img.shields.io/badge/FastAPI-1.0.0-009688.svg) ![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B.svg)

> Sistema end-to-end de ciencia de datos e ingeniería de ML sobre el e-commerce brasileño **Olist** que anticipa pedidos con entrega tardía al momento de la compra (`ROC-AUC = 0.7447`, `PR-AUC = 0.1106`, lift `2.09x` vs. prevalencia base) y traduce las predicciones en decisiones operativas con simulación económica, API en Docker y dashboard interactivo.

---

## Resultados clave

- **Modelo de retrasos (`late`):** `lgbm_v2_time_prom` alcanza **PR-AUC = 0.1106** y **ROC-AUC = 0.7447** (vs. `0.0939` y `0.6805` del baseline lineal), multiplicando por **2.09x** la tasa base de detección mediante validación cronológica estricta sin fuga de datos.
- **Umbral óptimo bajo supuestos explícitos:** con `c_late = 15.0 USD`, `c_action = 2.0 USD` y `eff = 0.40`, el umbral de decisión óptimo es **0.38**, generando un beneficio neto estimado de **~4.15–5.18 USD por cada 10,000 pedidos** evaluados frente a no intervenir.
- **NLP y voz del cliente:** **70.1%** de las reseñas negativas mencionan problemas de entrega/retraso; los 3 temas principales en NMF sobre reseñas negativas son **demora en entrega / plazo incumplido**, **producto defectuoso o distinto a lo anunciado** y **pedidos incompletos o sin respuesta de soporte**.
- **Efecto estimado del retraso en satisfacción:** las entregas tardías caen de `4.29` a `2.57` estrellas (**-1.703 puntos** en OLS con errores robustos `HC3`, bootstrap **IC 95%: `[-1.766, -1.690]`**), documentado como asociación observacional no causal.
- **Pronóstico semanal de ingresos:** sobre 86 semanas (`2017-01` a `2018-08`), **ETS con tendencia amortiguada** supera a LightGBM recursivo en backtesting (`MAE = 40,401` BRL, `sMAPE = 18.3%` vs. `21.4%`).

---

## Demo

- **Dashboard interactivo (Streamlit):** `dashboard/app.py` con 3 vistas:
  1. *Resumen ejecutivo:* KPIs principales (`19,294` pedidos evaluados, `5.3%` tasa real de retraso) y simulador interactivo de costo-beneficio que recalcula el umbral óptimo en tiempo real.
  2. *Simulador de riesgo:* formulario por pedido con probabilidad estimada, nivel de riesgo y explicación automática de factores.
  3. *Pronóstico:* serie histórica semanal + proyección a 4 semanas con banda de incertidumbre.
- **API de inferencia (FastAPI + Swagger UI):** disponible en `http://127.0.0.1:8000/docs` con validación de esquema `Order` vía Pydantic (`GET /health`, `POST /predict`).

*(Agrega aquí el enlace público de Streamlit Community Cloud y 1 o 2 capturas en `reports/figures/`.)*

---

## Arquitectura

```text
Datos Crudos Olist (CSV)
        │
        ▼
[1. Ingeniería de Features & Split Cronológico 80/20] ──► data/processed/late_dataset.parquet
        │
        ├──► [2. Entrenamiento, Ablation, Optuna & SHAP] ──► MLflow (sqlite:///mlflow.db)
        │                                                 └──► models/late_model_v2_optuna.joblib
        │
        ├──► [3. NLP, RFM (k=4), Inferencia & Series ETS] ──► reports/ & dashboard/data/*.parquet
        │
        ├──► [4. Servicio REST (FastAPI + Docker)] ────────► POST /predict (umbral 0.38)
        │
        └──► [5. Dashboard Ejecutivo (Streamlit)] ─────────► dashboard/app.py + GitHub Actions CI