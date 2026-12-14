# Model Card — `lgbm_v2_optuna` (Predicción de retrasos en entregas `late` — Olist)

## 1. Uso previsto
- **Propósito:** estimar la probabilidad de que un pedido de Olist se entregue después de la fecha estimada (`late = 1`) al momento de la compra, para priorizar revisión operativa o acciones preventivas.
- **Usuarios previstos:** equipos de operaciones logísticas, analítica de supply chain y revisión de riesgos.
- **Fuera de alcance:** no debe usarse como decisión punitiva automática contra clientes o vendedores sin revisión humana, ni como pronóstico exacto de días de retraso.

## 2. Datos y división temporal
- **Dataset:** `data/processed/late_dataset.parquet` (19 features: 3 categóricas `customer_state`, `seller_state`, `category`, 13 numéricas base y 3 de iteración 2: `is_weekend_purch`, `purch_hour`, `promised_per_100km`).
- **División:** corte cronológico estrictamente ascendente (`80%` entrenamiento / `20%` prueba) para evitar fuga temporal.
- **Validación interna:** `TimeSeriesSplit(n_splits=4)` dentro del conjunto de entrenamiento (20 ensayos con Optuna `TPESampler`).

## 3. Métricas y desempeño
- **Validación temporal (CV 4 pliegues):** PR-AUC media de `0.198647 +/- 0.086477`.
- **Conjunto de prueba (`test`):** `PR-AUC = 0.097741`, `ROC-AUC = 0.708043`, `Lift = 1.8470x`, `Brier score = 0.050662`, `LogLoss = 0.202694`.
- **Calibración:** se conservan probabilidades sin calibrar porque la calibración isotónica redujo el PR-AUC en prueba a `0.089702` pese a ligeras mejoras en Brier (`0.050226`) y LogLoss (`0.202270`).
- **Costo-beneficio (`c_late=15.0`, `c_action=2.0`, `eff=0.40`):** umbral óptimo `0.38`, beneficio neto `8.00` en prueba (11 pedidos intervenidos, 5/1021 tardíos capturados).

## 4. Limitaciones, riesgos y supuestos
- **Deriva temporal (*drift*):** el rendimiento cae en periodos con cambios de régimen operativo (por ejemplo, `2018-08` con `ROC-AUC = 0.5585` y `lift = 1.05x` cuando sube la prevalencia de retrasos).
- **Falsos negativos y equidad regional:** se escapan retrasos en rutas cortas/`SP`, plazos prometidos holgados (`promised_per_100km`) y vendedores con buen historial previo; además, a umbral `0.15` la tasa de alertas y falsos positivos varía notablemente por estado (`BA`/`DF` vs. `SP`).
- **Supuestos económicos:** los valores de `c_late`, `c_action` y `eff` son supuestos explícitos ilustrativos y deben calibrarse con datos financieros reales antes de operar.