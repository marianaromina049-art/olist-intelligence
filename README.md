[![CI](https://github.com/marianaromina049-art/olist-intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/marianaromina049-art/olist-intelligence/actions/workflows/ci.yml)

# Olist Intelligence — Predicción de retrasos en entregas (`late`)

Proyecto end-to-end de ciencia de datos e ingeniería de machine learning sobre el dataset de e-commerce brasileño **Olist**, enfocado en anticipar pedidos con entrega tardía (`late`) y dar trazabilidad reproducible a los experimentos con **MLflow**.

---

## Evolución del proyecto (Semanas 1 a 7)

### Semana 1 — Configuración del entorno y estructura del repositorio
- Creación del entorno virtual en WSL (`.venv`), gestión de dependencias (`requirements.txt`, `pyproject.toml`), automatización con `Makefile` y control de versiones en Git.
- Organización modular del proyecto (`src/olist/`, `data/`, `models/`, `reports/`) y configuración de `ruff` / `pre-commit` para mantener calidad y formato de código.

### Semana 2 — Exploración de datos (EDA) e integración relacional
- Análisis exploratorio de las tablas transaccionales de Olist (órdenes, ítems, clientes, vendedores, productos y geolocalización).
- Identificación de patrones de tiempos de entrega, estacionalidad de compras, distancias interestatales y definición de la variable objetivo binaria `late` (entrega posterior a la fecha estimada).

### Semana 3 — Ingeniería de características y dataset analítico (`late_dataset.parquet`)
- Construcción del dataset procesado en `data/processed/late_dataset.parquet` evitando fuga de datos (*data leakage*), utilizando únicamente información disponible al momento de la compra.
- Generación de variables base numéricas y categóricas: precios, flete (`freight_ratio`), dimensiones/peso (`weight_g`, `volume_cm3`), días prometidos (`promised_days`), distancia geográfica (`distance_km`, `same_state`), temporalidad (`purch_month`, `purch_dow`) e historial previo del vendedor (`seller_prev_late`, `seller_prev_orders`).

### Semana 4 — Estrategia de validación temporal y métricas de negocio
- Definición de una división cronológica estricta **80/20** (`order_purchase_timestamp`) para simular producción sin mezclar futuro con pasado (`prevalence` en prueba: `0.052918`).
- Selección de métricas adecuadas para desbalanceo de clases: **PR-AUC** como métrica principal, acompañada de **ROC-AUC** y **Lift sobre la prevalencia base**.

---

### Semana 5 — Predicción de retrasos en entregas (`late`) y seguimiento con MLflow

Se construyó y evaluó un flujo de predicción para anticipar pedidos con retraso (`late`) en Olist sobre una división cronológica **80/20** (`prevalence` en prueba: `0.0529`), comparando un modelo base lineal (`baseline_logreg_v1`) contra un modelo de gradient boosting (`lgbm_v1`) y registrando parámetros, métricas y modelos en **MLflow** (`sqlite:///mlflow.db`, experimento `late-delivery`).

#### Comparativa de modelos (split temporal 80/20)

| Corrida | Modelo | ROC-AUC | PR-AUC | Lift vs. prevalencia |
| :--- | :--- | :---: | :---: | :---: |
| `baseline_logreg_v1` | `LogisticRegression` | `0.6805` | `0.0939` | `1.7737` |
| `lgbm_v1` | LightGBM | `0.7153` | `0.0997` | `1.8838` |

#### Detalle de corridas registradas en MLflow

- **`lgbm_v1`:**
  - **Métricas:** `roc_auc = 0.715321`, `pr_auc = 0.099688`, `prevalence = 0.052918`
  - **Parámetros:** `n_estimators = 600`, `learning_rate = 0.03`, `num_leaves = 31`, `min_child_samples = 40`, `subsample = 0.8`, `subsample_freq = 1`, `colsample_bytree = 0.8`, `reg_lambda = 1.0`
  - **Ejecución:** entrenado desde `src.olist.models.train_late` en `sqlite:///mlflow.db`
- **`baseline_logreg_v1`:**
  - **Métricas:** `roc_auc = 0.680498`, `pr_auc = 0.093863`, `prevalence = 0.052918`, `lift_vs_prevalence = 1.773743`
  - **Parámetros:** `model_family = LogisticRegression`, `imputer_strategy = median`, `scaler = StandardScaler`, `max_iter = 1000`, `random_state = 42`, `n_features = 13`
  - **Artefacto:** modelo registrado en MLflow (`model`)

#### Hallazgos principales

- **Mejor ordenamiento general:** `lgbm_v1` eleva el **ROC-AUC** de `0.6805` a `0.7153` (+`0.0348`), capturando relaciones no lineales y variables categóricas que el baseline lineal no modela directamente.
- **Mayor ganancia en clase positiva:** el **PR-AUC** pasa de `0.0939` a `0.0997` y el *lift* frente a la prevalencia base (`0.0529`) sube de `1.7737x` a `1.8838x`.
- **Trazabilidad reproducible:** ambos modelos quedan respaldados con sus métricas y parámetros en MLflow para auditar y comparar iteraciones.

---

### Semana 6 — Iteración 2 (`lgbm_v2_time_prom`) y estudio de ablation

Tras probar bloques incrementales de 3 features sobre el split temporal 80/20 (`prevalence` en prueba: `0.052918`), se seleccionaron las variables de calendario y holgura respecto a la distancia (`is_weekend_purch`, `purch_hour`, `promised_per_100km`) y se descartaron los bloques de carga unitaria y de historial adicional del vendedor por no aportar ganancia neta en PR-AUC (`ablation_late.py`, `train_late_iter2.py`).

| Modelo / Iteración | Features totales | ROC-AUC | PR-AUC | Lift vs. prevalencia |
| :--- | :---: | :---: | :---: | :---: |
| `baseline_logreg_v1` | 13 num. | `0.680498` | `0.093863` | `1.7737` |
| `lgbm_v1` (base) | 16 | `0.715321` | `0.099688` | `1.8838` |
| `lgbm_v2_time_prom` (final iteración 2) | 19 | `0.744675` | `0.110582` | `2.0897` |

- **Aporte final (`lgbm_v2_time_prom`):** con 19 features sube el **ROC-AUC** a `0.744675`, el **PR-AUC** a `0.110582` y el *lift* sobre la prevalencia base a `2.0897x`, guardando el pipeline en `models/late_model_iter2.joblib` y registrando la corrida en MLflow (`late-delivery`).

---

### Semana 7 — Optimización con Optuna, Calibración, Análisis de Errores y Estabilidad

- **Optimización de hiperparámetros (`tune_late_optuna.py` -> `lgbm_v2_optuna`):**
  - Búsqueda con Optuna (`TPESampler`, 20 ensayos) usando `TimeSeriesSplit(n_splits=4)` dentro del conjunto de entrenamiento (`CV PR-AUC media = 0.198647 +/- 0.086477` entre pliegues) y evaluación única en prueba (`test PR-AUC = 0.097741`, `lift = 1.8470x`, `test ROC-AUC = 0.708043`).
  - Modelo guardado en `models/late_model_v2_optuna.joblib` y registrado en MLflow (`late-delivery`).
- **Calibración de probabilidades (`calibrate_late.py`):**
  - Se evaluó la calibración por deciles en prueba y se generó la gráfica `reports/calibration_curve_week7.png`.
  - La calibración isotónica ajustada en validación temporal interna redujo ligeramente Brier score (`0.050662` a `0.050226`) y LogLoss (`0.202694` a `0.202270`), pero bajó el PR-AUC en prueba (`0.097741` sin calibrar vs. `0.089702` calibrado), por lo que se conservan las probabilidades sin calibrar para priorizar el ranking.
- **Análisis de errores (`error_analysis_week7.py` — 3 conclusiones):**
  1. **Rutas cortas y alta densidad en `SP`:** los falsos negativos graves (`prob_late < 0.15` en pedidos tarde) tienen menor distancia promedio (`246.3 km` vs. `1306.3 km` en verdaderos positivos) y se concentran en `SP` (`638` de `843` FN), donde el modelo subestima el riesgo local y de última milla.
  2. **Holgura aparente en `promised_per_100km`:** los falsos negativos muestran mayor razón de días prometidos por cada 100 km (`4.005` vs. `1.492` en verdaderos positivos), llevando al modelo a asumir bajo riesgo pese a posibles demoras de inventario o despacho inicial.
  3. **Historial previo favorable del vendedor:** ocurren en vendedores con menor tasa histórica de retraso (`0.078` vs. `0.126` en verdaderos positivos) y alto volumen previo (`233.5` órdenes promedio), donde faltan señales operativas posteriores a la compra.
- **Estabilidad y mejora real vs. ruido (`stability_week7.py`):**
  - La variación entre pliegues de validación (`0.198647 +/- 0.086477`) y el desglose mensual en prueba (`2018-05` a `2018-08`) muestran que la prevalencia de retrasos crece de `0.0029` a `0.1039` y que el `lift` se sostiene en varios periodos y estados (como `SP` con `PR-AUC = 0.1979` o `SC` con `lift = 5.77x`), pero cae a `1.05x` (`ROC-AUC = 0.5585`) en `2018-08` ante cambios de régimen operativo.
  - Esto confirma que la mejora sobre el *baseline* captura señales reales de ordenamiento cuando el contexto operativo es comparable y se degrada cuando ocurre un cambio brusco de distribución.

---

### Reproducibilidad y MLflow UI

```bash
source .venv/bin/activate

# Entrenamiento baseline y v1
python -m src.olist.models.train_late

# Iteración 2 y ablation
python ablation_late.py
python train_late_iter2.py

# Semana 7: tuning, calibración, análisis de errores y estabilidad
python tune_late_optuna.py
python calibrate_late.py
python error_analysis_week7.py
python stability_week7.py

# Interfaz de MLflow
make mlflow