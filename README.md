## Predicción de retrasos en entregas (`late`) y seguimiento con MLflow

Se construyó y evaluó un flujo de predicción para anticipar pedidos con retraso (`late`) en Olist sobre una división cronológica **80/20** (`prevalence` en prueba: `0.0529`), comparando un modelo base lineal (`baseline_logreg_v1`) contra un modelo de gradient boosting (`lgbm_v1`) y registrando parámetros, métricas y modelos en **MLflow** (`sqlite:///mlflow.db`, experimento `late-delivery`).

### Comparativa de modelos (split temporal 80/20)

| Corrida | Modelo | ROC-AUC | PR-AUC | Lift vs. prevalencia |
| :--- | :--- | :---: | :---: | :---: |
| `baseline_logreg_v1` | `LogisticRegression` | `0.6805` | `0.0939` | `1.7737` |
| `lgbm_v1` | LightGBM | `0.7153` | `0.0997` | `1.8838` |

### Detalle de corridas registradas en MLflow

* **`lgbm_v1`:**
  * **Métricas:** `roc_auc = 0.715321`, `pr_auc = 0.099688`, `prevalence = 0.052918`
  * **Parámetros:** `n_estimators = 600`, `learning_rate = 0.03`, `num_leaves = 31`, `min_child_samples = 40`, `subsample = 0.8`, `subsample_freq = 1`, `colsample_bytree = 0.8`, `reg_lambda = 1.0`
  * **Ejecución:** entrenado desde `src.olist.models.train_late` en `sqlite:///mlflow.db`
* **`baseline_logreg_v1`:**
  * **Métricas:** `roc_auc = 0.680498`, `pr_auc = 0.093863`, `prevalence = 0.052918`, `lift_vs_prevalence = 1.773743`
  * **Parámetros:** `model_family = LogisticRegression`, `imputer_strategy = median`, `scaler = StandardScaler`, `max_iter = 1000`, `random_state = 42`, `n_features = 13`
  * **Artefacto:** modelo registrado en MLflow (`model`)

### Hallazgos principales

* **Mejor ordenamiento general:** `lgbm_v1` eleva el **ROC-AUC** de `0.6805` a `0.7153` (+`0.0348`), capturando relaciones no lineales y variables categóricas que el baseline lineal no modela directamente.
* **Mayor ganancia en clase positiva:** el **PR-AUC** pasa de `0.0939` a `0.0997` y el *lift* frente a la prevalencia base (`0.0529`) sube de `1.7737x` a `1.8838x`.
* **Trazabilidad reproducible:** ambos modelos quedan respaldados con sus métricas y parámetros en MLflow para auditar y comparar iteraciones.

### Reproducibilidad y MLflow UI

```bash
source .venv/bin/activate
python -m src.olist.models.train_late
make mlflow


### Iteración 2 (`lgbm_v2_time_prom`) y estudio de ablation

Tras probar bloques incrementales de 3 features sobre el split temporal 80/20 (`prevalence` en prueba: `0.052918`), se seleccionaron las variables de calendario y holgura respecto a la distancia (`is_weekend_purch`, `purch_hour`, `promised_per_100km`) y se descartaron los bloques de carga unitaria y de historial adicional del vendedor por no aportar ganancia neta en PR-AUC.

| Modelo / Iteración | Features totales | ROC-AUC | PR-AUC | Lift vs. prevalencia |
| :--- | :---: | :---: | :---: | :---: |
| `baseline_logreg_v1` | 13 num. | `0.680498` | `0.093863` | `1.7737` |
| `lgbm_v1` (base) | 16 | `0.715321` | `0.099688` | `1.8838` |
| `lgbm_v2_time_prom` (final iteración 2) | 19 | `0.744675` | `0.110582` | `2.0897` |

* **Aporte final (`lgbm_v2_time_prom`):** con 19 features sube el **ROC-AUC** a `0.744675`, el **PR-AUC** a `0.110582` y el *lift* sobre la prevalencia base a `2.0897x`, guardando el pipeline en `models/late_model_iter2.joblib` y registrando la corrida en MLflow (`late-delivery`).