# Model Card — Predicción de entregas tardías (`late = 1`) al momento de la compra

## 1. Definición del problema
* **Objetivo:** Predecir, en el instante de la compra (`order_purchase_timestamp`), si un pedido llegará después de la fecha estimada de entrega (`late = 1`).
* **Naturaleza del problema:** Clasificación binaria desbalanceada (tasa global de retraso de `8.11%` sobre 96,470 pedidos limpios).
* **Métricas principales:** **PR-AUC** (métrica primaria por desbalance de clases) y **ROC-AUC**, evaluadas frente a la prevalencia real en el conjunto de prueba (`5.29%`).

## 2. Estrategia de partición (Split temporal 80/20)
* **Orden cronológico estricto:** Los pedidos se ordenaron por `order_purchase_timestamp` y se cortaron en el percentil 80 (`2018-05-26 18:17:10.200000`), evitando cualquier partición aleatoria (`train_test_split`).
* **Train (80% más antiguo):** 77,176 pedidos (`2016-09-15` a `2018-05-26`) con tasa de retraso del `8.82%`.
* **Test (20% más reciente):** 19,294 pedidos (`2018-05-26` a `2018-08-29`) con prevalencia de retraso del `5.29%`.

## 3. Resultados de los baselines en `test`
| Modelo / Referencia | ROC-AUC | PR-AUC | Prevalencia en test |
| :--- | :---: | :---: | :---: |
| Baseline A: Regla simple (`distance_km > 880.5 km`) | 0.4828 | 0.0515 | 0.0529 |
| Baseline B: `LogisticRegression` (imputación mediana + `StandardScaler`) | 0.6805 | 0.0939 | 0.0529 |
| Referencia aleatoria (prevalencia en test) | 0.5000 | 0.0529 | 0.0529 |

* **Hallazgo clave:** Una regla heurística basada únicamente en distancia (`distance_km > 880.5 km`) no supera el azar (`PR-AUC = 0.0515`). La regresión logística estandarizada captura señal real (`ROC-AUC = 0.6805`, `PR-AUC = 0.0939`, ~1.77x la prevalencia base) y establece el piso mínimo que todo modelo posterior debe superar.

## 4. Control anti-fuga de datos y limitación conocida (`seller_prev_late`)
* **Variables permitidas al momento de la compra:** `price`, `freight_value`, `n_items`, `weight_g`, `volume_cm3`, `freight_ratio`, `promised_days`, `distance_km`, `same_state`, `purch_month`, `purch_dow`, `seller_prev_late` y `seller_prev_orders`. Se excluyen fechas posteriores a la compra (aprobación, despacho al transportista, entrega real), estado final del pedido y reseñas.
* **Limitación de `seller_prev_late`:** Esta variable calcula la tasa histórica de retrasos del vendedor mediante `.shift().expanding().mean()` ordenado por `order_purchase_timestamp`. Sin embargo, incluye el resultado (`late`) de pedidos anteriores cuya entrega real pudo ocurrir *después* de la fecha de compra del pedido actual.
* **Mitigación prevista:** En iteraciones posteriores se calculará una versión estricta punto-en-el-tiempo (*point-in-time*) que solo considere pedidos previos cuya `order_delivered_customer_date` sea anterior o igual al `order_purchase_timestamp` del pedido evaluado.
