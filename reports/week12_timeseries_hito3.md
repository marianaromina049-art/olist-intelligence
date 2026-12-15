# Reporte Semana 12 — Series de Tiempo con Backtesting y Cierre de HITO 3

## 1. Serie semanal de ingresos (Ene 2017 - Ago 2018)
- **Rango confiable:** 86 semanas (`W-SUN`, del `2017-01-01` al `2018-08-19`).
- **Ingreso semanal promedio:** `154,797.41` BRL.
- **Pico máximo:** `405,241.17` BRL en la semana del `2017-11-26` (Black Friday 2017).
- **Gráficas generadas:** `reports/week12_weekly_revenue.png` y `reports/week12_forecast_interval.png`.

## 2. Comparación en backtesting (`start=60, h=4, step=4`)
- **ETS con tendencia amortiguada:** `MAE = 40,401` | `sMAPE = 18.3%`.
- **Naive (último valor):** `MAE = 43,184` | `sMAPE = 19.8%`.
- **LightGBM recursivo:** `MAE = 45,078` | `sMAPE = 21.4%`.

## 3. Conclusión honesta sobre modelos simples en series cortas
Con ~86 semanas de historia y un horizonte de 4 semanas, ETS amortiguada y Naive superan a LightGBM. Con pocas observaciones semanales, múltiples rezagos y picos puntuales como el Black Friday, un modelo tabular flexible tiene mayor riesgo de sobreajuste y acumulación de error en pronóstico recursivo.

## 4. Cierre de HITO 3
- **Clasificador y temas de reseñas:** TF-IDF + LogisticRegression (`F1 macro = 0.8501`, `PR-AUC = 0.8170`) vs. MiniLM multilingüe (`PR-AUC = 0.8106`) y 8 temas NMF en reseñas negativas.
- **Segmentos con acciones:** K-Means RFM (`k=4`) sobre `customer_unique_id` (`93,358` clientes; `97.0%` compra única) con segmentos nombrados y acciones de retención/recompra.
- **Efecto del retraso con IC y limitaciones:** media `2.57` tarde vs. `4.29` a tiempo, Mann-Whitney U, bootstrap `IC95% [-1.766, -1.690]` y OLS (`HC3`) `-1.703` (`IC95% [-1.741, -1.665]`), explicando asociación vs. causalidad por confusores.
- **Backtesting de 3 modelos:** Naive, ETS amortiguada y LightGBM recursivo comparados con MAE y sMAPE y graficados con intervalo.
- **Hallazgo cruzado (logística vs. calidad):** `70.1%` de las reseñas negativas menciona entrega/retraso y `67.2%` de pedidos tarde son reseñas negativas vs. `21.9%` a tiempo, mientras que temas de producto/calidad o envío equivocado concentran la insatisfacción de entregas en plazo.
