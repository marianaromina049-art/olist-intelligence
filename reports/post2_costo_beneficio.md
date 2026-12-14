# Cómo predecir pedidos tardíos y cuánto dinero se ahorra (Proyecto Olist)

En e-commerce, un pedido que llega tarde no solo afecta la experiencia del cliente: también genera costos operativos, soporte y pérdida de recompra. En este proyecto construimos un modelo de machine learning (`lgbm_v2_optuna`) sobre datos de Olist para estimar qué pedidos tienen mayor riesgo de retrasarse al momento de la compra, usando validación temporal estricta sin fuga de datos y seguimiento con MLflow.

## Qué pesa en la predicción (SHAP) y dónde falla el modelo
Al explicar las predicciones con SHAP, variables como los días prometidos (`promised_days`), la estacionalidad de compra (`purch_month`), la distancia y la relación de días prometidos por cada 100 km (`promised_per_100km`) influyen de forma decisiva en el riesgo estimado. Sin embargo, el análisis de errores y estabilidad muestra retos reales:
- En meses con cambios bruscos de operación (como `2018-08`, donde la tasa de retrasos sube a `10.39%`), la capacidad de ordenamiento cae (`lift` de `1.05x`).
- El modelo suele subestimar retrasos en rutas cortas/`SP`, en pedidos con plazos prometidos aparentemente holgados o en vendedores con buen historial previo.
- Al evaluar por estado a un umbral de `0.15`, regiones con mayor dispersión o mayor tasa de alertas acumulan más falsos positivos, por lo que las alertas deben tratarse como apoyo operativo y no como castigo automático.

## De la probabilidad al ahorro: curva de costo-beneficio
Predecir probabilidades no basta para decidir: hace falta un umbral alineado con el negocio. Con supuestos explícitos (`costo de pedido tardío = 15.0`, `costo de acción preventiva = 2.0`, `efectividad = 0.40`), el umbral teórico de equilibrio es `0.3333` y el umbral que maximiza el beneficio neto en el set de prueba es `0.38`, logrando un beneficio neto de `8.00` sobre no intervenir (marcando `11` pedidos y capturando `5` tardíos de `1,021`).

La lección práctica es clara: cuando la distribución de puntuaciones es conservadora y la intervención tiene costo, un umbral más exigente protege el margen, mientras que mejorar la señal de despacho y recalibrar los supuestos económicos define cuánto valor real se captura.