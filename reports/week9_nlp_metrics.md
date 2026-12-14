# Reporte Semana 9 — Clasificador Baseline de Reseñas Negativas (NLP)

## 1. Datos, definición de objetivo y split cronológico
- **Dataset:** `data/raw/olist_order_reviews_dataset.csv` (`99,224` reseñas totales; `40,977` con `review_comment_message` no nulo, equivalentes a `41.3%`).
- **Variable objetivo:** `neg = 1` si `review_score <= 2`, `0` en caso contrario (`26.58%` de reseñas negativas en el conjunto filtrado).
- **Preprocesamiento:** minúsculas, eliminación de URLs y dígitos, conservación de acentos y cedilla (`à-öø-ÿç`), y eliminación de *stopwords* en portugués (`NLTK`).
- **División temporal (sin fuga):** corte cronológico `80/20` ordenado por `review_creation_date`:
  - **Train:** `32,632` reseñas (`2016-10-02` a `2018-06-05`), tasa de `neg = 0.2764`.
  - **Test:** `8,159` reseñas (`2018-06-05` a `2018-08-31`), tasa de `neg = 0.2276`.

## 2. Desempeño del baseline (TF-IDF 1–2 n-gramas + Logistic Regression)
- **F1 macro (umbral `0.5`):** `0.8501` (`accuracy = 0.8832`).
- **PR-AUC clase negativa (`neg = 1`):** `0.8170`.
- **Detalle por clase en test (`n = 8,159`):**
  - Clase `0` (`n = 6,302`): `precision = 0.9698`, `recall = 0.8761`, `f1-score = 0.9206`.
  - Clase `1` (`n = 1,857`): `precision = 0.6833`, `recall = 0.9074`, `f1-score = 0.7796`.

## 3. Interpretación de coeficientes y señales de insatisfacción
- **Principales señales de insatisfacción (`coef > 0`):** calificaciones verbales negativas (`péssima` `3.9838`, `péssimo` `3.8610`, `ruim` `3.3413`, `insatisfeita` `2.6514`, `inferior` `2.6772`) junto con términos ligados a reclamos de compra/reembolso, falta de respuesta o espera (`comprei` `3.7443`, `dinheiro` `3.3647`, `resposta` `3.0319`, `contato` `3.0175`, `recebi` `2.9937`, `estoque` `2.8174`, `retorno` `2.7653`, `aguardando` `2.6451`, `ninguém` `2.6418`).
- **Principales señales de satisfacción/buen servicio (`coef < 0`):** entrega anticipada o ágil (`antes` `-5.3658`, `rápido` `-4.8559`, `rápida` `-4.6229`) y elogios explícitos (`parabéns` `-5.1018`, `excelente` `-5.0842`, `ótimo` `-5.0504`, `perfeito` `-4.3010`, `adorei` `-4.1609`, `amei` `-4.0971`, `satisfeito` `-3.5519`).