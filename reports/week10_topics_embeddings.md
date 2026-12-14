# Reporte Semana 10 — Temas NMF, Embeddings y Cruce con Retrasos

## 1. Modelado de temas (NMF, k=8) sobre reseñas negativas
- **Tema 0 (8.1%, n=876) — No recepción reportada:** *recebi, produto, nao recebi, momento recebi*. Ej.: *"Eu não recebi meu produto"*.
- **Tema 1 (6.0%, n=648) — Consta entregado sin llegar:** *entregue, produto entregue, prazo, nao entregue, consta*. Ej.: *"Meu produto não foi entregue e está constatado como entregue..."*.
- **Tema 2 (7.3%, n=794) — Aún sin recibir / en espera:** *ainda, ainda recebi, ainda chegou, aguardando*. Ej.: *"Ainda não recabi"*.
- **Tema 3 (15.6%, n=1,702) — Producto equivocado:** *comprei, recebi, dois, apenas, outro*. Ej.: *"Comprei o falcon e recebi o homem formiga"*.
- **Tema 4 (6.2%, n=675) — Queja breve / atención al cliente:** *nao, nao recebi, ainda nao, ate agora*. Ej.: *"Muito rui eles nao ciporta com o criente"*.
- **Tema 5 (14.7%, n=1,596) — Producto dañado / defectuoso / faltante:** *veio, produto veio, defeito, veio defeito, troca, faltando*. Ej.: *"O produto veio estragado"*.
- **Tema 6 (12.6%, n=1,369) — No llegó / calidad:** *chegou, produto, ainda chegou, nao chegou, qualidade*. Ej.: *"O produto não chegou"*.
- **Tema 7 (29.6%, n=3,218) — Demora y plazos de entrega:** *entrega, dia, agora, compra, nada, quero, pedido, prazo, demora*. Ej.: *"A ENTREGA FOI ESTAVA AGENDADA PARA O DIA [NUM]/[NUM]/[NUM] E HOJE JA É [NUM] E NADA DA ENTREGA."*

## 2. Cruce con retrasos y logística vs. calidad de producto
- **70.1%** de las reseñas negativas menciona entrega/retraso y **26.4%** corresponde a pedidos entregados tarde (`is_late = 1`).
- La tasa de reseña negativa es **67.2%** en pedidos tardíos frente a **21.9%** en pedidos a tiempo.
- Los retrasos y problemas de entrega dominan el volumen de quejas (especialmente Tema 7 con 29.6% y Temas 0–2 con alta mención de entrega y retraso real hasta 52.8% en Tema 2), mientras que fallas de producto/calidad o envío equivocado concentran su peso en Temas 5 y 3 con baja tasa de retraso real (5.3% y 11.0%).

## 3. TF-IDF vs. Embeddings multilingües
- **Baseline TF-IDF (1–2 n-gramas) + Logistic Regression:** F1 macro `0.8501`, PR-AUC clase negativa `0.8170`.
- **Embeddings (`paraphrase-multilingual-MiniLM-L12-v2`) + Logistic Regression:** [completar con la salida al destrabar torch/transformers o ejecutar en Colab; si no supera a TF-IDF, reportarlo explícitamente].