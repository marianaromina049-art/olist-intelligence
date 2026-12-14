import re
from pathlib import Path

import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer

base_dir = Path("/home/mariana/olist-intelligence")
rev_path = base_dir / "data/raw/olist_order_reviews_dataset.csv"
orders_path = base_dir / "data/raw/olist_orders_dataset.csv"


def clean_pt_text(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.lower()
    s = s.str.replace(r"https?://\S+|www\.\S+", " ", regex=True)
    s = s.str.replace(r"\d+", " ", regex=True)
    s = s.str.replace(r"[^a-zà-öø-ÿç\s]", " ", regex=True)
    s = s.str.replace(r"\s+", " ", regex=True).str.strip()
    return s


rev = pd.read_csv(rev_path, parse_dates=["review_creation_date"])
rev = (
    rev.dropna(subset=["review_comment_message"])
    .sort_values("review_creation_date")
    .reset_index(drop=True)
)
rev["neg"] = (rev["review_score"] <= 2).astype(int)
rev["text"] = clean_pt_text(rev["review_comment_message"])
rev = rev[rev["text"].str.len() > 0].reset_index(drop=True)

cut = int(len(rev) * 0.8)
tr = rev.iloc[:cut].copy()

pt_stops = stopwords.words("portuguese")
vec = TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=5,
    max_features=60000,
    stop_words=pt_stops,
)
vec.fit(tr["text"])

neg_df = rev[rev["neg"] == 1].copy().reset_index(drop=True)
Xn = vec.transform(neg_df["text"])

n_topics = 8
nmf = NMF(n_components=n_topics, random_state=42, init="nndsvd", max_iter=400)
W = nmf.fit_transform(Xn)
terms = np.array(vec.get_feature_names_out())

print("=== 1) Temas NMF sobre reseñas negativas ===")
for k, comp in enumerate(nmf.components_):
    top_terms = ", ".join(terms[comp.argsort()[-10:][::-1]])
    print(f"Tema {k}: {top_terms}")

neg_df["topic"] = W.argmax(axis=1)
neg_df["topic_score"] = W.max(axis=1)

print("\n=== 2) Distribución por tema dominante ===")
for k, cnt in neg_df["topic"].value_counts().sort_index().items():
    print(f"Tema {k}: {cnt} ({cnt / len(neg_df):.1%})")


def anonymize_text(txt: str) -> str:
    txt = re.sub(r"\b[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}\b", "[EMAIL]", txt, flags=re.I)
    txt = re.sub(r"\b\d{2,}\b", "[NUM]", txt)
    return txt.strip()


print("\n=== 3) 3 reseñas representativas por tema (anonimizadas) ===")
for k in range(n_topics):
    sub = neg_df[neg_df["topic"] == k].sort_values("topic_score", ascending=False).head(3)
    print(f"\n--- Tema {k} ---")
    for idx, row in enumerate(sub.itertuples(), start=1):
        print(f"  [{idx}] (score={row.review_score}): {anonymize_text(row.review_comment_message)}")

orders = pd.read_csv(
    orders_path,
    parse_dates=["order_delivered_customer_date", "order_estimated_delivery_date"],
)
orders["is_late"] = (
    orders["order_delivered_customer_date"] > orders["order_estimated_delivery_date"]
).astype(int)

merged = rev.merge(orders[["order_id", "is_late"]], on="order_id", how="left")
neg_merged = merged[merged["neg"] == 1].copy()
neg_merged["topic"] = W.argmax(axis=1)

delivery_kw = re.compile(
    r"\b(atras\w*|demor\w*|prazo|entreg\w*|cheg\w*|receb\w*|correio\w*|transport\w*|aguard\w*|esper\w*)\b"
)
neg_merged["mentions_delivery"] = neg_merged["text"].str.contains(delivery_kw, regex=True)

print("\n=== 4) Cruce con retrasos y mención de entrega ===")
print(
    f"% reseñas negativas mencionando entrega/retraso: {neg_merged['mentions_delivery'].mean():.1%}"
)
print(
    f"% reseñas negativas con pedido entregado tarde: {neg_merged['is_late'].mean(skipna=True):.1%}"
)
r_late = merged.loc[merged["is_late"] == 1, "neg"].mean()
r_ontime = merged.loc[merged["is_late"] == 0, "neg"].mean()
print(f"Tasa de reseña negativa si pedido llegó tarde: {r_late:.1%}")
print(f"Tasa de reseña negativa si pedido llegó a tiempo: {r_ontime:.1%}")

print("\nResumen por tema:")
print(
    neg_merged.groupby("topic")
    .agg(
        n=("neg", "count"),
        pct_mentions_delivery=("mentions_delivery", "mean"),
        pct_actual_late=("is_late", "mean"),
    )
    .round(4)
    .to_string()
)
