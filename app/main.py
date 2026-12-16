from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(
    title="Olist Late Delivery API",
    version="1.0.0",
    description="Probabilidad de que un pedido llegue después de la fecha estimada.",
)

MODEL_CANDIDATES = [
    Path("models/late_model_v2_optuna.joblib"),
    Path("models/late_model.joblib"),
]
THRESHOLD = 0.38


def load_model():
    for candidate in MODEL_CANDIDATES:
        if candidate.exists():
            return joblib.load(candidate)
    return None


model = load_model()


class Order(BaseModel):
    customer_state: str = Field(examples=["SP"])
    seller_state: str = Field(examples=["SP"])
    category: str | None = Field(default=None, examples=["beleza_saude"])
    price: float = Field(ge=0)
    freight_value: float = Field(ge=0)
    n_items: int = Field(ge=1)
    weight_g: float | None = None
    volume_cm3: float | None = None
    freight_ratio: float = Field(ge=0)
    promised_days: float = Field(gt=0)
    distance_km: float | None = None
    same_state: int = Field(ge=0, le=1)
    purch_month: int = Field(ge=1, le=12)
    purch_dow: int = Field(ge=0, le=6)
    purch_hour: int = Field(default=12, ge=0, le=23)
    seller_prev_late: float | None = None
    seller_prev_orders: int = Field(default=0, ge=0)


def build_feature_row(o: Order) -> dict[str, object]:
    data = o.model_dump()
    data["is_weekend_purch"] = int(o.purch_dow in {5, 6})
    if o.distance_km is not None and o.distance_km > 0:
        data["promised_per_100km"] = float(o.promised_days / (o.distance_km / 100.0))
    else:
        data["promised_per_100km"] = None
    return data


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
def predict(o: Order) -> dict[str, object]:
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Modelo no encontrado en models/.",
        )
    frame = pd.DataFrame([build_feature_row(o)])
    prob = float(model.predict_proba(frame)[0, 1])
    risk = "alto" if prob >= THRESHOLD else "bajo"
    return {
        "late_probability": round(prob, 4),
        "risk": risk,
        "threshold": THRESHOLD,
    }
