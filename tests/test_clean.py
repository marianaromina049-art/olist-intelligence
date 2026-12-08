import pandas as pd
import pytest

from src.olist.data.clean import (
    add_late_flag,
    clean_orders_pipeline,
    filter_delivered_orders,
    parse_dates,
)


def make_synthetic_orders() -> pd.DataFrame:
    """Crea un DataFrame sintético con casos a tiempo, tardío, cancelado y sin entrega."""
    return pd.DataFrame(
        {
            "order_id": ["on_time", "late_order", "canceled_order", "missing_delivery"],
            "order_status": ["delivered", "delivered", "canceled", "delivered"],
            "order_purchase_timestamp": ["2024-01-01 10:00:00"] * 4,
            "order_approved_at": ["2024-01-01 11:00:00"] * 4,
            "order_delivered_carrier_date": ["2024-01-02 09:00:00"] * 4,
            "order_delivered_customer_date": [
                "2024-01-10 12:00:00",  # A tiempo (estimado: 2024-01-15)
                "2024-01-20 12:00:00",  # Tardío (+5 días vs 2024-01-15)
                "2024-01-05 12:00:00",  # Cancelado (debe excluirse)
                None,  # Sin fecha de entrega (debe excluirse)
            ],
            "order_estimated_delivery_date": ["2024-01-15 23:59:59"] * 4,
        }
    )


def test_parse_dates_converts_columns_to_datetime() -> None:
    raw_df = make_synthetic_orders()
    parsed = parse_dates(raw_df)

    assert pd.api.types.is_datetime64_any_dtype(parsed["order_delivered_customer_date"])
    assert pd.api.types.is_datetime64_any_dtype(parsed["order_estimated_delivery_date"])


def test_filter_delivered_orders_excludes_canceled_and_missing_delivery() -> None:
    parsed = parse_dates(make_synthetic_orders())
    filtered = filter_delivered_orders(parsed).set_index("order_id")

    assert list(filtered.index) == ["on_time", "late_order"]
    assert "canceled_order" not in filtered.index
    assert "missing_delivery" not in filtered.index


def test_add_late_flag_identifies_on_time_and_late_orders() -> None:
    parsed = parse_dates(make_synthetic_orders())
    flagged = add_late_flag(parsed).set_index("order_id")

    assert flagged.loc["on_time", "late"] == 0
    assert flagged.loc["late_order", "late"] == 1
    assert set(flagged.index) == {"on_time", "late_order"}


def test_clean_orders_pipeline_adds_delay_days_accurately() -> None:
    cleaned = clean_orders_pipeline(make_synthetic_orders()).set_index("order_id")

    assert cleaned.loc["on_time", "delay_days"] < 0
    assert cleaned.loc["late_order", "delay_days"] == pytest.approx(4.5, rel=1e-2)
    assert len(cleaned) == 2
