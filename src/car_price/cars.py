"""User-facing car profiles and comparable listings without altering the trained model."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .market import normalized

TRANSLATIONS = {
    "Automatic": "أوتوماتيك", "Manual": "مانيوال", "Benzine": "بنزين", "Gasoline": "بنزين",
    "Gas": "بنزين", "Diesel": "ديزل", "Electric": "كهرباء", "Hybrid": "هايبرد",
    "Natural Gas": "غاز طبيعي", "Unknown": "غير متاح", "Sedan": "سيدان", "SUV": "SUV",
    "Hatchback": "هاتشباك", "Coupe": "كوبيه", "Convertible": "كابريو", "Pickup": "بيك أب",
    "MiniVans": "ميني فان", "Used": "مستعملة", "Black": "أسود", "White": "أبيض",
    "Silver": "فضي", "Grey": "رمادي", "Gray": "رمادي", "Red": "أحمر", "Blue": "أزرق",
    "Green": "أخضر", "Brown": "بني", "Other": "غير محدد", "Cash": "كاش",
    "Cash or Installments": "كاش أو تقسيط", "Not specified": "غير متاح",
}

DEAL_TOLERANCE = 0.10


def evaluate_deal(prediction: float, asking_price: float) -> dict:
    """Compare an asking price with a saved prediction; ±10% is a UI rule."""
    if not np.isfinite(prediction) or prediction <= 0:
        raise ValueError("Prediction must be finite and positive")
    if not np.isfinite(asking_price) or asking_price <= 0:
        raise ValueError("Asking price must be finite and positive")
    difference = float(asking_price - prediction)
    if asking_price < prediction * (1 - DEAL_TOLERANCE):
        category = "below"
    elif asking_price > prediction * (1 + DEAL_TOLERANCE):
        category = "above"
    else:
        category = "near"
    return {"category": category, "asking_price": float(asking_price),
            "difference": difference, "difference_pct": difference / prediction * 100}


def translate(value) -> str:
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return "غير متاح"
    return TRANSLATIONS.get(str(value), str(value))


def car_rows(data: pd.DataFrame, make: str, model: str) -> pd.DataFrame:
    return data[(data.make.map(normalized) == normalized(make)) & (data.model.map(normalized) == normalized(model))]


def common_value(rows: pd.DataFrame, name: str, default=None):
    values = rows[name].dropna().mode() if name in rows else pd.Series(dtype=object)
    return values.iloc[0] if len(values) else default


def input_record(rows: pd.DataFrame, make: str, model: str, year: int, kilometers: int,
                 transmission: str, fuel: str | None = None) -> tuple[pd.DataFrame, str]:
    """Fuel defaults to the observed fitting-data mode; color and body are missing."""
    subset = rows[rows.transmission.eq(transmission) & rows.year.eq(year)]
    if subset.empty:
        subset = rows[rows.transmission.eq(transmission)]
    if subset.empty:
        subset = rows
    inferred = common_value(subset, "fuel_type", "Benzine")
    selected_fuel = fuel or inferred
    return pd.DataFrame([{
        "make": make, "model": model, "year": year, "kilometers": kilometers,
        "transmission": transmission, "fuel_type": selected_fuel, "body_type": np.nan, "exterior_color": np.nan,
    }]), str(selected_fuel)


def matching_listings(listings: list[dict], make: str, model: str, year: int, kilometers: int) -> list[dict]:
    rows = [r for r in listings if normalized(r.get("make", "")) == normalized(make)
            and normalized(r.get("model", "")) == normalized(model) and r.get("availability") != "unavailable"]
    return sorted(rows, key=lambda row: (abs(row["year"] - year),
                                        abs(row["kilometers"] - kilometers) if row.get("kilometers") is not None else float("inf")))


def comparable_prices(listings: list[dict], year: int, transmission: str) -> dict:
    """Compare only the chosen year/gearbox, or explicitly labeled nearby years."""
    rows = [r for r in listings if r.get("availability") != "unavailable" and r.get("transmission") in (None, transmission)]
    exact = [r for r in rows if r["year"] == year]
    chosen = exact or [r for r in rows if abs(r["year"] - year) <= 2]
    if not chosen:
        return {"count": 0}
    prices = np.array([r["price"] for r in chosen], dtype=float)
    return {"count": len(chosen), "median": float(np.median(prices)), "low": float(np.quantile(prices, .25)),
            "high": float(np.quantile(prices, .75)), "exact_year": bool(exact),
            "min_year": min(r["year"] for r in chosen), "max_year": max(r["year"] for r in chosen)}
