"""User-facing used-car pricing, observed market dashboard and discussion page."""
from __future__ import annotations
import hashlib
import io
import json
import logging
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
from car_price.data import clean_data, fetch_dataset_csv
from car_price.market import MarketService
from car_price.modeling import split_groups
from car_price.ui import render_discussion, render_footer, render_header, render_market, render_price, render_team

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="عربيتك | سعرها وصورتها والسوق", page_icon="🚗", layout="wide")
st.html(f"<style>{(ROOT / 'assets/style.css').read_text(encoding='utf-8')}</style>")
page = st.query_params.get("page", "price")
if page not in {"price", "market", "discussion", "team"}:
    page = "price"
render_header(page)

if page == "team":
    render_team()
    render_footer()
    st.stop()

@st.cache_resource
def load_artifacts(stamps):
    model = joblib.load(ROOT / "models/best_model.joblib")
    meta = json.loads((ROOT / "models/metadata.json").read_text(encoding="utf-8"))
    catalog = json.loads((ROOT / "models/catalog.json").read_text(encoding="utf-8"))
    return model, meta, catalog

@st.cache_data
def load_data(stamp, split_stamp, runtime_dataset, as_of_year, split_rows):
    if stamp is None or split_stamp is None:
        if not runtime_dataset:
            raise ValueError("Prepare the processed CSVs with python -m car_price.cli all.")
        content = fetch_dataset_csv(runtime_dataset["version"])
        if hashlib.sha256(content).hexdigest() != runtime_dataset["sha256"]:
            raise ValueError("Source dataset does not match the saved model.")
        raw = pd.read_csv(io.BytesIO(content), dtype={"listing_id": "string", "model": "string"})
        data, _ = clean_data(raw, as_of_year)
        partitions = split_groups(data)
        if {part: len(rows) for part, rows in partitions.items()} != split_rows:
            raise ValueError("Recreated data partitions do not match the saved model.")
        fitting_rows = sorted([*partitions["train"], *partitions["validation"]])
        return data, data.iloc[fitting_rows].copy()

    data = pd.read_csv(ROOT / "data/processed/used_cars.csv", dtype={"listing_id": "string", "model": "string"}, low_memory=False)
    assignments = pd.read_csv(ROOT / "data/processed/split_assignments.csv")
    if len(assignments) != len(data):
        raise ValueError("Processed data does not match saved fitting partitions")
    return data, data.loc[assignments.partition.isin(["train", "validation"])].copy()

@st.cache_resource
def market_service(root, makes):
    service = MarketService(Path(root), list(makes))
    service.start()
    return service

required = [ROOT / f"models/{name}" for name in ["best_model.joblib", "metadata.json", "catalog.json"]]
data_path = ROOT / "data/processed/used_cars.csv"
split_path = ROOT / "data/processed/split_assignments.csv"
if not all(p.exists() for p in required):
    st.info("الخدمة بتتجهّز. بيانات العربيات غير متاحة حاليًا؛ جرّب مرة تانية لاحقًا.")
    if page == "discussion":
        st.code("python -m car_price.cli all", language="shell")
    st.stop()
try:
    stamps = tuple(p.stat().st_mtime_ns for p in required)
    with st.spinner("بنجهّز بيانات العربيات..."):
        model, meta, catalog = load_artifacts(stamps)
        data, fitting = load_data(
            data_path.stat().st_mtime_ns if data_path.exists() else None,
            split_path.stat().st_mtime_ns if split_path.exists() else None,
            meta.get("runtime_dataset"),
            meta["data_quality"]["as_of_year"],
            meta["split_rows"],
        )
        service = market_service(str(ROOT), tuple(sorted(catalog["makes"])))
except Exception:
    logging.getLogger(__name__).exception("Could not load Arabetak's startup data")
    st.error("الخدمة غير متاحة مؤقتًا. جرّب مرة تانية بعد قليل.")
    st.stop()

if page == "discussion":
    render_discussion(ROOT, meta, data, service)
elif page == "market":
    render_market(service)
else:
    render_price(model, meta, catalog, data, fitting, service, stamps)

render_footer()
