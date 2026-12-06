"""User-facing used-car pricing, observed market dashboard and discussion page."""
from __future__ import annotations
import json
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
from car_price.market import MarketService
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
def load_data(stamp, split_stamp):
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
if not all(p.exists() for p in required + [data_path, split_path]):
    st.info("الخدمة بتتجهّز. بيانات العربيات غير متاحة حاليًا؛ جرّب مرة تانية لاحقًا.")
    if page == "discussion":
        st.code("python -m car_price.cli all", language="shell")
    st.stop()
try:
    stamps = tuple(p.stat().st_mtime_ns for p in required)
    with st.spinner("بنجهّز بيانات العربيات..."):
        model, meta, catalog = load_artifacts(stamps)
        data, fitting = load_data(data_path.stat().st_mtime_ns, split_path.stat().st_mtime_ns)
        service = market_service(str(ROOT), tuple(sorted(catalog["makes"])))
except Exception as error:
    st.error("الخدمة غير متاحة مؤقتًا. جرّب مرة تانية بعد قليل.")
    if page == "discussion":
        st.exception(error)
    st.stop()

if page == "discussion":
    render_discussion(ROOT, meta, data, service)
elif page == "market":
    render_market(service)
else:
    render_price(model, meta, catalog, data, fitting, service, stamps)

render_footer()
