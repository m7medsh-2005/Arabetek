"""Deterministic cleaning only; learned imputations belong inside ML pipelines."""
from __future__ import annotations

import hashlib
import io
import json
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

DATASET_URL = "https://www.kaggle.com/datasets/ziadmahran/egypt-used-cars"
DOWNLOAD_URL = "https://www.kaggle.com/api/v1/datasets/download/ziadmahran/egypt-used-cars"
CSV_NAME = "Egypt_Used_Cars_clean.csv"
NUMERIC = ["year", "kilometers"]
CATEGORICAL = ["make", "model", "transmission", "fuel_type", "body_type", "exterior_color"]
FEATURES = NUMERIC + CATEGORICAL
GROUP_FEATURES = ["make", "model", "year", "kilometers", "transmission", "fuel_type"]
UNKNOWN = {"", "unknown", "not specified", "n/a", "na", "null", "none", "nan"}


def write_json(path: Path, value: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def fetch_dataset_csv(version: int | None = None) -> bytes:
    """Read the expected CSV from the source dataset without storing the archive."""
    url = DOWNLOAD_URL if version is None else f"{DOWNLOAD_URL}?datasetVersionNumber={version}"
    request = urllib.request.Request(url, headers={"User-Agent": "kaggle-api/1.7"})
    with urllib.request.urlopen(request, timeout=90) as response:
        payload = response.read()
    try:
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            return archive.read(CSV_NAME)
    except (zipfile.BadZipFile, KeyError) as error:
        raise RuntimeError("Kaggle did not return the expected CSV. Download it manually into data/raw.") from error


def download_data(root: Path) -> Path:
    """Store a copy of the source CSV for a local training run."""
    content = fetch_dataset_csv()
    path = root / "data/raw" / CSV_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    write_json(root / "data/raw/provenance.json", {
        "dataset": DATASET_URL, "author": "ziadmahran", "csv": CSV_NAME,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content),
        "collection_date": None, "license": "Not verified; consult the source before redistribution.",
    })
    return path


def clean_data(raw: pd.DataFrame, as_of_year: int = 2026) -> tuple[pd.DataFrame, dict]:
    missing = sorted(set(FEATURES + ["price", "condition"]) - set(raw.columns))
    if missing:
        raise ValueError(f"CSV missing required columns: {missing}")
    d = raw.copy()
    audit = {"raw_rows": len(d), "raw_columns": list(d.columns), "as_of_year": as_of_year,
             "exact_duplicate_rows": int(d.duplicated().sum()), "removals": {}}
    for column in CATEGORICAL + ["condition"]:
        text = d[column].astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
        d[column] = text.mask(text.str.lower().isin(UNKNOWN)).astype(object)
        d[column] = d[column].where(d[column].notna(), np.nan)
    for column in NUMERIC + ["price"]:
        d[column] = pd.to_numeric(d[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
    audit["unknown_or_missing_counts"] = {c: int(d[c].isna().sum()) for c in FEATURES}
    audit["numeric_parse_failures"] = {
        c: int((raw[c].notna() & d[c].isna()).sum()) for c in NUMERIC + ["price"]
    }
    if "age" in d:
        reference = d["year"] + pd.to_numeric(d["age"], errors="coerce")
        audit["age_reference_years"] = {str(k): int(v) for k, v in reference.value_counts().items()}
    # Explicit task scope: new and unspecified-condition listings are out of scope.
    keep = d["condition"].fillna("").str.casefold().eq("used")
    audit["removals"]["not_explicitly_used"] = int((~keep).sum())
    d = d.loc[keep].copy()
    keep = d.price.notna() & d.price.gt(0)
    audit["removals"]["invalid_target"] = int((~keep).sum())
    d = d.loc[keep].copy()
    keep = d.year.between(1886, as_of_year + 1) & d.year.mod(1).eq(0)
    audit["removals"]["missing_or_invalid_year"] = int((~keep).sum())
    d = d.loc[keep].copy()
    keep = d.make.notna() & d.model.notna()
    audit["removals"]["missing_make_or_model"] = int((~keep).sum())
    d = d.loc[keep].copy()
    bad_km = d.kilometers.lt(0)
    audit["negative_kilometers_set_missing"] = int(bad_km.sum())
    d.loc[bad_km, "kilometers"] = np.nan
    # Identity columns are preserved for traceability, never predictive features.
    if {"listing_id", "source"}.issubset(d):
        duplicates = d.duplicated(["source", "listing_id"], keep="first") & d.listing_id.notna()
    else:
        duplicates = d.duplicated(FEATURES + ["price"], keep="first")
    audit["removals"]["duplicate_listing"] = int(duplicates.sum())
    d = d.loc[~duplicates].reset_index(drop=True)
    # A review flag is not an assertion that an inexpensive car is an error.
    d["flag_price_below_50000"] = d.price.lt(50_000)
    q1, q3 = d.price.quantile([.25, .75])
    d["flag_price_iqr"] = (d.price < q1 - 1.5 * (q3 - q1)) | (d.price > q3 + 1.5 * (q3 - q1))
    d["flag_high_kilometers"] = d.kilometers.gt(1_000_000)
    audit["review_flags"] = {c: int(d[c].sum()) for c in d.columns if c.startswith("flag_")}
    audit["clean_rows"] = len(d)
    audit["same_spec_extra_rows"] = int(d.duplicated(GROUP_FEATURES).sum())
    # Observed quality dimensions only. Freshness cannot be inferred without timestamps.
    completeness = 100 * (1 - d[FEATURES].isna().to_numpy().mean())
    consistency = 100 * (1 - sum(audit["numeric_parse_failures"].values()) / max(len(raw) * 3, 1))
    validity = 100 * (1 - (audit["removals"]["invalid_target"] + audit["removals"]["missing_or_invalid_year"])
                      / max(len(raw), 1))
    uniqueness = 100 * (1 - audit["removals"]["duplicate_listing"] / max(len(raw), 1))
    audit["quality_score"] = {
        "observed_score": round((.30 * completeness + .25 * consistency + .20 * validity + .15 * uniqueness) / .90, 1),
        "completeness_clean_features": round(completeness, 1), "consistency_raw_numeric": round(consistency, 1),
        "validity_raw_price_year": round(validity, 1), "uniqueness_listing_keys": round(uniqueness, 1),
        "timeliness": None, "assessed_weight": .90,
        "method": "Project diagnostic; observed weights normalized. Not a production-readiness certification.",
    }
    return d, audit


def feature_frame(d: pd.DataFrame) -> pd.DataFrame:
    """One feature contract for training and inference."""
    x = d[FEATURES].copy()
    x["make_model"] = x.make.fillna("Unknown").astype(str) + "::" + x.model.fillna("Unknown").astype(str)
    return x


def specification_groups(d: pd.DataFrame) -> np.ndarray:
    """Conservative proxy grouping, without price, seller IDs or source."""
    return pd.util.hash_pandas_object(d[GROUP_FEATURES], index=False).to_numpy()
