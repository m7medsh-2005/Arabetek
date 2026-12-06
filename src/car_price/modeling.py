"""Group-separated model selection, calibration and final held-out evaluation."""
from __future__ import annotations

import math
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from xgboost import XGBRegressor

from .data import CATEGORICAL, FEATURES, NUMERIC, feature_frame, specification_groups, write_json

SEED = 42


def make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
            ("scale", StandardScaler()),
        ]), NUMERIC),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown", keep_empty_features=True)),
            ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5, sparse_output=True)),
        ]), CATEGORICAL + ["make_model"]),
    ], sparse_threshold=1.0)


def candidate_models(quick: bool = False) -> dict:
    trees = 50 if quick else 180
    boosting = 100 if quick else 500
    rf = RandomForestRegressor(n_estimators=trees, max_depth=24, min_samples_leaf=2,
                               max_features=.8, n_jobs=4, random_state=SEED)
    xgb = XGBRegressor(n_estimators=boosting, max_depth=7, learning_rate=.06,
                       subsample=.85, colsample_bytree=.9, reg_lambda=10,
                       min_child_weight=5, tree_method="hist", n_jobs=4, random_state=SEED)
    algorithms = {"Median baseline": DummyRegressor(strategy="median"),
                  "Ridge (log price)": TransformedTargetRegressor(regressor=Ridge(alpha=15, solver="lsqr"),
                                                                  func=np.log1p, inverse_func=np.expm1),
                  "Random Forest": rf, "XGBoost": xgb,
                  "XGBoost (log price)": TransformedTargetRegressor(regressor=clone(xgb),
                                                                    func=np.log1p, inverse_func=np.expm1)}
    return {name: Pipeline([("preprocess", make_preprocessor()), ("regressor", estimator)])
            for name, estimator in algorithms.items()}


def predict_positive(model, x: pd.DataFrame) -> np.ndarray:
    p = np.asarray(model.predict(x), dtype=float)
    if not np.isfinite(p).all():
        raise ValueError("Model produced a non-finite price.")
    return np.maximum(p, 0)


def metrics(y, prediction) -> dict:
    y = np.asarray(y, dtype=float)
    p = np.asarray(prediction, dtype=float)
    return {"mae_egp": float(mean_absolute_error(y, p)),
            "rmse_egp": float(np.sqrt(mean_squared_error(y, p))),
            "r2": float(r2_score(y, p)),
            "mape_pct": float(np.mean(np.abs(y - p) / y) * 100),
            "within_20pct": float(np.mean(np.abs(y - p) / y <= .20) * 100)}


def split_groups(d: pd.DataFrame) -> dict[str, np.ndarray]:
    """Approximately 60/15/10/15% by groups; proportions by rows may differ."""
    groups = specification_groups(d)
    indices = np.arange(len(d))
    def split(pool, fraction, seed):
        left, right = next(GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=seed)
                           .split(pool, groups=groups[pool]))
        return pool[left], pool[right]
    development, test = split(indices, .15, SEED)
    selection, calibration = split(development, .10 / .85, SEED + 1)
    train, validation = split(selection, .15 / .75, SEED + 2)
    parts = {"train": train, "validation": validation, "calibration": calibration, "test": test}
    sets = {name: set(groups[idx]) for name, idx in parts.items()}
    for a, values in sets.items():
        for b in sets:
            if a != b and values & sets[b]:
                raise AssertionError("Specification group leaked across partitions.")
    return parts


def calibration_quantile(residuals, alpha: float = .1) -> float:
    r = np.sort(np.asarray(residuals, dtype=float))
    if not len(r) or not np.isfinite(r).all() or not 0 < alpha < 1:
        raise ValueError("Finite calibration residuals and 0 < alpha < 1 are required.")
    rank = min(math.ceil((len(r) + 1) * (1 - alpha)), len(r))
    return float(r[rank - 1])


def price_interval(predictions, q: float) -> tuple[np.ndarray, np.ndarray]:
    p = np.log1p(np.asarray(predictions))
    return np.maximum(np.expm1(p - q), 0), np.expm1(p + q)


def train_models(d: pd.DataFrame, root: Path, audit: dict, quick: bool = False, folds: int = 3) -> dict:
    if len(d) < 100 or len(np.unique(specification_groups(d))) < 20:
        raise ValueError("Need at least 100 usable rows and 20 distinct specification groups.")
    parts = split_groups(d)
    x, y, groups = feature_frame(d), d.price, specification_groups(d)
    train, validation, calibration, test = [parts[n] for n in ("train", "validation", "calibration", "test")]
    candidates = candidate_models(quick)
    comparison = []
    for name, model in candidates.items():
        print(f"Training and {folds}-fold group CV: {name}", flush=True)
        started = time.perf_counter()
        scores = -cross_val_score(model, x.iloc[train], y.iloc[train], groups=groups[train],
                                 cv=GroupKFold(n_splits=folds), scoring="neg_mean_absolute_error", n_jobs=1)
        model.fit(x.iloc[train], y.iloc[train])
        row = {"model": name, "cv_mae_egp": float(scores.mean()), "cv_std_egp": float(scores.std()),
               **metrics(y.iloc[validation], predict_positive(model, x.iloc[validation])),
               "fit_and_cv_seconds": round(time.perf_counter() - started, 2)}
        comparison.append(row)
        print(f"  CV MAE: {row['cv_mae_egp']:,.0f} EGP; validation MAE: {row['mae_egp']:,.0f} EGP", flush=True)
    table = pd.DataFrame(comparison).sort_values("cv_mae_egp").reset_index(drop=True)
    best_name = str(table.iloc[0].model)
    best = clone(candidates[best_name])
    development = np.concatenate([train, validation])
    best.fit(x.iloc[development], y.iloc[development])
    cal_predictions = predict_positive(best, x.iloc[calibration])
    residuals = np.abs(np.log1p(y.iloc[calibration].to_numpy()) - np.log1p(cal_predictions))
    q = calibration_quantile(residuals)
    prediction = predict_positive(best, x.iloc[test])
    lower, upper = price_interval(prediction, q)
    test_metrics = metrics(y.iloc[test], prediction)
    test_metrics["interval_coverage_pct"] = float(np.mean((y.iloc[test] >= lower) & (y.iloc[test] <= upper)) * 100)
    test_metrics["median_interval_width_egp"] = float(np.median(upper - lower))
    baseline = clone(candidates["Median baseline"]).fit(x.iloc[development], y.iloc[development])
    baseline_metrics = metrics(y.iloc[test], predict_positive(baseline, x.iloc[test]))
    test_metrics["mae_reduction_vs_baseline_pct"] = (1 - test_metrics["mae_egp"] / baseline_metrics["mae_egp"]) * 100
    metadata = {
        "best_model": best_name, "selection": f"Lowest mean {folds}-fold GroupKFold MAE on training only",
        "quick_mode": quick, "folds": folds, "seed": SEED,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "split_rows": {n: len(v) for n, v in parts.items()},
        "split_groups": {n: len(np.unique(groups[v])) for n, v in parts.items()},
        "final_fit_rows": len(development), "features": FEATURES + ["make_model"],
        "test_metrics": test_metrics, "baseline_test_metrics": baseline_metrics,
        "calibration": {"nominal_coverage": .9, "log_residual_quantile": q, "rows": len(calibration),
                        "method": "Finite-sample row residual quantile on separate calibration partition",
                        "limitation": "Approximate under grouped/correlated listings and market shift; no per-car coverage guarantee."},
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                     "xgboost": xgboost.__version__, "pandas": pd.__version__},
        "data_quality": audit,
        "limitations": ["Asking prices, not completed transaction prices.",
                        "Collection date unverified; supplied age is based on 2027.",
                        "No physical inspection, engine capacity, trim or accident history in the selected features.",
                        "Groups are a proxy for similar adverts, not verified vehicle identities.",
                        "Positive anomalous prices are retained and flagged; labels may contain down payments."],
    }
    root.joinpath("models").mkdir(parents=True, exist_ok=True)
    joblib.dump(best, root / "models/best_model.joblib", compress=3)
    write_json(root / "models/metadata.json", metadata)
    table.to_csv(root / "reports/model_comparison.csv", index=False)
    assignments = d[[c for c in ["listing_id", "source"] if c in d]].copy()
    assignments["group_id"] = groups.astype(str)
    assignments["partition"] = ""
    for name, idx in parts.items():
        assignments.loc[idx, "partition"] = name
    assignments.to_csv(root / "data/processed/split_assignments.csv", index=False)
    heldout = d.iloc[test][["make", "model", "year", "kilometers", "price"]].copy()
    heldout["prediction"] = prediction
    heldout["lower"] = lower
    heldout["upper"] = upper
    heldout["absolute_error"] = np.abs(heldout.price - prediction)
    heldout.to_csv(root / "reports/test_predictions.csv", index=False)
    segments = heldout.groupby("make").agg(rows=("price", "size"), mae_egp=("absolute_error", "mean"))
    segments.sort_values("rows", ascending=False).to_csv(root / "reports/brand_errors.csv")
    sensitivity = []
    for label, mask in {"All held-out listings": np.ones(len(heldout), dtype=bool),
                        "Held-out prices >= 50,000 EGP": heldout.price.to_numpy() >= 50_000,
                        "Held-out prices <= 2,000,000 EGP": heldout.price.to_numpy() <= 2_000_000}.items():
        if int(mask.sum()) >= 2:
            sensitivity.append({"segment": label, "rows": int(mask.sum()), **metrics(heldout.price.to_numpy()[mask], prediction[mask])})
    write_json(root / "reports/error_segments.json", sensitivity)
    # Input vocabulary comes only from the final fitting partition.
    catalog = {"makes": {}, "categories": {}, "ranges": {}}
    fitting = d.iloc[development]
    for make, subset in fitting.groupby("make"):
        catalog["makes"][str(make)] = {str(model): {"rows": len(rows), "min_year": int(rows.year.min()),
                                                  "max_year": int(rows.year.max())}
                                       for model, rows in subset.groupby("model")}
    for c in CATEGORICAL[2:]:
        catalog["categories"][c] = sorted(fitting[c].dropna().astype(str).unique().tolist())
    for c in NUMERIC:
        catalog["ranges"][c] = {"min": float(fitting[c].min()), "max": float(fitting[c].max()),
                                "median": float(fitting[c].median())}
    write_json(root / "models/catalog.json", catalog)
    return metadata
