import numpy as np
import pandas as pd
import pytest
import joblib
from car_price.data import clean_data, feature_frame, specification_groups
from car_price.modeling import candidate_models, split_groups, calibration_quantile, price_interval
from car_price.cars import evaluate_deal


@pytest.mark.parametrize("asking,category", [
    (89_999, "below"), (90_000, "near"), (100_000, "near"),
    (110_000, "near"), (110_001, "above"),
])
def test_deal_comparison_boundaries_and_difference(asking, category):
    deal = evaluate_deal(100_000, asking)
    assert deal["category"] == category
    assert deal["difference"] == asking - 100_000
    assert deal["difference_pct"] == pytest.approx((asking - 100_000) / 1000)


@pytest.mark.parametrize("prediction,asking", [
    (0, 100_000), (-1, 100_000), (np.nan, 100_000), (np.inf, 100_000),
    (100_000, 0), (100_000, -1), (100_000, np.nan), (100_000, np.inf),
])
def test_deal_rejects_invalid_prices(prediction, asking):
    with pytest.raises(ValueError):
        evaluate_deal(prediction, asking)


def sample_data(n=180):
    return pd.DataFrame({"listing_id": [str(i) for i in range(n)], "source": "test",
                         "make": ["Fiat" if i % 2 else "Hyundai" for i in range(n)],
                         "model": ["128" if i % 2 else "Elantra" for i in range(n)],
                         "year": [2000 + i % 20 for i in range(n)],
                         "kilometers": [1000 * (i // 2) for i in range(n)],
                         "price": [100_000 + i * 5000 for i in range(n)],
                         "transmission": "Manual", "fuel_type": "Benzine",
                         "body_type": "Unknown", "exterior_color": "Unknown", "condition": "Used"})


def test_cleaning_preserves_flagged_prices_and_normalizes_unknown():
    d = sample_data()
    d.loc[0, "price"] = 1000
    d.loc[1, "condition"] = "New"
    d.loc[2, "price"] = -1
    d.loc[3, "kilometers"] = -1
    d.loc[4, "year"] = 2099
    clean, audit = clean_data(d)
    assert len(clean) == len(d) - 3
    assert clean.body_type.isna().all()
    assert clean.loc[clean.listing_id.eq("0"), "flag_price_below_50000"].item()
    assert clean.loc[clean.listing_id.eq("3"), "kilometers"].isna().item()
    assert audit["removals"]["not_explicitly_used"] == 1


def test_same_spec_with_different_prices_stays_in_same_partition():
    d = sample_data()
    replica = d.iloc[:25].copy()
    replica.price *= 1.1
    replica.listing_id = "copy_" + replica.listing_id
    d = pd.concat([d, replica], ignore_index=True)
    parts = split_groups(d)
    groups = specification_groups(d)
    assert sum(len(v) for v in parts.values()) == len(d)
    seen = set()
    for indices in parts.values():
        current = set(groups[indices])
        assert not current & seen
        seen |= current
    assert all(np.array_equal(v, split_groups(d)[k]) for k, v in parts.items())


def test_pipeline_roundtrip_unseen_categories_and_no_target_leak(tmp_path):
    d, _ = clean_data(sample_data())
    x = feature_frame(d)
    assert not set(["price", "listing_id", "source", "age"]) & set(x.columns)
    model = candidate_models(quick=True)["Ridge (log price)"].fit(x, d.price)
    unseen = x.iloc[:2].copy()
    unseen["make"] = "Unseen"
    unseen["model"] = "NewModel"
    unseen["make_model"] = "Unseen::NewModel"
    unseen.loc[unseen.index[0], "kilometers"] = np.nan
    expected = model.predict(unseen)
    assert np.isfinite(expected).all()
    p = tmp_path / "model.joblib"
    joblib.dump(model, p)
    np.testing.assert_allclose(joblib.load(p).predict(unseen), expected)


def test_calibration_quantile_finite_sample_and_interval():
    assert calibration_quantile(np.arange(10), .2) == 8
    lower, upper = price_interval([100_000], .3)
    assert 0 <= lower[0] < 100_000 < upper[0]
    with pytest.raises(ValueError):
        calibration_quantile([])


def test_preprocessing_fit_uses_training_medians_only():
    d, _ = clean_data(sample_data())
    x = feature_frame(d)
    model = candidate_models(quick=True)["Ridge (log price)"].fit(x.iloc[:100], d.price.iloc[:100])
    imputer = model.named_steps["preprocess"].named_transformers_["numeric"].named_steps["imputer"]
    np.testing.assert_allclose(imputer.statistics_, x.iloc[:100][["year", "kilometers"]].median())


@pytest.fixture
def trained_app(monkeypatch, tmp_path):
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    from car_price import market
    import streamlit as st
    st.cache_resource.clear()
    class FakeMarketService:
        def __init__(self, root, makes):
            self.store = market.MarketStore(tmp_path)
            self.store.save("market", [self.listing("Hyundai", "Elantra")])
        def listing(self, make, model):
            return {"make": make, "model": model, "year": 2018, "price": 750000,
                    "kilometers": 120000, "transmission": "Automatic", "fuel_type": "Benzine",
                    "source": "hatla2ee", "url": "https://eg.hatla2ee.com/en/car/hyundai/elantra/12345",
                    "photos": [], "availability": "available", "observed_at": market.utc_now()}
        def start(self):
            pass
        def search(self, make, model, data):
            return {"rows": [self.listing(make, model)], "observed_at": market.utc_now(), "error": None}
        def detail(self, row):
            return row
        def refresh(self, force=False):
            return self.store.latest()
    monkeypatch.setattr(market, "MarketService", FakeMarketService)
    root = Path(__file__).resolve().parents[1]
    if not (root / "models/best_model.joblib").exists():
        pytest.skip("Run training before the app integration test.")
    return AppTest.from_file(str(root / "app.py"), default_timeout=60).run()


def test_app_initial_render_and_prediction(trained_app):
    app = trained_app
    assert not app.exception
    next(b for b in app.button if b.label == "شوف السعر والصور").click().run()
    assert not app.exception
    assert app.session_state["price_result"]["prediction"] > 0
    assert not any(s.label.startswith("اللون") or s.label.startswith("نوع الهيكل") for s in app.selectbox)
    assert not any(m.label.startswith("MAE") for m in app.metric)


def test_app_prediction_survives_market_source_failure(trained_app, monkeypatch):
    from car_price import market
    def unavailable(*args, **kwargs):
        raise OSError("Provider unavailable")
    monkeypatch.setattr(market.MarketService, "search", unavailable)
    app = trained_app
    next(b for b in app.button if b.label == "شوف السعر والصور").click().run()
    assert not app.exception
    assert app.session_state["price_result"]["prediction"] > 0
    assert app.session_state["price_result"]["listings"] == []


def test_app_prediction_failure_keeps_inputs_and_explains_retry(trained_app, monkeypatch):
    from car_price import ui
    def unavailable(*args, **kwargs):
        raise RuntimeError("Prediction service unavailable")
    monkeypatch.setattr(ui, "predict_positive", unavailable)
    app = trained_app
    year = app.number_input[0].value
    next(b for b in app.button if b.label == "شوف السعر والصور").click().run()
    assert not app.exception
    assert app.number_input[0].value == year
    assert "price_result" not in app.session_state
    assert any("راجع البيانات وجرب تاني" in error.value for error in app.error)


def test_discussion_page_contains_saved_evaluation(trained_app):
    app = trained_app
    app.query_params["page"] = "discussion"
    app.run()
    assert not app.exception
    assert any(m.label.startswith("MAE") for m in app.metric)


def test_app_prediction_survives_analysis_filter(trained_app):
    app = trained_app
    next(b for b in app.button if b.label == "شوف السعر والصور").click().run()
    price = app.session_state["price_result"]["prediction"]
    app.button(key="nav_market").click().run()
    app.multiselect[0].select("Hyundai").run()
    app.button(key="nav_price").click().run()
    assert not app.exception
    assert app.session_state["price_result"]["prediction"] == price


@pytest.mark.parametrize("selector", [0, 1], ids=["make", "model"])
def test_app_clears_prediction_when_car_changes(trained_app, selector):
    app = trained_app
    next(b for b in app.button if b.label == "شوف السعر والصور").click().run()
    app.selectbox[selector].select(app.selectbox[selector].options[1]).run()
    assert not app.exception
    assert "price_result" not in app.session_state


def test_app_year_is_scoped_to_selected_car(trained_app):
    app = trained_app
    app.selectbox[0].select("Hyundai").run()
    app.selectbox[1].select("Elantra").run()
    app.number_input[0].set_value(2018).run()
    app.selectbox[0].select("Fiat").run()
    app.selectbox[1].select("128").run()
    assert not app.exception
    assert app.number_input[0].value != 2018
    app.selectbox[1].select("124").run()
    assert 1972 <= app.number_input[0].value <= 1977


def test_app_keeps_submitted_specifications_until_recalculation(trained_app):
    app = trained_app
    app.selectbox[0].select("Hyundai").run()
    app.selectbox[1].select("Elantra").run()
    app.number_input[0].set_value(2018).run()
    next(b for b in app.button if b.label == "شوف السعر والصور").click().run()
    price = app.session_state["price_result"]["prediction"]
    app.number_input[0].set_value(2019).run()
    assert app.session_state["price_result"]["prediction"] == price
    assert app.session_state["price_result"]["year"] == 2018
    assert any("سنة 2018" in caption.value for caption in app.caption)
    next(b for b in app.button if b.label == "شوف السعر والصور").click().run()
    assert not app.exception
    assert app.session_state["price_result"]["year"] == 2019


def test_app_deal_reuses_prediction_without_model_or_market_requests(trained_app, monkeypatch):
    from car_price import ui, market
    app = trained_app
    assert not any(button.label == "قيّم الصفقة" for button in app.button)
    next(b for b in app.button if b.label == "شوف السعر والصور").click().run()
    prediction = app.session_state["price_result"]["prediction"]
    calls = []
    def unexpected_request(*args, **kwargs):
        calls.append(True)
        raise AssertionError("Deal comparison must reuse the saved prediction")
    monkeypatch.setattr(ui, "predict_positive", unexpected_request)
    monkeypatch.setattr(market.MarketService, "search", unexpected_request)
    field = next(n for n in app.number_input if n.label == "السعر المطلوب من البائع (جنيه)")
    for factor, category in [(0.8, "below"), (1.0, "near"), (1.2, "above")]:
        app.number_input(key=field.key).set_value(round(prediction * factor)).run()
        next(b for b in app.button if b.label == "قيّم الصفقة").click().run()
        assert not app.exception
        assert app.session_state["price_result"]["prediction"] == prediction
        assert app.session_state["price_result"]["deal"]["category"] == category
    assert calls == []


def test_app_deal_empty_price_clears_previous_assessment(trained_app):
    app = trained_app
    next(b for b in app.button if b.label == "شوف السعر والصور").click().run()
    next(b for b in app.button if b.label == "قيّم الصفقة").click().run()
    assert not app.exception
    assert "deal" not in app.session_state["price_result"]
    assert any("اكتب السعر المطلوب" in warning.value for warning in app.warning)
    field = next(n for n in app.number_input if n.label == "السعر المطلوب من البائع (جنيه)")
    app.number_input(key=field.key).set_value(750_000).run()
    next(b for b in app.button if b.label == "قيّم الصفقة").click().run()
    assert "deal" in app.session_state["price_result"]
    app.number_input(key=field.key).set_value(None).run()
    next(b for b in app.button if b.label == "قيّم الصفقة").click().run()
    assert not app.exception
    assert "deal" not in app.session_state["price_result"]


def test_app_deal_keeps_saved_specs_and_resets_on_new_prediction(trained_app):
    app = trained_app
    next(b for b in app.button if b.label == "شوف السعر والصور").click().run()
    year = app.session_state["price_result"]["year"]
    field = next(n for n in app.number_input if n.label == "السعر المطلوب من البائع (جنيه)")
    app.number_input(key=field.key).set_value(750_000).run()
    next(b for b in app.button if b.label == "قيّم الصفقة").click().run()
    deal = app.session_state["price_result"]["deal"].copy()
    app.button(key="nav_team").click().run()
    assert not app.exception
    assert app.query_params["page"] == ["team"]
    app.button(key="nav_price").click().run()
    assert app.session_state["price_result"]["deal"] == deal
    app.button(key="nav_market").click().run()
    app.button(key="nav_price").click().run()
    assert app.session_state["price_result"]["deal"] == deal
    app.number_input[0].set_value(year - 1).run()
    assert app.session_state["price_result"]["deal"] == deal
    assert any(f"سنة {year}" in caption.value and "بنقارن سعر البائع" in caption.value for caption in app.caption)
    next(b for b in app.button if b.label == "شوف السعر والصور").click().run()
    assert not app.exception
    assert app.session_state["price_result"]["year"] == year - 1
    assert "deal" not in app.session_state["price_result"]
