import json
from datetime import datetime, timedelta, timezone

import pandas as pd

from car_price import market
from car_price.cars import comparable_prices, matching_listings


def listing(source="hatla2ee", year=2021, price=750000, gear="Automatic"):
    return {"make": "Hyundai", "model": "Elantra", "year": year, "price": price,
            "transmission": gear, "kilometers": 120000, "availability": "available",
            "source": source, "url": f"https://{source}.example/{year}/{price}", "photos": []}


def test_failed_refresh_preserves_snapshot_and_date(tmp_path, monkeypatch):
    service = market.MarketService(tmp_path, ["Hyundai"])
    stamp = service.store.save("market", [listing()])
    monkeypatch.setattr(market, "fetch_html", lambda url: (_ for _ in ()).throw(OSError("Offline")))
    result = service.refresh(force=True)
    assert result["observed_at"] == stamp
    assert result["rows"][0]["price"] == 750000
    assert "Offline" in result["error"]


def test_fresh_market_does_not_request_provider(tmp_path, monkeypatch):
    service = market.MarketService(tmp_path, [])
    service.store.save("market", [listing()])
    monkeypatch.setattr(market, "fetch_html", lambda url: (_ for _ in ()).throw(AssertionError("Unexpected request")))
    assert service.refresh()["error"] is None


def test_search_combines_sources_and_caches_success(tmp_path, monkeypatch):
    service = market.MarketService(tmp_path, ["Hyundai"])
    requested = []
    monkeypatch.setattr(market, "fetch_html", lambda url: requested.append(url) or "html")
    monkeypatch.setattr(market, "parse_cards", lambda *args, **kwargs: [listing()])
    monkeypatch.setattr(market, "parse_structured_cars", lambda html: [listing("contactcars")])
    data = pd.DataFrame([
        dict(listing(), url="https://eg.hatla2ee.com/en/car/hyundai/elantra/123"),
        dict(listing("contactcars"), url="https://www.contactcars.com/en/used-cars/hyundai-elantra/abc"),
    ])
    result = service.search("Hyundai", "Elantra", data)
    assert {row["source"] for row in result["rows"]} == {"hatla2ee", "contactcars"}
    assert requested[-1] == "https://www.contactcars.com/en/used-cars/hyundai-elantra"
    service.search("Hyundai", "Elantra", data)
    assert len(requested) == 2


def test_structured_parser_keeps_source_details_and_filters_image_urls():
    node = {"@type": "Car", "url": "https://www.contactcars.com/en/used-cars/hyundai-elantra/abc",
            "brand": {"name": "Hyundai"}, "model": "Elantra", "vehicleModelDate": "2021",
            "offers": {"price": "750,000", "priceCurrency": "EGP", "availability": "https://schema.org/OutOfStock"},
            "image": ["https://contactcars.fra1.cdn.digitaloceanspaces.com/car.jpg", "https://unknown.example/image.jpg"],
            "mileageFromOdometer": {"value": 120000}, "vehicleTransmission": "Automatic"}
    html = '<script type="application/ld+json">' + json.dumps(node) + '</script>'
    row = market.parse_structured_cars(html)[0]
    assert row["price"] == 750000
    assert row["availability"] == "unavailable"
    assert len(row["photos"]) == 1
    assert matching_listings([row], "Hyundai", "Elantra", 2021, 120000) == []


def test_comparison_excludes_other_gearbox_and_distant_years():
    rows = [listing(), listing(year=2021, price=400000, gear="Manual"), listing(year=2005, price=200000)]
    result = comparable_prices(rows, 2021, "Automatic")
    assert result["count"] == 1 and result["median"] == 750000
    assert result["exact_year"]
    assert comparable_prices(rows, 1990, "Automatic")["count"] == 0


def test_stale_and_unsupported_urls_are_not_accepted():
    stamp = (datetime.now(timezone.utc) - timedelta(days=2)).isoformat()
    assert not market.is_fresh({"observed_at": stamp})
    for url in ["http://eg.hatla2ee.com/en/car", "https://eg.hatla2ee.com:invalid/", "https://eg.hatla2ee.com.evil.example/", "https://user@eg.hatla2ee.com/"]:
        assert not market.safe_url(url, market.PROVIDER_HOSTS)


def test_detail_enriches_contact_summary_and_caches_response(tmp_path, monkeypatch):
    service = market.MarketService(tmp_path, ["Hyundai"])
    summary = dict(listing("contactcars"),
                   url="https://www.contactcars.com/en/used-cars/hyundai-elantra/abc",
                   description="Used Hyundai Elantra", transmission=None, color=None)
    requests = []
    monkeypatch.setattr(market, "fetch_html", lambda url: requests.append(url) or "html")
    detail = dict(summary, transmission="Automatic", color="Gray", body_type="Sedan")
    monkeypatch.setattr(market, "parse_structured_cars", lambda html: [detail])
    result = service.detail(summary)
    assert result["transmission"] == "Automatic"
    assert result["color"] == "Gray" and result["body_type"] == "Sedan"
    assert service.detail(summary)["color"] == "Gray"
    assert requests == [summary["url"]]


def test_failed_detail_keeps_available_listing_summary(tmp_path, monkeypatch):
    service = market.MarketService(tmp_path, [])
    summary = listing()
    monkeypatch.setattr(market, "fetch_html", lambda url: (_ for _ in ()).throw(OSError("Offline")))
    assert service.detail(summary) == summary
