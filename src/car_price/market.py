"""Public listing observations, with independent freshness and daily snapshots."""
from __future__ import annotations

import json
import logging
import re
import sqlite3
import threading
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urlparse

import pandas as pd
from bs4 import BeautifulSoup

HOME = "https://eg.hatla2ee.com/en/car"
DAILY_SECONDS = 24 * 60 * 60
LOG = logging.getLogger(__name__)
IMAGE_HOSTS = {"legion-images.hatla2ee.com", "contactcars.fra1.cdn.digitaloceanspaces.com"}
PROVIDER_HOSTS = {"eg.hatla2ee.com", "www.contactcars.com"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def normalized(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).casefold())


def safe_url(value: str, hosts: set[str]) -> bool:
    try:
        parsed = urlparse(str(value))
        return parsed.scheme == "https" and parsed.hostname in hosts and not parsed.username and parsed.port in (None, 443)
    except ValueError:
        return False


def fetch_html(url: str) -> str:
    """Read only supported public pages; never follow a redirect to another host."""
    if not safe_url(url, PROVIDER_HOSTS):
        raise ValueError("Unsupported public listing URL")

    class ProviderRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            if not safe_url(newurl, PROVIDER_HOSTS):
                raise ValueError("Unsupported provider redirect")
            return super().redirect_request(req, fp, code, msg, headers, newurl)

    request = urllib.request.Request(url, headers={"User-Agent": "EgyptCarResearch/1.0 (public university project)", "Accept-Language": "en"})
    with urllib.request.build_opener(ProviderRedirect()).open(request, timeout=15) as response:
        return response.read(4_000_000).decode("utf-8", "replace")


def _number(value) -> float | None:
    try:
        number = float(str(value).replace(",", ""))
        return number if 0 <= number < float("inf") else None
    except (TypeError, ValueError):
        return None


def _canonical_make(value: str, makes: list[str]) -> str:
    key = normalized(value)
    if key == "mercedes":
        key = "mercedesbenz"
    return next((make for make in makes if normalized(make) == key), value)


def _photos(values) -> list[str]:
    if isinstance(values, str):
        values = [values]
    return list(dict.fromkeys(v for v in (values or []) if isinstance(v, str) and safe_url(v, IMAGE_HOSTS)))[:12]


def parse_cards(html: str, base_url: str = HOME, makes: list[str] | None = None) -> list[dict]:
    """Parse visible Hatla2ee cards, excluding adverts without a full EGP price."""
    soup = BeautifulSoup(html, "html.parser")
    results = {}
    for card in soup.select("div.card"):
        link = next((a for a in card.select("a[href]") if re.fullmatch(r"/en/car/[^/]+/[^/]+/\d+", a["href"])), None)
        content = card.select_one('[data-slot="card-content"]')
        if link is None or content is None:
            continue
        text = content.get_text(" ", strip=True)
        price_match = re.search(r"([\d,]+)\s*EGP", text)
        year_match = re.search(r"\b((?:19|20)\d{2})\b", text)
        if not price_match or not year_match:
            continue
        price = _number(price_match[1])
        if price is None or price < 50_000 or re.search(r"down\s*payment|deposit|installment only", text, re.I):
            continue
        path = link["href"].split("/")
        brand_link = card.find("a", href=f"/en/car/{path[3]}")
        model_link = card.find("a", href=f"/en/car/{path[3]}/{path[4]}")
        make = brand_link.get_text(" ", strip=True) if brand_link else path[3].replace("-", " ").title()
        model = model_link.get_text(" ", strip=True) if model_link else path[4].replace("-", " ").title()
        km_match = re.search(r"([\d,]+)\s*KM", text, re.I)
        location = card.find("a", href=re.compile(r"/en/car/city/"))
        url = urljoin(base_url, link["href"])
        transmission = "Automatic" if "Automatic" in text else "Manual" if "Manual" in text else None
        fuel = next((f for f in ["Natural Gas", "Benzine", "Diesel", "Electric", "Hybrid"] if f in text), None)
        results[url] = {
            "url": url, "listing_id": path[-1], "source": "hatla2ee", "make": _canonical_make(make, makes or []),
            "model": model, "year": int(year_match[1]), "price": price, "currency": "EGP",
            "kilometers": _number(km_match[1]) if km_match else None, "transmission": transmission,
            "fuel_type": fuel, "location": location.get_text(" ", strip=True) if location else None,
            "photos": _photos([img.get("src") for img in link.find_all("img")]),
            "availability": "observed", "observed_at": utc_now(), "description": None,
        }
    return list(results.values())


def parse_structured_cars(html: str) -> list[dict]:
    """Use published Car/Product structured data; deactivated ads never count as live."""
    soup = BeautifulSoup(html, "html.parser")
    nodes = []

    def visit(value):
        if isinstance(value, dict):
            nodes.append(value)
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    for script in soup.find_all("script", type="application/ld+json"):
        try:
            visit(json.loads(script.get_text()))
        except (ValueError, TypeError):
            continue
    references = {n["@id"]: n for n in nodes if "@id" in n and len(n) > 1}
    results = {}
    for node in nodes:
        types = node.get("@type", [])
        if "Car" not in ([types] if isinstance(types, str) else types):
            continue
        offer = node.get("offers", {})
        if isinstance(offer, list):
            offer = offer[0] if offer else {}
        price = _number(offer.get("price"))
        if price is None or price <= 0 or offer.get("priceCurrency") != "EGP":
            continue
        url = node.get("url", "")
        if not safe_url(url, PROVIDER_HOSTS):
            continue
        brand = node.get("brand", {})
        make = brand.get("name", "") if isinstance(brand, dict) else str(brand)
        model = node.get("model", "")
        if isinstance(model, dict):
            model = references.get(model.get("@id"), {}).get("model", "")
        year = _number(node.get("vehicleModelDate", node.get("productionDate")))
        if not make or not model or year is None:
            continue
        place = offer.get("availableAtOrFrom", {})
        availability = offer.get("availability", "").split("/")[-1]
        results[url] = {
            "url": url, "listing_id": node.get("sku", url.rstrip("/").split("/")[-1]),
            "source": "hatla2ee" if "hatla2ee" in url else "contactcars", "make": make, "model": str(model),
            "year": int(year), "price": price, "currency": "EGP", "photos": _photos(node.get("image")),
            "kilometers": _number(node.get("mileageFromOdometer", {}).get("value")),
            "transmission": node.get("vehicleTransmission"), "fuel_type": node.get("fuelType"),
            "color": node.get("color"), "body_type": node.get("bodyType"), "trim": node.get("vehicleConfiguration"),
            "location": place.get("name"), "description": str(node.get("description", ""))[:2500],
            "availability": "unavailable" if availability in {"OutOfStock", "Discontinued", "SoldOut"} else "available" if availability == "InStock" else "unknown",
            "observed_at": utc_now(),
        }
    # ItemPage dates describe the advert; these are distinct from our observation time.
    for node in nodes:
        if node.get("@type") == "ItemPage":
            for result in results.values():
                if result["url"] == node.get("url"):
                    result.update(published_at=node.get("datePublished"), modified_at=node.get("dateModified"))
    return list(results.values())


class MarketStore:
    """SQLite snapshots separate live observations from immutable model training data."""

    def __init__(self, root: Path):
        self.path = root / "data/market/observations.sqlite3"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS snapshots(scope TEXT, observed_at TEXT, rows INTEGER,
                    PRIMARY KEY(scope, observed_at));
                CREATE TABLE IF NOT EXISTS listings(scope TEXT, observed_at TEXT, url TEXT, payload TEXT,
                    PRIMARY KEY(scope, observed_at, url));
                CREATE TABLE IF NOT EXISTS status(scope TEXT PRIMARY KEY, attempted_at TEXT, error TEXT);
            """)

    def connect(self):
        return sqlite3.connect(self.path, timeout=20)

    def save(self, scope: str, listings: list[dict]) -> str:
        if not listings:
            raise ValueError("No valid public listings returned; retained previous snapshot")
        stamp = utc_now()
        rows = {row["url"]: dict(row, observed_at=stamp) for row in listings}
        with self.connect() as db:
            db.execute("INSERT OR REPLACE INTO snapshots VALUES(?,?,?)", (scope, stamp, len(rows)))
            db.executemany("INSERT OR REPLACE INTO listings VALUES(?,?,?,?)", [(scope, stamp, url, json.dumps(row, ensure_ascii=False)) for url, row in rows.items()])
            db.execute("INSERT OR REPLACE INTO status VALUES(?,?,NULL)", (scope, stamp))
        return stamp

    def latest(self, scope: str = "market") -> dict:
        with self.connect() as db:
            run = db.execute("SELECT observed_at,rows FROM snapshots WHERE scope=? ORDER BY observed_at DESC LIMIT 1", (scope,)).fetchone()
            status = db.execute("SELECT attempted_at,error FROM status WHERE scope=?", (scope,)).fetchone()
            rows = db.execute("SELECT payload FROM listings WHERE scope=? AND observed_at=?", (scope, run[0])).fetchall() if run else []
        return {"observed_at": run[0] if run else None, "rows": [json.loads(row[0]) for row in rows],
                "last_attempt": status[0] if status else None, "error": status[1] if status else None}

    def failed(self, scope: str, error: Exception) -> None:
        with self.connect() as db:
            db.execute("INSERT OR REPLACE INTO status VALUES(?,?,?)", (scope, utc_now(), str(error)[:300]))

    def history(self) -> pd.DataFrame:
        with self.connect() as db:
            rows = db.execute("SELECT observed_at,payload FROM listings WHERE scope='market' ORDER BY observed_at").fetchall()
        return pd.DataFrame([dict(json.loads(payload), observed_at=stamp) for stamp, payload in rows])


def is_fresh(snapshot: dict, seconds: int = DAILY_SECONDS) -> bool:
    if not snapshot.get("observed_at"):
        return False
    return (datetime.now(timezone.utc) - datetime.fromisoformat(snapshot["observed_at"])).total_seconds() < seconds


class MarketService:
    """Bounded public requests, daily background refresh, cached model-specific searches."""

    def __init__(self, root: Path, makes: list[str]):
        self.store = MarketStore(root)
        self.makes = makes
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = None

    def refresh(self, force: bool = False) -> dict:
        with self.lock:
            previous = self.store.latest()
            if not force and is_fresh(previous):
                return previous
            try:
                rows, errors = [], []
                try:
                    html = fetch_html(HOME)
                    rows.extend(parse_cards(html, makes=self.makes))
                    soup = BeautifulSoup(html, "html.parser")
                    # Follow only pagination links actually published by this page.
                    links = list(dict.fromkeys(a["href"] for a in soup.select("a[href]") if re.fullmatch(r"/en/car/page/[23]", a["href"])))
                    for link in links[:2]:
                        rows.extend(parse_cards(fetch_html(urljoin(HOME, link)), makes=self.makes))
                except Exception as error:
                    errors.append(str(error))
                try:
                    rows.extend(parse_structured_cars(fetch_html("https://www.contactcars.com/en/used-cars")))
                except Exception as error:
                    errors.append(str(error))
                rows = [row for row in rows if row.get("availability") != "unavailable"]
                if not rows:
                    raise ValueError("No valid market listings: " + "; ".join(errors))
                self.store.save("market", rows)
            except Exception as error:
                LOG.warning("Market refresh failed: %s", error)
                self.store.failed("market", error)
            return self.store.latest()

    def search(self, make: str, model: str, data: pd.DataFrame) -> dict:
        scope = f"car:v2:{normalized(make)}:{normalized(model)}"
        with self.lock:
            previous = self.store.latest(scope)
            if is_fresh(previous):
                return previous
            matches = data[(data.make.map(normalized) == normalized(make)) & (data.model.map(normalized) == normalized(model))]
            candidates = matches.loc[matches.source.eq("hatla2ee"), "url"].dropna()
            try:
                rows = []
                if len(candidates):
                    try:
                        url = str(candidates.iloc[0]).rsplit("/", 1)[0]
                        rows = parse_cards(fetch_html(url), base_url=url, makes=self.makes)
                    except Exception as error:
                        LOG.info("Car source unavailable: %s", error)
                contact = matches.loc[matches.source.eq("contactcars"), "url"].dropna()
                if len(contact):
                    try:
                        contact_url = str(contact.iloc[0]).rsplit("/", 1)[0]
                        rows.extend(parse_structured_cars(fetch_html(contact_url)))
                    except Exception as error:
                        LOG.info("Additional car source unavailable: %s", error)
                rows = [row for row in rows if normalized(_canonical_make(row["make"], self.makes)) == normalized(make)
                        and normalized(row["model"]) == normalized(model) and row["availability"] != "unavailable" and row["price"] >= 50_000]
                if rows:
                    self.store.save(scope, rows)
                else:
                    raise ValueError("No matching active public listings found")
            except Exception as error:
                self.store.failed(scope, error)
            return self.store.latest(scope)

    def detail(self, listing: dict) -> dict:
        scope = f"detail:{listing['url']}"
        previous = self.store.latest(scope)
        if is_fresh(previous):
            return dict(listing, **previous["rows"][0])
        try:
            rows = parse_structured_cars(fetch_html(listing["url"]))
            match = next((row for row in rows if row["url"] == listing["url"]), None)
            if match:
                # Detail pages publish fields omitted by the search-page summary.
                enriched = dict(listing, **{key: value for key, value in match.items()
                                            if value is not None and value != "" and value != []})
                self.store.save(scope, [enriched])
                return self.store.latest(scope)["rows"][0]
            return listing
        except Exception:
            return listing

    def start(self) -> None:
        if self.thread and self.thread.is_alive():
            return

        def worker():
            while not self.stop.is_set():
                snapshot = self.store.latest()
                attempted = snapshot.get("last_attempt")
                retry_ready = not attempted or time.time() - datetime.fromisoformat(attempted).timestamp() >= 3600
                if not is_fresh(snapshot) and retry_ready:
                    self.refresh()
                self.stop.wait(300)

        self.thread = threading.Thread(target=worker, name="daily-car-market", daemon=True)
        self.thread.start()
