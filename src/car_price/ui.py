"""Pricing and observations for users; model evidence in a separate discussion view."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from html import escape
from pathlib import Path
from zoneinfo import ZoneInfo
from urllib.parse import urlparse
import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components
from streamlit.errors import StreamlitSecretNotFoundError
from .cars import car_rows, common_value, comparable_prices, evaluate_deal, input_record, matching_listings, translate
from .data import feature_frame
from .market import IMAGE_HOSTS, MarketService, is_fresh, safe_url
from .modeling import predict_positive, price_interval


def local_date(value: str | None) -> str:
    if not value:
        return "لسه مفيش تحديث ناجح"
    try:
        return datetime.fromisoformat(value).astimezone(ZoneInfo("Africa/Cairo")).strftime("%d/%m/%Y · %I:%M %p")
    except (ValueError, TypeError):
        return "تاريخ غير متاح"


def navigate(page: str) -> None:
    st.query_params["page"] = page


def render_header(page: str) -> None:
    with st.container(key="topbar"):
        technical, team, market, price, brand = st.columns([.6, 1.3, 1.8, 1.8, 5], vertical_alignment="center")
    with technical:
        st.html('''<a class="tech-link" href="?page=discussion" target="_self" aria-label="تفاصيل المشروع والمناقشة" title="تفاصيل المشروع والمناقشة" style="display:grid;place-items:center;width:46px;height:46px;border:1px solid var(--line);border-radius:12px;color:var(--forest);background:var(--surface)"><span aria-hidden="true" style="font-size:26px">⚗</span></a>''')
    with team:
        st.button("التيم", icon=":material/groups:", key="nav_team", type="primary" if page == "team" else "secondary", on_click=navigate, args=("team",), width="stretch")
    with market:
        st.button("نبض السوق", icon=":material/monitoring:", key="nav_market", type="primary" if page == "market" else "secondary", on_click=navigate, args=("market",), width="stretch")
    with price:
        st.button("سعر عربيتك", icon=":material/directions_car:", key="nav_price", type="primary" if page == "price" else "secondary", on_click=navigate, args=("price",), width="stretch")
    with brand:
        st.html('<div class="brand"><span class="brand-mark" aria-hidden="true">ع</span><div><div class="brand-name">عربيتك</div><div class="brand-note">سعر واضح. قرار أهدى.</div></div></div>')


def hero(eyebrow: str, title: str, description: str) -> None:
    st.html(f'<section class="hero"><span class="eyebrow">{escape(eyebrow)}</span><h1>{escape(title)}</h1><p>{escape(description)}</p></section>')


def render_team() -> None:
    hero("فريق المشروع", "تيم عربيتك.", "أعضاء فريق مشروع تحليل وتوقع أسعار العربيات المستعملة في مصر.")
    try:
        configured_names = st.secrets.get("team", {}).get("members", [])
    except StreamlitSecretNotFoundError:
        configured_names = []
    members = [name.strip() for name in configured_names if isinstance(name, str) and name.strip()]
    if not members:
        st.info("أسماء أعضاء الفريق غير متاحة.")
        return
    cards = ''.join(
        f'<li class="team-card"><span class="team-avatar" aria-hidden="true">{escape(name[0])}</span><h2>{escape(name)}</h2></li>'
        for name in members
    )
    st.html(f'<ul class="team-grid" aria-label="أعضاء فريق عربيتك">{cards}</ul>')


def render_footer() -> None:
    st.html('<footer class="footer">عربيتك · أسعار بالجنيه المصري · تقدير السعر مبني على بيانات إعلانات. الفئة والحالة الفنية والحوادث ممكن تغيّر سعر البيع.</footer>')


def facts(values: dict) -> None:
    cards = ''.join(f'<div class="fact"><div class="fact-label">{escape(label)}</div><div class="fact-value">{escape(str(value))}</div></div>' for label, value in values.items())
    st.html(f'<div class="fact-grid">{cards}</div>')


def empty_card(title: str, text: str) -> None:
    st.html(f'<div class="empty-card"><h3>{escape(title)}</h3><p>{escape(text)}</p></div>')


def freshness(snapshot: dict, label: str = "آخر رصد للأسعار") -> None:
    st.caption(f"{label}: {local_date(snapshot['observed_at'])} — بتوقيت القاهرة")
    if snapshot.get("observed_at") and not is_fresh(snapshot):
        st.warning("دي آخر بيانات محفوظة، ومرّ على رصدها أكتر من يوم. راجع سعر الإعلان من المصدر.")
    if snapshot.get("error"):
        st.info("تعذّر الوصول لبيانات جديدة دلوقتي. آخر بيانات ناجحة فضلت محفوظة بتاريخها.")


def display_photos(row: dict) -> list[str]:
    # Hatla2ee currently refuses public image embedding (HTTP 403).
    return [url for url in row.get("photos", []) if safe_url(url, IMAGE_HOSTS)
            and urlparse(url).hostname != "legion-images.hatla2ee.com"]


def car_photo(url: str, label: str) -> None:
    """Display the source URL directly, with a readable network-error fallback."""
    if not safe_url(url, IMAGE_HOSTS):
        st.caption("الصورة غير متاحة. افتح الإعلان من المصدر لمشاهدة الصور.")
        return
    components.html(f'''<!doctype html><html lang="ar" dir="rtl"><head><title>{escape(label)}</title>
        <style>body{{margin:0;font:15px 'Segoe UI',Tahoma,sans-serif;color:#202b27}}
        img{{width:100%;height:280px;object-fit:contain;border-radius:18px;background:#e8ece6}}
        p{{padding:30px 20px;background:#e8ece6;border-radius:18px;line-height:1.8}}
        </style></head><body><img src="{escape(url, quote=True)}" alt="{escape(label, quote=True)}">
        <p role="status" hidden>تعذّر تحميل الصورة. افتح الإعلان من المصدر لمشاهدة الصور.</p>
        <script>const image=document.querySelector('img');image.addEventListener('error',()=>{{image.hidden=true;document.querySelector('p').hidden=false;}});</script>
        </body></html>''', height=285, scrolling=False)
    st.caption(label)


def listing_card(row: dict, key: str, detail: bool = False) -> None:
    with st.container(border=True, key=key):
        photos = display_photos(row)
        if photos:
            car_photo(photos[0], f"{row['make']} {row['model']} {row['year']} — صورة من الإعلان")
        else:
            st.caption("الصور متاحة من رابط الإعلان؛ المصدر لا يتيح عرضها هنا حاليًا." if row.get("photos") else "مفيش صورة متاحة لهذا الإعلان.")
        st.markdown(f"**{row['make']} {row['model']} · {row['year']}**")
        st.markdown(f"### {row['price']:,.0f} جنيه")
        kilometer_text = f"{row['kilometers']:,.0f} كم" if row.get("kilometers") is not None else "عداد غير متاح"
        st.caption(f"{kilometer_text} · {translate(row.get('transmission'))} · {row.get('location') or 'مكان غير متاح'}")
        st.caption(f"سعر معلَن · {'هتلاقي' if row['source'] == 'hatla2ee' else 'كونتكت كارز'} · رصد {local_date(row.get('observed_at'))}")
        if detail:
            facts({"الوقود": translate(row.get("fuel_type")), "اللون": translate(row.get("color")),
                   "الفئة": translate(row.get("trim")), "الهيكل": translate(row.get("body_type"))})
            if row.get("description"):
                with st.expander("وصف البائع"):
                    st.text(row["description"])
            if len(photos) > 1:
                with st.expander(f"كل الصور المتاحة ({len(photos)})"):
                    for number, url in enumerate(photos[1:], start=2):
                        car_photo(url, f"{row['make']} {row['model']} {row['year']} — صورة {number} من الإعلان")
            if row.get("modified_at"):
                st.caption(f"آخر تعديل للإعلان: {local_date(row['modified_at'])}")
        st.link_button("شوف الإعلان من المصدر", row["url"], icon=":material/open_in_new:", width="stretch")


def render_deal_assessment(result: dict) -> None:
    make, model = result["selection"]
    with st.container(border=True, key="deal_assessment"):
        st.html('<div class="step-title"><span class="step-number">3</span>تقييم الصفقة بالـAI</div>')
        st.caption(f"بنقارن سعر البائع بآخر تقدير لـ{make} {model}، سنة {result['year']}، عداد {result['kilometers']:,} كم. حدّث التقدير الأول لو المواصفات اتغيّرت.")
        with st.form("deal_price_form"):
            asking_price = st.number_input("السعر المطلوب من البائع (جنيه)", min_value=1, value=None,
                                          step=1000, format="%d", placeholder="مثلاً 750000",
                                          key=f"asking_price_{make}_{model}")
            submitted = st.form_submit_button("قيّم الصفقة", icon=":material/price_check:",
                                             type="primary", width="stretch")
        if submitted:
            result.pop("deal", None)
            if asking_price is None:
                st.warning("اكتب السعر المطلوب من البائع عشان نقيّم الصفقة.")
            else:
                try:
                    result["deal"] = evaluate_deal(result["prediction"], asking_price)
                except ValueError:
                    st.warning("اكتب سعرًا صحيحًا أكبر من صفر.")
            st.session_state["price_result"] = result
        deal = result.get("deal")
        if deal:
            titles = {"below": "🟢 أقل من المتوقع", "near": "🟡 قريب من المتوقع", "above": "🔴 أعلى من المتوقع"}
            difference = round(deal["difference"])
            relation = "أعلى" if difference > 0 else "أقل"
            comparison = (f"سعر البائع {relation} من تقدير الـAI بـ <strong>{abs(difference):,.0f} جنيه "
                          f"({abs(deal['difference_pct']):.1f}%)</strong>." if difference else "سعر البائع يساوي تقدير الـAI.")
            st.html(f'<section class="deal-panel deal-{deal["category"]}" role="status"><h3>{titles[deal["category"]]}</h3><p>{comparison}</p></section>')
            facts({"سعر البائع": f"{deal['asking_price']:,.0f} جنيه",
                   "تقدير الـAI": f"{result['prediction']:,.0f} جنيه"})
        else:
            st.caption("اكتب سعر البائع واضغط قيّم الصفقة لعرض المقارنة.")
        st.caption("قريب من المتوقع = فرق حتى 10% عن تقدير الـAI. دي مقارنة سعر؛ الفئة والحالة الفنية والحوادث ممكن تغيّر قيمة العربية.")


def render_price(model, meta: dict, catalog: dict, data: pd.DataFrame, fitting: pd.DataFrame,
                 service: MarketService, artifact_version: tuple) -> None:
    hero("تقدير ذكي + إعلانات فعلية", "اعرف قيمة عربيتك. وخد قرارك بثقة.",
         "اختار العربية ومواصفاتها الأساسية. هنطلعلك تقدير سعرها، وصور وإعلانات لنفس الموديل عشان تقارن براحتك.")
    with st.container(border=True, key="search_panel"):
        st.html('<div class="step-title"><span class="step-number">1</span>خلّينا نعرف العربية</div>')
        a, b = st.columns(2)
        makes = sorted(catalog["makes"])
        preferences = st.session_state.get("search_preferences", {})
        preferred_make = preferences.get("make", "Hyundai")
        with a:
            make = st.selectbox("الماركة", makes, index=makes.index(preferred_make) if preferred_make in makes else 0, key="make")
        names = sorted(catalog["makes"][make])
        preferred_model = preferences.get("model") if preferences.get("make") == make else "Elantra"
        with b:
            chosen_model = st.selectbox("الموديل", names, index=names.index(preferred_model) if preferred_model in names else 0, key=f"model_{make}")
        rows = car_rows(fitting, make, chosen_model)
        spec = catalog["makes"][make][chosen_model]
        default_year = min(int(common_value(rows, "year", spec["max_year"])), int(meta["data_quality"]["as_of_year"]))
        median_km = rows.kilometers.median()
        default_km = int(median_km) if pd.notna(median_km) else int(catalog["ranges"]["kilometers"]["median"])
        same_car = (preferences.get("make"), preferences.get("model")) == (make, chosen_model)
        if same_car:
            default_year = preferences.get("year", default_year)
            default_km = preferences.get("kilometers", default_km)
        with st.form("car_specifications"):
            year_column, km_column, gear_column = st.columns(3)
            with year_column:
                year = st.number_input("سنة الموديل", min_value=1886, max_value=int(meta["data_quality"]["as_of_year"]) + 1,
                                       value=default_year, step=1, key=f"year_{make}_{chosen_model}")
            with km_column:
                kilometers = st.number_input("عداد الكيلومترات (كم)", min_value=0, max_value=2_000_000,
                                             value=default_km, step=1000, key=f"km_{make}_{chosen_model}")
            with gear_column:
                gears = sorted(rows.transmission.dropna().unique().tolist()) or catalog["categories"]["transmission"]
                preferred_gear = preferences.get("gear") if same_car else None
                transmission = st.selectbox("الفتيس", gears, index=gears.index(preferred_gear) if preferred_gear in gears else 0, format_func=translate, key=f"gear_{make}_{chosen_model}")
            fuel_options = sorted(rows.fuel_type.dropna().unique().tolist())
            fuel = None
            if len(fuel_options) > 1:
                with st.expander("وقود مختلف عن النسخة المعتادة؟ — اختياري"):
                    override = st.selectbox("نوع الوقود", ["حسب النسخة الشائعة"] + fuel_options, format_func=translate, key=f"fuel_{make}_{chosen_model}")
                    if override != "حسب النسخة الشائعة":
                        fuel = override
            submitted = st.form_submit_button("شوف السعر والصور", icon=":material/search:", type="primary", width="stretch")
        st.session_state["search_preferences"] = {"make": make, "model": chosen_model, "year": year, "kilometers": kilometers, "gear": transmission}
        st.caption("الوقود بيتحدد حسب النسخة الشائعة. لو عربيتك مختلفة، اختار نوع الوقود من الاختيار الإضافي.")
    result = st.session_state.get("price_result")
    if result and (result["selection"] != (make, chosen_model) or result["artifact_version"] != artifact_version):
        st.session_state.pop("price_result", None)
    if submitted:
        try:
            record, chosen_fuel = input_record(rows, make, chosen_model, year, kilometers, transmission, fuel)
            with st.spinner("بنحسب السعر وبندور على إعلانات وصور مطابقة..."):
                prediction = predict_positive(model, feature_frame(record))
                lower, upper = price_interval(prediction, meta["calibration"]["log_residual_quantile"])
                try:
                    snapshot = service.search(make, chosen_model, data)
                    matches = matching_listings(snapshot["rows"], make, chosen_model, year, kilometers)
                    preview = matches[:6]
                    pictured = next((row for row in matches if display_photos(row)), None)
                    if pictured and pictured not in preview:
                        preview = preview[:5] + [pictured]
                    with ThreadPoolExecutor(max_workers=4) as pool:
                        details = {row["url"]: row for row in pool.map(service.detail, preview)}
                    matches = [details.get(row["url"], row) for row in matches]
                    matches = [row for row in matches if row.get("availability") != "unavailable"]
                except Exception:
                    snapshot = {"observed_at": None, "rows": [], "error": "Source unavailable"}
                    matches = []
            warnings = []
            if not spec["min_year"] <= year <= spec["max_year"]:
                warnings.append("السنة دي خارج الأمثلة اللي النموذج اتعلّم منها. التقدير أقل موثوقية.")
            if spec["rows"] < 20:
                warnings.append("بيانات العربية دي قليلة. قارن بإعلانات حديثة قبل تحديد سعرها.")
            if kilometers > catalog["ranges"]["kilometers"]["max"]:
                warnings.append("العداد أكبر من نطاق بيانات النموذج. التقدير أقل موثوقية.")
            st.session_state["price_result"] = {
                "selection": (make, chosen_model), "artifact_version": artifact_version,
                "prediction": float(prediction[0]), "lower": float(lower[0]), "upper": float(upper[0]),
                "year": year, "kilometers": kilometers, "transmission": transmission, "fuel": chosen_fuel,
                "fuel_inferred": fuel is None, "warnings": warnings, "snapshot": snapshot, "listings": matches,
                "comparables": comparable_prices(matches, year, transmission),
                "body": translate(common_value(rows, "body_type")),
            }
        except Exception:
            st.session_state.pop("price_result", None)
            st.error("التقدير غير متاح للمواصفات دي دلوقتي. راجع البيانات وجرب تاني.")
    result = st.session_state.get("price_result")
    if result is None:
        st.write("")
        x, y, z = st.columns(3)
        with x:
            empty_card("مواصفات قليلة", "الماركة والموديل والسنة والعداد والفتيس؛ الباقي بنبسّطه عليك.")
        with y:
            empty_card("صورة وسعر من المصدر", "شوف إعلانات لنفس الموديل، بكل الصور والمعلومات المتاحة فيها.")
        with z:
            empty_card("السوق بيتغيّر", "تابع نبض السوق من إعلانات مرصودة، مع تاريخ واضح لكل تحديث.")
        return
    st.html('<div class="step-title" style="margin-top:28px"><span class="step-number">2</span>دي صورة أوضح لقيمة العربية</div>')
    for warning in result["warnings"]:
        st.warning(warning)
    summary, photo = st.columns([1, 1.15])
    with photo:
        pictured = next((row for row in result["listings"] if display_photos(row)), None)
        if pictured:
            car_photo(display_photos(pictured)[0], f"صورة من إعلان {pictured['make']} {pictured['model']} {pictured['year']}؛ ممكن تختلف عن عربيتك.")
        else:
            empty_card("مفيش صورة موثوقة متاحة حاليًا", "تقدير السعر جاهز. لما المصدر يرجّع إعلانًا مطابقًا، الصور هتظهر مع تفاصيله.")
        facts({"العربية": f"{make} {chosen_model}", "سنة الموديل": result["year"],
               "العداد": f"{result['kilometers']:,} كم", "الفتيس": translate(result["transmission"]),
               "الوقود" + (" — مستنتج" if result["fuel_inferred"] else ""): translate(result["fuel"]), "الهيكل الشائع": result["body"]})
    with summary:
        st.html(f'''<div class="price-panel"><div class="price-label">تقدير السعر بالذكاء الاصطناعي</div><div class="price-value">{result['prediction']:,.0f}</div><div class="price-unit">جنيه مصري</div><div class="price-range">نطاق تقريبي للتقدير<br><strong><bdi dir="ltr">{result['lower']:,.0f} – {result['upper']:,.0f}</bdi> جنيه</strong></div></div>''')
        st.caption(f"آخر حساب: {make} {chosen_model}، سنة {result['year']}، عداد {result['kilometers']:,} كم. اضغط شوف السعر والصور بعد تعديل المواصفات.")
        comp = result["comparables"]
        if comp["count"]:
            st.metric("السعر الأوسط للإعلانات القريبة", f"{comp['median']:,.0f} جنيه")
            years = f"سنة {result['year']}" if comp["exact_year"] else f"سنوات {comp['min_year']}–{comp['max_year']}"
            st.caption(f"من {comp['count']} إعلان لنفس الموديل، {years}. أسعار عرض؛ الفئة والحالة والعداد ممكن يختلفوا.")
        else:
            st.info("مفيش إعلانات كفاية من نفس السنة أو سنوات قريبة لمقارنة سعر السوق.")
        st.html('<div class="quiet-note">التقدير مبني على بيانات إعلانات سابقة. الصور والأسعار المعلنة منفصلة عنه؛ حالة العربية والفئة والحوادث ممكن تغيّر السعر.</div>')
        freshness(result["snapshot"])
    render_deal_assessment(result)
    st.subheader("صور وإعلانات لنفس الموديل")
    if result["listings"]:
        st.caption("الأقرب لسنة العربية وعدادها بيظهر الأول. كل بطاقة تخص عربية فعلية في إعلانها؛ البيانات غير المنشورة بتظهر «غير متاح».")
        shown = result["listings"][:6]
        pictured = next((row for row in result["listings"] if display_photos(row)), None)
        if pictured and pictured not in shown:
            shown = shown[:5] + [pictured]
        for index, row in enumerate(shown):
            if index % 3 == 0:
                columns = st.columns(3)
            with columns[index % 3]:
                listing_card(row, key=f"listing_{index}", detail=True)
    else:
        empty_card("مفيش إعلانات مطابقة مرصودة دلوقتي", "الصور والإعلانات بتعتمد على توافرها عند المصدر. التقدير متاح، وجرب البحث مرة تانية لاحقًا.")


@st.fragment(run_every="60s")
def render_market(service: MarketService) -> None:
    hero("رصد يومي للأسعار", "نبض سوق المستعمل.", "أسعار إعلانات فعلية بنرصدها كل يوم. فلتر الماركات وشوف النطاقات المتاحة، والصور وتفاصيل الإعلانات.")
    snapshot = service.store.latest()
    freshness(snapshot)
    if not snapshot["rows"]:
        empty_card("بنجمع أول لقطة للسوق", "الصفحة بتراجع البيانات تلقائيًا كل دقيقة. لو المصدر غير متاح، هتظهر البيانات بعد أول تحديث ناجح.")
        return
    market = pd.DataFrame(snapshot["rows"])
    selected = st.multiselect("فلتر الماركات", sorted(market.make.unique()), key="market_makes", placeholder="اختار ماركة أو أكتر")
    view = market[market.make.isin(selected)] if selected else market
    if view.empty:
        st.info("مفيش إعلانات للفلتر الحالي. اختار ماركة تانية أو امسح الفلتر.")
        return
    c1, c2, c3 = st.columns(3)
    c1.metric("الإعلانات المرصودة", f"{len(view):,}")
    c2.metric("السعر الأوسط", f"{view.price.median():,.0f} جنيه")
    c3.metric("نطاق أغلب الأسعار", f"{view.price.quantile(.25):,.0f} – {view.price.quantile(.75):,.0f}")
    st.caption("عينة من الإعلانات العامة على هتلاقي وكونتكت كارز، وليست كل السوق. نطاق أغلب الأسعار يشمل النصف الأوسط من الإعلانات المرصودة.")
    plot = view.groupby("make").price.agg(["size", "median"]).nlargest(10, "size").sort_values("median").reset_index()
    figure = px.bar(plot, x="median", y="make", orientation="h", labels={"make": "الماركة", "median": "السعر الأوسط — جنيه"}, color_discrete_sequence=["#153f34"])
    figure.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_family="Segoe UI", height=360, margin=dict(t=10,b=20,l=10,r=10))
    figure.update_xaxes(tickformat=",.0f")
    st.plotly_chart(figure, width="stretch")
    history = service.store.history()
    if not history.empty:
        if selected:
            history = history[history.make.isin(selected)]
        history["date"] = pd.to_datetime(history.observed_at, utc=True).dt.tz_convert("Africa/Cairo").dt.date
        newest = history.groupby("date").observed_at.transform("max")
        daily = history[history.observed_at.eq(newest)].groupby("date").price.median().reset_index()
        if len(daily) > 1:
            st.subheader("تغيّر الأسعار المرصودة يوم بيوم")
            fig = px.line(daily, x="date", y="price", markers=True, labels={"date": "تاريخ الرصد", "price": "السعر الأوسط — جنيه"}, color_discrete_sequence=["#153f34"])
            st.plotly_chart(fig, width="stretch")
            st.caption("ده تغيّر في عينة الإعلانات المرصودة؛ دخول موديلات أو فئات مختلفة ممكن يغيّر المتوسط، ومش بالضرورة سعر نفس العربية.")
        else:
            st.info("دي أول لقطة محفوظة. متابعة الأسعار يوم بيوم هتظهر بعد وجود تحديثات في أيام مختلفة.")
    st.subheader("من الإعلانات المرصودة")
    rows = view.sort_values("price").to_dict("records")
    rows = sorted(rows, key=lambda row: not bool(display_photos(row)))[:6]
    for index, row in enumerate(rows):
        if index % 3 == 0:
            columns = st.columns(3)
        with columns[index % 3]:
            listing_card(row, f"market_listing_{index}")


def render_discussion(root: Path, meta: dict, data: pd.DataFrame, service: MarketService) -> None:
    hero("تفاصيل المشروع والمناقشة", "التحليل اللي وراء التقدير.", "صفحة تقنية لشرح البيانات، اختيار الموديل وتقييمه. أسعار السوق المرصودة منفصلة عن تجربة التدريب والاختبار.")
    tabs = st.tabs(["تقييم الموديل", "تحليل بيانات التدريب", "تحديث بيانات السوق"])
    with tabs[0]:
        st.subheader(f"الموديل المختار: {meta['best_model']}")
        st.write(meta["selection"])
        results = meta["test_metrics"]
        c1, c2, c3 = st.columns(3)
        c1.metric("MAE على Test بالجنيه", f"{results['mae_egp']:,.0f}")
        c2.metric("RMSE على Test بالجنيه", f"{results['rmse_egp']:,.0f}")
        c3.metric("R² على Test", f"{results['r2']:.3f}")
        st.write(f"داخل ±20%: **{results['within_20pct']:.1f}%** — تغطية النطاق: **{results['interval_coverage_pct']:.1f}%**.")
        st.caption("التقييم المحفوظ للتجربة الأصلية. إزالة اللون والهيكل من واجهة المستخدم تعوّضهما كقيم مفقودة، والوقود الافتراضي مستنتج؛ لم تُنسب مقاييس جديدة لهذا المسار المبسّط.")
        table = root / "reports/model_comparison.csv"
        if table.exists():
            st.dataframe(pd.read_csv(table), hide_index=True, width="stretch")
            st.caption("CV على Train؛ MAE وRMSE وR² في جدول المقارنة على Validation. الأرقام فوق على Test.")
        st.dataframe(pd.DataFrame(meta["split_rows"].items(), columns=["الجزء", "عدد الإعلانات"]), hide_index=True, width="stretch")
        figure = root / "reports/figures/feature_importance.png"
        if figure.exists():
            st.image(str(figure), caption="Permutation importance على عينة Test؛ لا تثبت علاقة سببية.", width="stretch")
    with tabs[1]:
        st.write(f"الداتا الأصلية: **{meta['data_quality']['raw_rows']:,}** إعلان، المستعمل بعد التنظيف: **{len(data):,}**.")
        st.caption("تاريخ جمع الداتا الأصلية غير موثّق. ليست لقطة السوق اليومية، ولا يتم إعادة تدريب النموذج تلقائيًا عند رصد أسعار جديدة.")
        figure = px.histogram(data, x="price", nbins=60, labels={"price": "السعر بالجنيه"}, color_discrete_sequence=["#153f34"])
        st.plotly_chart(figure, width="stretch")
        st.json(meta["data_quality"])
    with tabs[2]:
        snapshot = service.store.latest()
        freshness(snapshot)
        st.write("الجامع يرصد أول 3 صفحات عامة من هتلاقي وأول صفحة من كونتكت كارز كل 24 ساعة أثناء تشغيل التطبيق، ويعيد المحاولة بعد ساعة عند فشل المصدر. البحث يجمع إعلانات نفس الموديل من المصدرين عند توفرها.")
        st.write("الداشبورد يقرأ أحدث لقطة كل دقيقة. الأسعار والصور محفوظة كروابط وبيانات في SQLite؛ الصور لا تُولّد ولا يُدّعى أنها لنفس عربية المستخدم.")
        if st.button("رصد أسعار السوق الآن", icon=":material/refresh:", key="refresh_market"):
            with st.spinner("بنرصد أسعار جديدة من المصدر..."):
                updated = service.refresh(force=True)
            if updated.get("error"):
                st.warning("التحديث لم يكتمل؛ آخر لقطة ناجحة محفوظة.")
            else:
                st.success(f"تم حفظ {len(updated['rows'])} إعلان — {local_date(updated['observed_at'])}")
        if snapshot.get("error"):
            with st.expander("تشخيص مصدر البيانات"):
                st.code(snapshot["error"])
