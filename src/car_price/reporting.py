"""EDA figures and evidence-backed Arabic project report."""
from __future__ import annotations

import html
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

from .data import feature_frame
from .modeling import predict_positive

plt.rcParams.update({"figure.dpi": 140, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.labelcolor": "#132A3A", "text.color": "#132A3A", "font.size": 11})


def eda(d: pd.DataFrame, root: Path) -> None:
    figures = root / "reports/figures"
    figures.mkdir(parents=True, exist_ok=True)
    def save(name):
        plt.tight_layout()
        plt.savefig(figures / f"{name}.png", bbox_inches="tight", facecolor="white")
        plt.close()
    plt.figure(figsize=(9, 4.5))
    plt.hist(np.log10(d.price), bins=55, color="#166534")
    plt.xlabel("Asking price (EGP, log10 scale)")
    plt.ylabel("Used-car listings")
    save("price_distribution")
    top = d.make.value_counts().head(12).sort_values()
    plt.figure(figsize=(9, 5))
    plt.barh(top.index, top.values, color="#176B87")
    plt.xlabel("Used-car listing count")
    save("popular_makes")
    common = d.make.value_counts().head(10).index
    medians = d[d.make.isin(common)].groupby("make").price.median().sort_values() / 1e6
    plt.figure(figsize=(9, 5))
    plt.barh(medians.index, medians.values, color="#166534")
    plt.xlabel("Median asking price (million EGP), 10 most common makes")
    save("median_price_by_make")
    sample = d.sample(min(6000, len(d)), random_state=42)
    plt.figure(figsize=(9, 4.5))
    plt.scatter(sample.year, sample.price / 1e6, s=8, alpha=.2, color="#176B87")
    plt.yscale("log")
    plt.xlabel("Model year")
    plt.ylabel("Asking price (million EGP, log scale)")
    save("year_vs_price")
    plt.figure(figsize=(9, 4.5))
    plt.scatter(sample.kilometers / 1000, sample.price / 1e6, s=8, alpha=.2, color="#166534")
    plt.yscale("log")
    plt.xlabel("Odometer (thousand km)")
    plt.ylabel("Asking price (million EGP, log scale)")
    save("kilometers_vs_price")
    missing = (d[feature_frame(d).columns.drop("make_model")].isna().mean() * 100).sort_values()
    plt.figure(figsize=(9, 4.5))
    plt.barh(missing.index, missing.values, color="#C06828")
    plt.xlabel("Missing / Unknown (%) in cleaned used-car features")
    plt.xlim(0, 100)
    save("missing_features")
    summary = d.groupby("make").agg(listings=("price", "size"), median_price_egp=("price", "median"))
    summary.sort_values("listings", ascending=False).to_csv(root / "reports/make_summary.csv")


def explain_model(d: pd.DataFrame, model, root: Path) -> None:
    """Descriptive held-out permutation importance; preserve make/model pairing."""
    sample = d.sample(min(1500, len(d)), random_state=42).reset_index(drop=True)
    base = mean_absolute_error(sample.price, predict_positive(model, feature_frame(sample)))
    rng = np.random.default_rng(42)
    results = []
    for label, columns in [("Make + model", ["make", "model"]), ("Year", ["year"]),
                           ("Kilometers", ["kilometers"]), ("Transmission", ["transmission"]),
                           ("Fuel", ["fuel_type"]), ("Body", ["body_type"]), ("Color", ["exterior_color"])]:
        increases = []
        for _ in range(3):
            shuffled = sample.copy()
            order = rng.permutation(len(sample))
            shuffled[columns] = sample.loc[order, columns].to_numpy()
            increases.append(mean_absolute_error(sample.price, predict_positive(model, feature_frame(shuffled))) - base)
        results.append({"feature": label, "mae_increase_egp": float(np.mean(increases)),
                        "std_egp": float(np.std(increases)), "rows": len(sample)})
    table = pd.DataFrame(results).sort_values("mae_increase_egp")
    table.to_csv(root / "reports/permutation_importance.csv", index=False)
    plt.figure(figsize=(9, 4.5))
    plt.barh(table.feature, table.mae_increase_egp / 1000, xerr=table.std_egp / 1000, color="#176B87")
    plt.xlabel("Increase in held-out MAE when shuffled (thousand EGP)")
    plt.tight_layout()
    plt.savefig(root / "reports/figures/feature_importance.png", bbox_inches="tight", facecolor="white")
    plt.close()


def write_report(root: Path, d: pd.DataFrame, metadata: dict) -> None:
    audit = metadata["data_quality"]
    m = metadata["test_metrics"]
    comparison = pd.read_csv(root / "reports/model_comparison.csv")
    predictions = pd.read_csv(root / "reports/test_predictions.csv")
    plt.figure(figsize=(9, 4.5))
    names = comparison.model.astype(str)
    plt.barh(names[::-1], comparison.cv_mae_egp.iloc[::-1] / 1000, color="#166534")
    plt.xlabel("Mean training group CV MAE (thousand EGP); lower is better")
    plt.tight_layout()
    plt.savefig(root / "reports/figures/model_comparison.png", bbox_inches="tight", facecolor="white")
    plt.close()
    plt.figure(figsize=(7, 6))
    plt.scatter(predictions.price / 1e6, predictions.prediction / 1e6, s=9, alpha=.25, color="#176B87")
    limit = max(predictions.price.max(), predictions.prediction.max()) / 1e6
    plt.plot([0, limit], [0, limit], "--", color="#C06828")
    plt.xlabel("Actual asking price (million EGP)")
    plt.ylabel("Predicted asking price (million EGP)")
    plt.tight_layout()
    plt.savefig(root / "reports/figures/actual_vs_predicted.png", bbox_inches="tight", facecolor="white")
    plt.close()
    raw_missing = audit["unknown_or_missing_counts"]
    body_pct = raw_missing["body_type"] / audit["raw_rows"] * 100
    color_pct = raw_missing["exterior_color"] / audit["raw_rows"] * 100
    removed = audit["raw_rows"] - audit["clean_rows"]
    score = audit["quality_score"]["observed_score"]
    md = f"""# تحليل وتوقع أسعار السيارات المستعملة في مصر

## الهدف والنتيجة
مشروع AI Analysis ببايثون لتحليل أسعار الإعلانات وتعلم العلاقة بين مواصفات العربية والسعر، ثم مقارنة موديلات Regression وتقديم تطبيق للتجربة. أفضل موديل حسب Group Cross Validation هو **{metadata['best_model']}**.

على اختبار مستقل من {metadata['split_rows']['test']:,} إعلان: MAE = **{m['mae_egp']:,.0f} جنيه**، RMSE = **{m['rmse_egp']:,.0f} جنيه**، R² = **{m['r2']:.3f}**. تحسن MAE عن توقع وسيط السعر = **{m['mae_reduction_vs_baseline_pct']:.1f}%**. نسبة التوقعات في حدود ±20% من السعر = **{m['within_20pct']:.1f}%**؛ هذه ليست accuracy تصنيف.

## مصدر البيانات ونطاقها
المصدر: https://www.kaggle.com/datasets/ziadmahran/egypt-used-cars، ملف Egypt_Used_Cars_clean.csv، {audit['raw_rows']:,} صف و{len(audit['raw_columns'])} عمود. المصادر داخل الداتا: Dubizzle وHatla2ee وContactCars. تاريخ جمع الإعلانات غير موثق في الملف؛ age + year = 2027 لكل الصفوف. نستخدم year ونستبعد age. السعر بالجنيه المصري وسعر إعلان، وليس سعر صفقة مؤكدة أو تقدير مضمون لسوق اليوم.

## جودة البيانات والتنظيف
المؤشر التشخيصي المحسوب من الأبعاد المرصودة = **{score}/100**؛ حداثة البيانات غير قابلة للتقييم، ولا تعني الدرجة صلاحية الإنتاج. السكربت العام للفحص أعطى درجة تعتمد على قيم افتراضية للحداثة والتكرار، لذلك لم نعتمدها كحقيقة.

- تحويل Unknown وNot specified في المواصفات إلى قيم ناقصة، مع إبقاء القيم الأصلية في ملف المصدر.
- {body_pct:.1f}% من body_type و{color_pct:.1f}% من exterior_color غير محدد في المصدر؛ Missingness مرتبط بالمصدر ويحتاج مراجعة، ولا يمكن إثبات MCAR/MAR/MNAR من الملف وحده.
- استبعاد الإعلانات غير الموسومة Used، وأي سعر غير موجب أو سنة غير صالحة؛ {removed:,} إعلان خرج من نطاق التدريب. المتبقي **{len(d):,}**.
- إزالة تكرار نفس source + listing_id فقط. التكرار بين عربيات متشابهة يعالج بالتقسيم إلى مجموعات ولا يحذف تلقائيًا.
- {audit['review_flags']['flag_price_below_50000']} سعر أقل من 50 ألف جنيه و{audit['review_flags']['flag_price_iqr']} سعر خارج حدود IQR تم الاحتفاظ بها مع علم للمراجعة. قد يكون بعضها مقدمًا أو إعلانًا ناقصًا؛ هذا احتمال وليس تصحيحًا مثبتًا.
- Median imputation للأرقام وترميز Unknown للفئات وOne-hot encoding وتوحيد المقياس داخل Pipeline وعلى التدريب فقط.
- listing_id وurl وsource وpayment_options وcondition وage لا تدخل كمميزات. تم اشتقاق make_model لربط الماركة بالموديل.

## EDA
الشارتس تفحص توزيع السعر، الماركات الأكثر انتشارًا، وسيط السعر حسب الماركة، السنة والكيلومترات، والقيم الناقصة. السعر منحاز لليمين والعربيات الفاخرة توسع نطاقه؛ لذلك جربنا log1p للسعر بجانب التدريب بالسعر الأصلي. العلاقات الظاهرة وصفية وليست إثباتًا سببيًا.

## التجربة والمقارنة
التقسيم تقريبي بنسبة 60% تدريب، 15% Validation، 10% Calibration، 15% Test **بحسب مجموعات المواصفات**، لذلك نسب الصفوف الفعلية قد تختلف. المجموعة تعتمد على make/model/year/kilometers/transmission/fuel_type بدون السعر. هذه وسيلة لتقليل تسريب إعلانات متشابهة وليست إثباتًا أن الإعلانات لنفس العربية.

الأعداد الفعلية: {json.dumps(metadata['split_rows'], ensure_ascii=False)}. التقسيم ثابت بـseed=42. نجرب Median baseline، Ridge مع log price، Random Forest، XGBoost، وXGBoost مع log price. الاختيار بأقل متوسط MAE في {metadata['folds']} طيات GroupKFold على التدريب. Validation للمقارنة الإضافية، ثم إعادة تدريب الفائز على Train + Validation. لا نعيد التدريب على Calibration أو Test، ولا نختار الموديل بناءً على نتائج Test.

| الموديل | CV MAE بالجنيه | Validation MAE | Validation RMSE | Validation R² |
|---|---:|---:|---:|---:|
"""
    for r in comparison.itertuples():
        md += f"| {r.model} | {r.cv_mae_egp:,.0f} | {r.mae_egp:,.0f} | {r.rmse_egp:,.0f} | {r.r2:.3f} |\n"
    md += f"""

## تفسير الموديل واختبار الأخطاء
Permutation importance على عينة مستقلة من Test يقيس زيادة MAE عند خلط كل ميزة، مع خلط الماركة والموديل معًا والحفاظ على العلاقة بينهما. لا يمثل أهمية سببية. ملف brand_errors.csv يوضح الخطأ حسب الماركة، وerror_segments.json يقارن شرائح السعر؛ أعداد العينات الصغيرة أقل ثباتًا. MAPE = {m['mape_pct']:.1f}% وقد يتأثر جدًا بأسعار الإعلانات الصغيرة، لذلك MAE هو المقياس الأساسي.

## نطاق التوقع
نحسب quantile لأخطاء log price من Calibration منفصل بهدف تغطية اسمية 90%. التغطية المرصودة على Test = **{m['interval_coverage_pct']:.1f}%**، ووسيط عرض النطاق = **{m['median_interval_width_egp']:,.0f} جنيه**. الاعتماد بين الإعلانات وتحرك السوق قد يؤثران على التغطية. هذا نطاق تقريبي، وليس ضمانًا لكل عربية.

## التطبيق
المستخدم يختار الماركة والموديل والسنة والكيلومترات والفتيس والوقود، ويمكنه إدخال نوع الهيكل واللون أو تركهما غير محددين. تظهر النتيجة بالجنيه ونطاق تقريبي وتنبيه عندما تكون بيانات الموديل قليلة أو السنة خارج أمثلته. تبويبات إضافية تعرض EDA وتقييم الموديل. لا يتم إدخال السعر ضمن المواصفات.

## حدود المشروع والتحسينات التالية
الداتا لا تضم فحص العربية أو تاريخ الحوادث أو الفئة التفصيلية أو سعة المحرك في المواصفات المستخدمة. لا توجد هوية سيارة مؤكدة ولا تاريخ جمع يسمح باختبار زمني. لتحسين التطبيق: جمع بيانات حديثة بتاريخ الإعلان، مراجعة الأسعار الشاذة ومقدمات التقسيط، إضافة الفئة والحالة الفنية، واختبار بيانات من فترة أحدث. لا نعد بنسبة دقة مسبقة.

## إعادة الإنتاج
راجع README.md. نواتج التدريب محفوظة في models/ وreports/، وصفوف التقسيم في data/processed/split_assignments.csv. ملف metadata.json يحفظ الإصدارات والتقسيم والمقاييس. الأرقام في هذا التقرير مستخرجة من التشغيل الفعلي.
"""
    (root / "reports/report_ar.md").write_text(md, encoding="utf-8")
    table_html = comparison[["model", "cv_mae_egp", "mae_egp", "rmse_egp", "r2"]].to_html(index=False, float_format=lambda v: f"{v:,.3f}")
    charts = [("price_distribution", "توزيع أسعار الإعلانات"), ("popular_makes", "الماركات الأكثر انتشارًا"),
              ("median_price_by_make", "وسيط السعر حسب الماركة"), ("year_vs_price", "السنة والسعر"),
              ("kilometers_vs_price", "الكيلومترات والسعر"), ("missing_features", "المواصفات الناقصة"),
              ("model_comparison", "مقارنة الموديلات على Group CV"),
              ("actual_vs_predicted", "التوقعات مقابل السعر الفعلي"), ("feature_importance", "تفسير الموديل")]
    document = f"""<!doctype html><html lang="ar" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>تحليل أسعار السيارات المستعملة</title><style>
    body{{font:18px/1.85 'Segoe UI',sans-serif;background:#f8fafc;color:#132a3a;max-width:1050px;margin:auto;padding:32px}}h1,h2{{line-height:1.5}}h2{{margin-top:50px}}a{{color:#166534}}img{{width:100%;height:auto}}.metrics{{display:flex;flex-wrap:wrap;gap:24px}}.metrics p{{flex:1;min-width:180px;padding:20px;background:#e8eef2}}table{{direction:ltr;border-collapse:collapse;min-width:700px;width:100%;font-size:15px}}td,th{{padding:12px;border-bottom:1px solid #bccbd1;text-align:left}}.scroll{{overflow:auto}}pre{{white-space:pre-wrap;font:inherit}}figure{{margin:36px 0;background:white;padding:20px}}@media(max-width:600px){{body{{padding:16px;font-size:16px}}}}
    </style><h1>تحليل وتوقع أسعار السيارات المستعملة في مصر</h1><p>أفضل موديل: <b>{html.escape(metadata['best_model'])}</b> | بيانات اختبار مستقلة: {metadata['split_rows']['test']:,} إعلان</p>
    <div class="metrics"><p>MAE<br><b>{m['mae_egp']:,.0f} جنيه</b></p><p>RMSE<br><b>{m['rmse_egp']:,.0f} جنيه</b></p><p>R²<br><b>{m['r2']:.3f}</b></p></div><p>السعر هو سعر الإعلان في الداتا. تاريخ الجمع غير موثق، ولا تعني النتائج ضمان سعر البيع الحالي.</p><h2>مقارنة الموديلات</h2><p>CV على التدريب؛ المقاييس الأخرى على Validation</p><div class="scroll">{table_html}</div>"""
    document += "".join(f'<figure><h2>{caption}</h2><img src="figures/{name}.png" alt="{caption}"></figure>' for name, caption in charts)
    document += f"<h2>التقرير التفصيلي</h2><pre>{html.escape(md)}</pre></html>"
    (root / "reports/report.html").write_text(document, encoding="utf-8")
