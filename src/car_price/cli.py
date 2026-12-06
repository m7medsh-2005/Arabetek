from __future__ import annotations
import argparse
from pathlib import Path
import joblib
import pandas as pd
from .data import CSV_NAME, clean_data, download_data, write_json
from .modeling import split_groups, train_models
from .reporting import eda, explain_model, write_report

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description="Egyptian used-car AI analysis")
    parser.add_argument("command", choices=["download", "eda", "train", "all"])
    parser.add_argument("--data", type=Path, help="Input CSV, default data/raw/Egypt_Used_Cars_clean.csv")
    parser.add_argument("--root", type=Path, default=ROOT, help="Project/output root")
    parser.add_argument("--as-of-year", type=int, default=2026)
    parser.add_argument("--quick", action="store_true", help="Smaller models; changes the experiment")
    parser.add_argument("--folds", type=int, default=3, choices=[3, 5])
    args = parser.parse_args()
    root = args.root.resolve()
    if args.command == "download":
        print(download_data(root))
        return
    path = args.data or root / "data/raw" / CSV_NAME
    if not path.exists():
        path = download_data(root)
    raw = pd.read_csv(path, dtype={"listing_id": "string", "model": "string"})
    d, audit = clean_data(raw, args.as_of_year)
    root.joinpath("data/processed").mkdir(parents=True, exist_ok=True)
    root.joinpath("reports").mkdir(parents=True, exist_ok=True)
    d.to_csv(root / "data/processed/used_cars.csv", index=False)
    write_json(root / "reports/data_quality.json", audit)
    d.loc[d.flag_price_below_50000 | d.flag_high_kilometers].to_csv(root / "reports/flagged_listings.csv", index=False)
    print(f"Raw: {len(raw):,}; cleaned used listings: {len(d):,}", flush=True)
    eda(d, root)
    if args.command in {"train", "all"}:
        metadata = train_models(d, root, audit, args.quick, args.folds)
        model = joblib.load(root / "models/best_model.joblib")
        explain_model(d.iloc[split_groups(d)["test"]], model, root)
        write_report(root, d, metadata)
        print(f"Best: {metadata['best_model']}; test MAE: {metadata['test_metrics']['mae_egp']:,.0f} EGP", flush=True)
        print(f"Report: {root / 'reports/report.html'}", flush=True)


if __name__ == "__main__":
    main()
