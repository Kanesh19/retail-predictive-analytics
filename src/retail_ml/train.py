"""CLI: python -m retail_ml.train --generate-data"""
import argparse
import json
from .config import DATA_DIR, REPORT_DIR
from .data import generate_synthetic_data, save_tables, load_tables, validate_tables
from .models import train_all


def main():
    parser = argparse.ArgumentParser(description="Generate data, validate it, and train all retail ML models.")
    parser.add_argument("--generate-data", action="store_true", help="Generate deterministic synthetic CSVs for the demo.")
    args = parser.parse_args()
    if args.generate_data:
        tables = generate_synthetic_data()
        save_tables(tables)
        print(f"Generated CSVs in {DATA_DIR}")
    tables = load_tables()
    quality = validate_tables(tables)
    (REPORT_DIR / "data_quality_report.json").write_text(json.dumps(quality, indent=2, default=str))
    if not quality["passed_schema"]:
        raise SystemExit("Schema validation failed; see reports/data_quality_report.json")
    report = train_all(tables)
    print(json.dumps(report, indent=2))
    print("\nTraining complete. Models are in models/ and metrics are in reports/evaluation.json")

if __name__ == "__main__":
    main()
