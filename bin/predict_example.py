"""Estimate one house's assessed value with every trained model.
By default it uses predict.EXAMPLE_HOUSE; --parcel ID uses a real house and shows its
actual value, and --demo uses the quick_train.py models. Usage: uv run python
bin/predict_example.py [--parcel ID | --demo]."""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd

from src.components import predict
from src.components.training import FEATURE_SETS, TARGET
from src.utils.common import resolve_path
from src.utils.load_config import load_config


def describe(house):
    """One line summing up a house, built from its own values."""
    def fmt(key, text):
        value = house.get(key)
        return text.format(value) if value is not None and not pd.isna(value) else None

    parts = [
        fmt("land_use_class", "{}"),
        fmt("bedrooms", "{:g} bed"),
        fmt("bathrooms", "{:g} bath"),
        fmt("heated_area", "{:,.0f} sq ft"),
        fmt("year_built", "built {:.0f}"),
        fmt("area", "{}"),
    ]
    return ", ".join(p for p in parts if p)


def load_parcel(parcel_id):
    """(features dict, actual assessed value) of one house in the feature table."""
    path = os.path.join(resolve_path(load_config(), "features_data"), "properties_features.csv")
    if not os.path.exists(path):
        sys.exit(f"{path} not found: download the feature table (see README, Full data)")
    columns = sorted(set(FEATURE_SETS["with_neighborhood_price"]) | {"parcel_id", TARGET})
    table = pd.read_csv(path, usecols=columns, dtype={"parcel_id": str}, low_memory=False)
    wanted = str(parcel_id).strip().lstrip("0")
    rows = table[table["parcel_id"].str.strip().str.lstrip("0") == wanted]
    if rows.empty:
        sys.exit(f"parcel {parcel_id} is not in {path}")
    row = rows.iloc[0]
    return row.drop(["parcel_id", TARGET]).to_dict(), float(row[TARGET])


def main():
    """Print one house's estimate from every trained model."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--demo", action="store_true", help="use the demo model from bin/quick_train.py")
    parser.add_argument("--parcel", help="estimate this real house from the feature table")
    args = parser.parse_args()

    models_dir = "demo/" if args.demo else ""
    feature_sets = ["with_neighborhood_price"] if args.demo else list(predict.FEATURE_SETS)
    house, actual = (load_parcel(args.parcel) if args.parcel else (predict.EXAMPLE_HOUSE, None))

    print(f"House: {describe(house)}")
    if actual is not None:
        print(f"  actual assessed value: ${actual:,.0f}")
    found = 0
    for feature_set in feature_sets:
        for model_name in predict.MODEL_TYPES:
            try:
                value = predict.predict_total_value(
                    house, feature_set=feature_set, model_name=model_name, models_dir=models_dir,
                )
            except FileNotFoundError:
                print(f"  {feature_set} {model_name}: not trained yet")
                continue
            found += 1
            error = f"  ({value / actual - 1:+.1%})" if actual else ""
            print(f"  {feature_set} {model_name}: ${value:,.0f}{error}")
    if not found:
        hint = "run bin/quick_train.py first" if args.demo else "download the models (see README) or use --demo"
        sys.exit(f"model files not found: {hint}")


if __name__ == "__main__":
    main()
