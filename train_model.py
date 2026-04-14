"""
train_model.py  —  Trains a Linear Regression on Bengaluru_House_Data.csv
and saves model.pkl next to this script.

Usage:
    python train_model.py
    python train_model.py --csv /path/to/your/Bengaluru_House_Data.csv
"""

import argparse
import pickle
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
import os

# ── Default CSV path (same folder as this script) ─────────────────────────
DEFAULT_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           'Bengaluru_House_Data.csv')


def main(csv_path: str):
    print(f"Loading data from: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"  Raw shape : {df.shape}")

    # ── Cleaning ───────────────────────────────────────────────────────────
    df['total_sqft'] = pd.to_numeric(df['total_sqft'], errors='coerce')
    df = df.dropna(subset=['price', 'total_sqft'])

    df['bath']         = pd.to_numeric(df['bath'],    errors='coerce').fillna(2)
    df['balcony']      = pd.to_numeric(df['balcony'], errors='coerce').fillna(1)
    df['size']         = df['size'].fillna('2 BHK')
    df['society']      = df['society'].fillna('Other')
    df['location']     = df['location'].fillna('Other')
    df['availability'] = df['availability'].fillna('Ready To Move')
    df['area_type']    = df['area_type'].fillna('Super built-up  Area')

    print(f"  Clean shape: {df.shape}")

    # ── Encode categoricals ────────────────────────────────────────────────
    cat_cols = ['area_type', 'availability', 'location', 'size', 'society']
    encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        df[col + '_enc'] = le.fit_transform(df[col].astype(str))
        encoders[col] = le

    # ── Train / Test split ─────────────────────────────────────────────────
    feature_cols = ['bath', 'balcony', 'total_sqft'] + [c + '_enc' for c in cat_cols]
    X = df[feature_cols].values
    y = df['price'].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    # ── Model ──────────────────────────────────────────────────────────────
    model = LinearRegression()
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    print(f"  R²  = {r2_score(y_test, preds):.4f}")
    print(f"  MAE = {mean_absolute_error(y_test, preds):.2f} Lakhs")

    # ── Save unique values for UI dropdowns ───────────────────────────────
    unique_vals = {
        col: sorted(df[col].dropna().unique().tolist())
        for col in cat_cols
    }

    payload = {
        'model':        model,
        'encoders':     encoders,
        'feature_cols': feature_cols,
        'unique_vals':  unique_vals,
    }

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model.pkl')
    with open(out_path, 'wb') as f:
        pickle.dump(payload, f)
    print(f"  Saved → {out_path}  ✓")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train house price model')
    parser.add_argument(
        '--csv',
        default=DEFAULT_CSV,
        help=f'Path to CSV file (default: {DEFAULT_CSV})'
    )
    args = parser.parse_args()

    if not os.path.exists(args.csv):
        print(f"ERROR: CSV not found at '{args.csv}'")
        print("Place Bengaluru_House_Data.csv next to train_model.py, or pass --csv <path>")
        exit(1)

    main(args.csv)
