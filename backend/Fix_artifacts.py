"""
fix_artifacts.py
────────────────
Run this ONCE to regenerate preprocessor.pkl using your currently installed
scikit-learn version, fixing the '_fill_dtype' / version-mismatch error.

Usage:
    cd backend
    python fix_artifacts.py

Requirements: same Python environment where Flask runs (venv active).
The script expects station_day__1_.csv in the same folder, OR you can
point CSV_PATH to wherever the file lives.
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# ── Config ────────────────────────────────────────────────────────────────────
ARTIFACTS_DIR = os.path.join(os.path.dirname(__file__), 'aqi_model_artifacts')
CSV_PATH      = os.path.join(os.path.dirname(__file__), 'station_day (1).csv')

ALL_FEATURES  = ['PM2.5', 'PM10', 'NO', 'NO2', 'NOx', 'NH3', 'CO', 'SO2', 'O3', 'Benzene', 'Toluene']
# ─────────────────────────────────────────────────────────────────────────────


def rebuild_preprocessor():
    print("▶ Loading dataset …")
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(
            f"CSV not found at: {CSV_PATH}\n"
            "Copy station_day__1_.csv into the backend/ folder and re-run."
        )

    df = pd.read_csv(CSV_PATH)
    df_model = df.dropna(subset=['AQI_Bucket']).copy()
    X = df_model[ALL_FEATURES]

    print(f"   Rows used for fitting: {len(X):,}")

    print("▶ Fitting preprocessor (SimpleImputer + StandardScaler) …")
    preprocessor = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler',  StandardScaler()),
    ])
    preprocessor.fit(X)

    out_path = os.path.join(ARTIFACTS_DIR, 'preprocessor.pkl')
    joblib.dump(preprocessor, out_path)
    print(f"✅ Saved new preprocessor → {out_path}")

    # Quick smoke-test
    sample = X.iloc[:3]
    result = preprocessor.transform(sample)
    print(f"   Smoke-test transform shape: {result.shape}  ✓")


def check_other_artifacts():
    needed = ['aqi_classifier.pkl', 'label_encoder.pkl',
              'selected_features.pkl', 'selected_idx.pkl']
    print("\n▶ Checking remaining artifacts …")
    all_ok = True
    for fname in needed:
        path = os.path.join(ARTIFACTS_DIR, fname)
        if os.path.exists(path):
            obj = joblib.load(path)
            print(f"   ✓  {fname}  ({type(obj).__name__})")
        else:
            print(f"   ✗  {fname}  NOT FOUND")
            all_ok = False
    return all_ok


if __name__ == '__main__':
    import sklearn
    print(f"scikit-learn version: {sklearn.__version__}\n")

    rebuild_preprocessor()
    ok = check_other_artifacts()

    print()
    if ok:
        print("🎉 All artifacts ready. Start Flask with:  python app.py")
    else:
        print("⚠  Some artifacts are missing. Re-run the Colab notebook to regenerate them.")