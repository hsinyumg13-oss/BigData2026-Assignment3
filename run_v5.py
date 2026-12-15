"""Kaggle submission v5 (public 0.4459): average of 8 models (LightGBM, ordinal LightGBM, XGBoost, CatBoost,
RandomForest, HistGB, EBM, Ridge) + coordinate-ascent QWK cut-points (FINAL).
Usage: python run_v5.py --data ./data --out ./outputs  ->  outputs/submission_113701031_v5.csv
All model code lives in asg3_ensemble.py; this file only runs it."""
from asg3_ensemble import main

if __name__ == "__main__":
    main()
