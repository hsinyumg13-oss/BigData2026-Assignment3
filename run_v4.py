"""Kaggle submission v4 (public 0.4459): LightGBM, 5 seeds x 5 folds bagging + coordinate-ascent QWK cut-points (FINAL).
Usage: python run_v4.py --data ./data --out ./outputs  ->  outputs/submission_113701031_v4.csv
All model code lives in asg3_pipeline.py; this file only selects version v4."""
import sys
from asg3_pipeline import main

if __name__ == "__main__":
    sys.argv = [sys.argv[0], "--final", "v4"] + sys.argv[1:]
    main()
