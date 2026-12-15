"""Kaggle submission v2 (public 0.4375): LightGBM, 5 seeds x 5 folds bagging + Nelder-Mead QWK cut-points.
Usage: python run_v2.py --data ./data --out ./outputs  ->  outputs/submission_113701031_v2.csv
All model code lives in asg3_pipeline.py; this file only selects version v2."""
import sys
from asg3_pipeline import main

if __name__ == "__main__":
    sys.argv = [sys.argv[0], "--final", "v2"] + sys.argv[1:]
    main()
