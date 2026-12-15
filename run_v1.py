"""Kaggle submission v1 (public 0.4392): LightGBM regression + Nelder-Mead QWK cut-points.
Usage: python run_v1.py --data ./data --out ./outputs  ->  outputs/submission_113701031_v1.csv
All model code lives in asg3_pipeline.py; this file only selects version v1."""
import sys
from asg3_pipeline import main

if __name__ == "__main__":
    sys.argv = [sys.argv[0], "--final", "v1"] + sys.argv[1:]
    main()
