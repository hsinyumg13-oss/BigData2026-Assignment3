"""Reproduces exploratory Kaggle submission v3 (public 0.4364, not a final submission):
average of LightGBM + RandomForest + Ridge, single 5-fold CV (seed 42), Nelder-Mead QWK cut-points.
Usage: python run_v3.py --data ./data --out ./outputs"""
import argparse, os, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from asg3_pipeline import snake, qwk, ThresholdRounder
warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser(); ap.add_argument("--data", default="./data"); ap.add_argument("--out", default="./outputs")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
tr = pd.read_csv(f"{a.data}/train.csv").rename(columns=snake); te = pd.read_csv(f"{a.data}/test.csv").rename(columns=snake)
y = tr.quality.astype(int).values; X = tr.drop(columns=["id", "quality"]); T = te[X.columns]; cls = np.unique(y)
folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y))
B = dict(learning_rate=0.03, n_estimators=5000, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, verbose=-1,
         random_state=42, deterministic=True, force_row_wise=True, n_jobs=4)
def run(make, es=False):
    oof = np.zeros(len(y)); tp = np.zeros(len(T))
    for tr_i, va_i in folds:
        m = make()
        if es: m.fit(X.iloc[tr_i], y[tr_i], eval_set=[(X.iloc[va_i], y[va_i])], callbacks=[lgb.early_stopping(200, verbose=False)])
        else: m.fit(X.iloc[tr_i], y[tr_i])
        oof[va_i] = m.predict(X.iloc[va_i]); tp += m.predict(T) / 5
    return oof, tp
parts = [run(lambda: lgb.LGBMRegressor(**B, num_leaves=7, min_child_samples=100, reg_lambda=5), es=True),
         run(lambda: RandomForestRegressor(500, min_samples_leaf=20, max_features=0.5, n_jobs=4, random_state=42)),
         run(lambda: make_pipeline(StandardScaler(), Ridge(1.0)))]
oof = np.mean([p[0] for p in parts], 0); tp = np.mean([p[1] for p in parts], 0)
r = ThresholdRounder(cls).fit(oof, y); print(f"v3 CV QWK {qwk(y, r.predict(oof)):.4f}")
s = pd.read_csv(f"{a.data}/sample_submission.csv"); s["quality"] = r.predict(tp).astype(int)
s.to_csv(f"{a.out}/submission_113701031_v3.csv", index=False)
