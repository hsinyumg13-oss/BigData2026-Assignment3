"""
Big Data Assignment 3 - v5: 8-model average + coordinate-ascent QWK thresholds
Student: 113701031

Usage:
    python asg3_ensemble.py --data ./data --out ./outputs
Produces outputs/submission_113701031_v5.csv and outputs/ensemble_oof.npz (per-model OOF / test preds).
Every model is fitted with 5-fold StratifiedKFold; test predictions are the mean of the fold models.
"""
import argparse, os, json, warnings
import numpy as np, pandas as pd
import lightgbm as lgb, xgboost as xgb, catboost as cb
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from interpret.glassbox import ExplainableBoostingRegressor

warnings.filterwarnings("ignore")
STUDENT_ID = "113701031"
CLASSES = np.arange(3, 9)


def qwk(y, p, k=CLASSES):
    """Quadratic weighted kappa (same definition as Kaggle / sklearn weights='quadratic')."""
    n = len(k); yi = np.searchsorted(k, y); pi = np.searchsorted(k, p)
    O = np.bincount(yi * n + pi, minlength=n * n).reshape(n, n).astype(float)
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    W = (np.subtract.outer(np.arange(n), np.arange(n)) ** 2) / (n - 1) ** 2
    return 1 - (W * O).sum() / (W * E).sum()


def apply_cuts(x, cuts):
    return CLASSES[np.searchsorted(np.sort(cuts), x)]


def fit_cuts(x, y, sweeps=4, grid=80):
    """Nelder-Mead start + coordinate ascent on each cut-point, multiple initialisations."""
    nm = minimize(lambda c: -qwk(y, apply_cuts(x, c)), (CLASSES[:-1] + CLASSES[1:]) / 2,
                  method="Nelder-Mead", options={"maxiter": 2000, "xatol": 1e-4}).x
    inits = [np.sort(nm), np.quantile(x, [0.01, 0.05, 0.40, 0.75, 0.97]), (CLASSES[:-1] + CLASSES[1:]) / 2]
    best, best_s = None, -1
    for c in inits:
        c = np.sort(np.array(c, float))
        for _ in range(sweeps):
            for j in range(len(c)):
                lo = c[j - 1] if j > 0 else x.min(); hi = c[j + 1] if j < len(c) - 1 else x.max()
                cand = np.linspace(lo, hi, grid)
                c[j] = cand[int(np.argmax([qwk(y, apply_cuts(x, np.r_[c[:j], g, c[j + 1:]])) for g in cand]))]
        s = qwk(y, apply_cuts(x, c))
        if s > best_s: best, best_s = np.sort(c), s
    return best


LGB = dict(objective="regression", learning_rate=0.03, n_estimators=5000, num_leaves=7, min_child_samples=100,
           subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0, verbose=-1,
           deterministic=True, force_row_wise=True, n_jobs=2)


def run_cv(X, y, T, fit_predict, seeds=(42,)):
    oof = np.zeros(len(y)); tp = np.zeros(len(T))
    for s in seeds:
        for a, b in StratifiedKFold(5, shuffle=True, random_state=s).split(X, y):
            pb, pt = fit_predict(X.iloc[a], y[a], X.iloc[b], y[b], T, s)
            oof[b] += pb / len(seeds); tp += pt / (5 * len(seeds))
    return oof, tp


def m_lgb(Xa, ya, Xb, yb, T, s):
    m = lgb.LGBMRegressor(**dict(LGB, random_state=s))
    m.fit(Xa, ya, eval_set=[(Xb, yb)], callbacks=[lgb.early_stopping(200, verbose=False)])
    return m.predict(Xb), m.predict(T)


def m_lgb_ordinal(Xa, ya, Xb, yb, T, s):
    # E[y] = 3 + sum_k P(y > k): one binary LightGBM per cut
    pb = np.full(len(Xb), CLASSES[0], float); pt = np.full(len(T), CLASSES[0], float)
    for k in CLASSES[:-1]:
        m = lgb.LGBMClassifier(**dict(LGB, objective="binary", random_state=s))
        m.fit(Xa, (ya > k).astype(int), eval_set=[(Xb, (yb > k).astype(int))],
              callbacks=[lgb.early_stopping(200, verbose=False)])
        pb += m.predict_proba(Xb)[:, 1]; pt += m.predict_proba(T)[:, 1]
    return pb, pt


def m_xgb(Xa, ya, Xb, yb, T, s):
    m = xgb.XGBRegressor(n_estimators=5000, learning_rate=0.02, max_depth=3, min_child_weight=50, subsample=0.8,
                         colsample_bytree=0.7, reg_lambda=5, early_stopping_rounds=200, verbosity=0,
                         random_state=s, n_jobs=2)
    m.fit(Xa, ya, eval_set=[(Xb, yb)], verbose=False); return m.predict(Xb), m.predict(T)


def m_cat(Xa, ya, Xb, yb, T, s):
    m = cb.CatBoostRegressor(iterations=5000, learning_rate=0.03, depth=5, l2_leaf_reg=5, verbose=0,
                             random_seed=s, early_stopping_rounds=200, thread_count=2)
    m.fit(Xa, ya, eval_set=(Xb, yb)); return m.predict(Xb), m.predict(T)


def m_rf(Xa, ya, Xb, yb, T, s):
    m = RandomForestRegressor(500, min_samples_leaf=20, max_features=0.5, n_jobs=2, random_state=s)
    m.fit(Xa, ya); return m.predict(Xb), m.predict(T)


def m_hgb(Xa, ya, Xb, yb, T, s):
    m = HistGradientBoostingRegressor(max_leaf_nodes=7, learning_rate=0.03, max_iter=2000, min_samples_leaf=100,
                                      l2_regularization=5, early_stopping=True, random_state=s)
    m.fit(Xa, ya); return m.predict(Xb), m.predict(T)


def m_ebm(Xa, ya, Xb, yb, T, s):
    m = ExplainableBoostingRegressor(interactions=10, outer_bags=8, random_state=s, n_jobs=2)
    m.fit(Xa, ya); return m.predict(Xb), m.predict(T)


def m_ridge(Xa, ya, Xb, yb, T, s):
    m = make_pipeline(StandardScaler(), Ridge(1.0)); m.fit(Xa, ya); return m.predict(Xb), m.predict(T)


MODELS = {"lgb": (m_lgb, (42, 43, 44)), "lgb_ordinal": (m_lgb_ordinal, (42, 43, 44)), "xgb": (m_xgb, (42,)),
          "cat": (m_cat, (42,)), "rf": (m_rf, (42,)), "hgb": (m_hgb, (42,)), "ebm": (m_ebm, (42,)),
          "ridge": (m_ridge, (42,))}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default="./data"); ap.add_argument("--out", default="./outputs")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    tr = pd.read_csv(os.path.join(a.data, "train.csv")); te = pd.read_csv(os.path.join(a.data, "test.csv"))
    sample = pd.read_csv(os.path.join(a.data, "sample_submission.csv"))
    feats = [c for c in te.columns if c != "id"]
    X, T, y = tr[feats], te[feats], tr["quality"].astype(int).values
    oofs, tests, report = {}, {}, {}
    for name, (fn, seeds) in MODELS.items():
        oofs[name], tests[name] = run_cv(X, y, T, fn, seeds)
        c = fit_cuts(oofs[name], y); report[name] = round(float(qwk(y, apply_cuts(oofs[name], c))), 4)
        print(f"{name:12s} CV QWK {report[name]:.4f}", flush=True)
    oof = np.mean([oofs[n] for n in MODELS], 0); tp = np.mean([tests[n] for n in MODELS], 0)
    cuts = fit_cuts(oof, y); cv = qwk(y, apply_cuts(oof, cuts)); report["average_8"] = round(float(cv), 4)
    print(f"8-model average CV QWK {cv:.4f}  cuts {np.round(cuts, 3)}")
    sub = sample.copy(); sub["quality"] = apply_cuts(tp, cuts).astype(int)
    sub.to_csv(os.path.join(a.out, f"submission_{STUDENT_ID}_v5.csv"), index=False)
    print("prediction distribution:", sub["quality"].value_counts().sort_index().to_dict())
    np.savez(os.path.join(a.out, "ensemble_oof.npz"), **{f"oof_{k}": v for k, v in oofs.items()},
             **{f"test_{k}": v for k, v in tests.items()})
    json.dump({"cv_qwk": report, "cuts": np.round(cuts, 4).tolist()}, open(os.path.join(a.out, "ensemble_summary.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
