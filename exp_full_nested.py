"""Fully nested evaluation (report Section A5): for each outer fold, models are trained on the other four folds only,
cut-points are fitted on inner 5-fold OOF predictions inside those four folds, and the outer fold is scored.
No label of the outer fold is used for training, early stopping or cut-points.
Run from the repository root: python experiments/exp_full_nested.py   (needs report_figs/report_numbers.json)"""
import sys; sys.path.insert(0, ".")
import json, numpy as np, pandas as pd, lightgbm as lgb
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.tree import DecisionTreeRegressor
from asg3_ensemble import qwk, apply_cuts, fit_cuts, LGB, CLASSES
tr = pd.read_csv("data/train.csv"); y = tr.quality.astype(int).values; X = tr.drop(columns=["id", "quality"])
nm = lambda s, yy: np.sort(minimize(lambda c: -qwk(yy, apply_cuts(s, c)), (CLASSES[:-1] + CLASSES[1:]) / 2, method="Nelder-Mead", options={"maxiter": 2000, "xatol": 1e-4}).x)
def lgb_fit_predict(Xa, ya, Xb):
    """early stopping on an inner 80/20 split of the training data, then refit on all training data"""
    a, b = train_test_split(np.arange(len(ya)), test_size=0.2, stratify=ya, random_state=0)
    m = lgb.LGBMRegressor(**dict(LGB, random_state=42)); m.fit(Xa.iloc[a], ya[a], eval_set=[(Xa.iloc[b], ya[b])], callbacks=[lgb.early_stopping(200, verbose=False)])
    m = lgb.LGBMRegressor(**dict(LGB, random_state=42, n_estimators=m.best_iteration_)); m.fit(Xa, ya); return m.predict(Xb)
alpha = json.load(open("report_figs/report_numbers.json"))["tree"]["ccp_alpha"]
def tree_fit_predict(Xa, ya, Xb):
    return DecisionTreeRegressor(min_samples_leaf=20, ccp_alpha=alpha, random_state=0).fit(Xa, ya).predict(Xb)
def fully_nested(fit_predict, fitters):
    preds = {k: np.zeros(len(y), int) for k in fitters}
    for tr_i, va_i in StratifiedKFold(5, shuffle=True, random_state=42).split(X, y):
        Xo, yo = X.iloc[tr_i], y[tr_i]
        inner = np.zeros(len(yo))
        for a, b in StratifiedKFold(5, shuffle=True, random_state=7).split(Xo, yo):
            inner[b] = fit_predict(Xo.iloc[a], yo[a], Xo.iloc[b])
        outer = fit_predict(Xo, yo, X.iloc[va_i])
        for k, f in fitters.items(): preds[k][va_i] = apply_cuts(outer, f(inner, yo))
    return {k: round(float(qwk(y, p)), 4) for k, p in preds.items()}
R = {"lightgbm_single_seed": fully_nested(lgb_fit_predict, {"coordinate_ascent": fit_cuts, "nelder_mead": nm}),
     "pruned_tree": fully_nested(tree_fit_predict, {"coordinate_ascent": fit_cuts})}
print(json.dumps(R, indent=1)); json.dump(R, open("outputs/full_nested.json", "w"), indent=1)
