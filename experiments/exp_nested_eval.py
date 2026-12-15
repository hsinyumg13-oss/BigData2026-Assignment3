"""Bias check for the report (Appendix A5): how optimistic are the reported OOF QWK numbers?
(1) early stopping on the outer validation fold  -> replaced by an inner 80/20 split + refit with the chosen iterations
(2) cut-points fitted on all OOF scores            -> cross-fitted: cut-points fitted on 4 folds' OOF, applied to the 5th
Also: kNN neighbour-label feature using alcohol + pH distance only (tests the graph-method explanation).
Run from the repository root: python experiments/exp_nested_eval.py   (needs outputs/ensemble_oof.npz from run_v5.py)"""
import sys; sys.path.insert(0, ".")
import json, numpy as np, pandas as pd, lightgbm as lgb
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from asg3_ensemble import qwk, apply_cuts, fit_cuts, LGB, CLASSES
tr = pd.read_csv("data/train.csv"); y = tr.quality.astype(int).values; X = tr.drop(columns=["id", "quality"])
folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y))
fid = np.zeros(len(y), int)
for k, (_, va) in enumerate(folds): fid[va] = k
nm = lambda s, yy: np.sort(minimize(lambda c: -qwk(yy, apply_cuts(s, c)), (CLASSES[:-1] + CLASSES[1:]) / 2, method="Nelder-Mead", options={"maxiter": 2000, "xatol": 1e-4}).x)
def crossfit(s, fitter):
    p = np.zeros(len(y), int)
    for k in range(5): p[fid == k] = apply_cuts(s[fid == k], fitter(s[fid != k], y[fid != k]))
    return qwk(y, p)
def oof_lgb(nested):
    o = np.zeros(len(y))
    for tr_i, va_i in folds:
        if nested:
            a, b = train_test_split(tr_i, test_size=0.2, stratify=y[tr_i], random_state=0)
            m = lgb.LGBMRegressor(**dict(LGB, random_state=42)); m.fit(X.iloc[a], y[a], eval_set=[(X.iloc[b], y[b])], callbacks=[lgb.early_stopping(200, verbose=False)])
            m = lgb.LGBMRegressor(**dict(LGB, random_state=42, n_estimators=m.best_iteration_)); m.fit(X.iloc[tr_i], y[tr_i])
        else:
            m = lgb.LGBMRegressor(**dict(LGB, random_state=42)); m.fit(X.iloc[tr_i], y[tr_i], eval_set=[(X.iloc[va_i], y[va_i])], callbacks=[lgb.early_stopping(200, verbose=False)])
        o[va_i] = m.predict(X.iloc[va_i])
    return o
R = {}
for name, s in [("lgb_es_on_val", oof_lgb(False)), ("lgb_nested_es", oof_lgb(True))]:
    R[name] = {"insample_coord": qwk(y, apply_cuts(s, fit_cuts(s, y))), "crossfit_coord": crossfit(s, fit_cuts),
               "insample_nm": qwk(y, apply_cuts(s, nm(s, y))), "crossfit_nm": crossfit(s, nm)}
E = np.load("outputs/ensemble_oof.npz"); names = ["lgb", "lgb_ordinal", "xgb", "cat", "rf", "hgb", "ebm", "ridge"]
s8 = np.mean([E["oof_" + n] for n in names], 0)
R["avg8_es_on_val"] = {"insample_coord": qwk(y, apply_cuts(s8, fit_cuts(s8, y))), "crossfit_coord": crossfit(s8, fit_cuts)}
# graph explanation check: neighbour mean label with different distance spaces
def knn_feat(cols, K=100):
    Z = StandardScaler().fit_transform(X[cols]); o = np.zeros(len(y))
    for tr_i, va_i in folds:
        nn = NearestNeighbors(n_neighbors=K).fit(Z[tr_i]); o[va_i] = y[tr_i][nn.kneighbors(Z[va_i], return_distance=False)].mean(1)
    return qwk(y, apply_cuts(o, fit_cuts(o, y)))
R["knn_label_mean_k100"] = {"all_11_features": knn_feat(list(X.columns)), "alcohol_pH_only": knn_feat(["alcohol", "pH"]), "alcohol_only": knn_feat(["alcohol"])}
R = {k: {kk: round(float(vv), 4) for kk, vv in v.items()} for k, v in R.items()}
print(json.dumps(R, indent=1)); json.dump(R, open("outputs/nested_eval.json", "w"), indent=1)
