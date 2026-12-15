"""Bias check for the report (Appendix A5): how optimistic are the reported OOF QWK numbers?
(1) early stopping on the outer validation fold  -> replaced by an inner 80/20 split + refit with the chosen iterations
(2) cut-points fitted on all OOF scores            -> cross-fitted: cut-points fitted on 4 folds' OOF, applied to the 5th
Also: kNN neighbour-label feature using alcohol + pH distance only (tests the graph-method explanation).
Run from the repository root: python experiments/exp_nested_eval.py   (needs outputs/ensemble_oof.npz from run_v5.py and report_figs/report_numbers.json from asg3_report_figs.py)"""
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
# (3) nested early stopping for every early-stopped member (LightGBM x3 seeds, ordinal LightGBM x3 seeds, XGBoost, CatBoost)
import xgboost as xgb, catboost as cb
from asg3_ensemble import run_cv, m_rf, m_hgb, m_ebm, m_ridge
def _split(Xa, ya):
    i_a, i_b = train_test_split(np.arange(len(ya)), test_size=0.2, stratify=ya, random_state=0)
    return Xa.iloc[i_a], ya[i_a], Xa.iloc[i_b], ya[i_b]
def n_lgb(Xa, ya, Xb, yb, T, s):
    A, ay, B, by = _split(Xa, ya)
    m = lgb.LGBMRegressor(**dict(LGB, random_state=s)); m.fit(A, ay, eval_set=[(B, by)], callbacks=[lgb.early_stopping(200, verbose=False)])
    m = lgb.LGBMRegressor(**dict(LGB, random_state=s, n_estimators=m.best_iteration_)); m.fit(Xa, ya); return m.predict(Xb), m.predict(T)
def n_ord(Xa, ya, Xb, yb, T, s):
    A, ay, B, by = _split(Xa, ya); pb = np.full(len(Xb), CLASSES[0], float)
    for k in CLASSES[:-1]:
        m = lgb.LGBMClassifier(**dict(LGB, objective="binary", random_state=s)); m.fit(A, (ay > k).astype(int), eval_set=[(B, (by > k).astype(int))], callbacks=[lgb.early_stopping(200, verbose=False)])
        m = lgb.LGBMClassifier(**dict(LGB, objective="binary", random_state=s, n_estimators=m.best_iteration_)); m.fit(Xa, (ya > k).astype(int)); pb += m.predict_proba(Xb)[:, 1]
    return pb, np.zeros(len(T))
def n_xgb(Xa, ya, Xb, yb, T, s):
    A, ay, B, by = _split(Xa, ya); kw = dict(learning_rate=0.02, max_depth=3, min_child_weight=50, subsample=0.8, colsample_bytree=0.7, reg_lambda=5, verbosity=0, random_state=s, n_jobs=2)
    m = xgb.XGBRegressor(n_estimators=5000, early_stopping_rounds=200, **kw); m.fit(A, ay, eval_set=[(B, by)], verbose=False)
    m = xgb.XGBRegressor(n_estimators=m.best_iteration + 1, **kw); m.fit(Xa, ya); return m.predict(Xb), np.zeros(len(T))
def n_cat(Xa, ya, Xb, yb, T, s):
    A, ay, B, by = _split(Xa, ya); kw = dict(learning_rate=0.03, depth=5, l2_leaf_reg=5, verbose=0, random_seed=s, thread_count=2)
    m = cb.CatBoostRegressor(iterations=5000, early_stopping_rounds=200, **kw); m.fit(A, ay, eval_set=(B, by))
    m = cb.CatBoostRegressor(iterations=m.get_best_iteration() + 1, **kw); m.fit(Xa, ya); return m.predict(Xb), np.zeros(len(T))
T0 = X.iloc[:5]
from asg3_ensemble import m_lgb, m_lgb_ordinal, m_xgb, m_cat
PAIRS = {"lgb": (m_lgb, n_lgb), "lgb_ordinal": (m_lgb_ordinal, n_ord), "xgb": (m_xgb, n_xgb), "cat": (m_cat, n_cat)}  # seed 42 only
o_val, o_nest = {}, {}
for k, (f_val, f_nest) in PAIRS.items():
    o_val[k] = run_cv(X, y, T0, f_val, (42,))[0]; o_nest[k] = run_cv(X, y, T0, f_nest, (42,))[0]
R["member_crossfit_es_on_val_vs_nested"] = {k: f"{crossfit(o_val[k], fit_cuts):.4f} vs {crossfit(o_nest[k], fit_cuts):.4f}" for k in PAIRS}
rest = [E["oof_" + n] for n in ["rf", "hgb", "ebm", "ridge"]]   # members without early stopping
a_val = np.mean([o_val[k] for k in PAIRS] + rest, 0); a_nest = np.mean([o_nest[k] for k in PAIRS] + rest, 0)
R["avg8_seed42_crossfit"] = {"es_on_val": crossfit(a_val, fit_cuts), "nested_es": crossfit(a_nest, fit_cuts)}
# (5) pruned tree: cut-points fitted on each training fold's own predictions (validation labels never used)
from sklearn.tree import DecisionTreeRegressor
alpha = json.load(open("report_figs/report_numbers.json"))["tree"]["ccp_alpha"]
pt = np.zeros(len(y), int)
for tr_i, va_i in folds:
    t = DecisionTreeRegressor(min_samples_leaf=20, ccp_alpha=alpha, random_state=0).fit(X.iloc[tr_i], y[tr_i])
    pt[va_i] = apply_cuts(t.predict(X.iloc[va_i]), fit_cuts(t.predict(X.iloc[tr_i]), y[tr_i]))
R["pruned_tree_trainfold_cuts"] = {"qwk": qwk(y, pt)}
# (4) contribution of each member: drop it from the average (cross-fitted QWK)
R["drop_one_member_crossfit"] = {"none (all 8)": crossfit(s8, fit_cuts)}
for n in names: R["drop_one_member_crossfit"][f"without {n}"] = crossfit(np.mean([E["oof_" + m] for m in names if m != n], 0), fit_cuts)
R["single_member_crossfit"] = {n: crossfit(E["oof_" + n], fit_cuts) for n in names}
R = {k: {kk: (round(float(vv), 4) if not isinstance(vv, str) else vv) for kk, vv in v.items()} for k, v in R.items()}
print(json.dumps(R, indent=1)); json.dump(R, open("outputs/nested_eval.json", "w"), indent=1)
