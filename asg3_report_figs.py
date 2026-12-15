"""Reproduces every number and figure used in the Assignment 3 report.
Usage: python asg3_report_figs.py --data ./data --ens ./outputs/ensemble_oof.npz --out ./report_figs
(run asg3_ensemble.py first to create ensemble_oof.npz)"""
import argparse, os, json, warnings
import numpy as np, pandas as pd, lightgbm as lgb
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, GridSearchCV, KFold
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeRegressor, plot_tree
from scipy.optimize import minimize
from asg3_ensemble import qwk, apply_cuts, fit_cuts, LGB, CLASSES
warnings.filterwarnings("ignore")
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GREY, RED, GREEN = "#2F6DB5", "#E08A2C", "#9AA3AD", "#C44E52", "#4C9A5F"

ap = argparse.ArgumentParser(); ap.add_argument("--data", default="./data"); ap.add_argument("--ens", default="./outputs/ensemble_oof.npz"); ap.add_argument("--out", default="./report_figs")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
tr = pd.read_csv(f"{a.data}/train.csv"); te = pd.read_csv(f"{a.data}/test.csv")
y = tr.quality.astype(int).values; X = tr.drop(columns=["id", "quality"]); F = list(X.columns)
folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y))
nm_cuts = lambda s, yy: np.sort(minimize(lambda c: -qwk(yy, apply_cuts(s, c)), (CLASSES[:-1] + CLASSES[1:]) / 2,
                                         method="Nelder-Mead", options={"maxiter": 2000, "xatol": 1e-4}).x)
R = {}

# ---------------- Q1: data overview figure
fig, ax = plt.subplots(1, 3, figsize=(10, 2.6))
vc = pd.Series(y).value_counts().sort_index()
ax[0].bar(vc.index.astype(str), vc.values, color=BLUE)
for i, v in enumerate(vc.values): ax[0].text(i, v, f"{v/len(y):.1%}", ha="center", va="bottom", fontsize=7)
ax[0].set_title("(a) Quality distribution (train)"); ax[0].set_xlabel("quality"); ax[0].set_ylabel("count")
sp = tr[F + ["quality"]].corr(method="spearman")["quality"].drop("quality").sort_values()
ax[1].barh(sp.index, sp.values, color=[RED if v < 0 else GREEN for v in sp.values])
ax[1].set_title("(b) Spearman correlation with quality"); ax[1].tick_params(axis="y", labelsize=7)
bins = np.arange(8.5, 14.6, 0.5); g = tr.groupby(pd.cut(tr.alcohol, bins)).quality.agg(["mean", "count"])
g = g[g["count"] >= 30]; mids = [iv.mid for iv in g.index]
ax[2].plot(mids, g["mean"], "o-", color=BLUE, ms=3); ax[2].set_title("(c) Mean quality vs. alcohol")
ax[2].set_xlabel("alcohol (% vol, 0.5 bins)"); ax[2].set_ylabel("mean quality")
plt.tight_layout(); plt.savefig(f"{a.out}/fig1_data.png", dpi=220); plt.close()
R["class_share"] = (vc / len(y)).round(4).to_dict(); R["spearman"] = sp.round(3).to_dict()
R["alcohol_bins"] = {str(k): round(v, 3) for k, v in g["mean"].items()}

# ---------------- models for ablation (same 5 folds, thresholds fitted on OOF)
def cv(fit_pred):
    o = np.zeros(len(y))
    for tr_i, va_i in folds: o[va_i] = fit_pred(X.iloc[tr_i], y[tr_i], X.iloc[va_i], y[va_i])
    return o
def lgb_reg(Xa, ya, Xb, yb, Xu=None):
    m = lgb.LGBMRegressor(**dict(LGB, random_state=42)); m.fit(Xa, ya, eval_set=[(Xb, yb)], callbacks=[lgb.early_stopping(200, verbose=False)]); return m.predict(Xb)
def lgb_clf(Xa, ya, Xb, yb):
    m = lgb.LGBMClassifier(**dict(LGB, objective="multiclass", random_state=42)); m.fit(Xa, ya, eval_set=[(Xb, yb)], callbacks=[lgb.early_stopping(200, verbose=False)]); return m.predict(Xb)
def logreg(Xa, ya, Xb, yb):
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)); m.fit(Xa, ya); return m.predict(Xb)
def ridge(Xa, ya, Xb, yb):
    m = make_pipeline(StandardScaler(), Ridge(1.0)); m.fit(Xa, ya); return m.predict(Xb)
path = DecisionTreeRegressor(min_samples_leaf=20, random_state=0).cost_complexity_pruning_path(X, y)
alphas = np.unique(np.quantile(path.ccp_alphas, np.linspace(0.5, 0.999, 40)))
gs = GridSearchCV(DecisionTreeRegressor(min_samples_leaf=20, random_state=0), {"ccp_alpha": alphas},
                  cv=KFold(5, shuffle=True, random_state=1), scoring="neg_mean_squared_error", n_jobs=2).fit(X, y)
ALPHA = gs.best_params_["ccp_alpha"]
def tree(Xa, ya, Xb, yb):
    m = DecisionTreeRegressor(min_samples_leaf=20, ccp_alpha=ALPHA, random_state=0); m.fit(Xa, ya); return m.predict(Xb)

E = np.load(a.ens); NAMES = ["lgb", "lgb_ordinal", "xgb", "cat", "rf", "hgb", "ebm", "ridge"]
s_lgb = E["oof_lgb"]; s_avg = np.mean([E["oof_" + n] for n in NAMES], 0)
o_lgb1 = cv(lgb_reg)                                            # single-seed LightGBM regression
Xfe = X.assign(alcohol_x_sulphates=X.alcohol * X.sulphates, total_acidity=X["fixed acidity"] + X["volatile acidity"] + X["citric acid"],
               free_total_so2_ratio=X["free sulfur dioxide"] / (X["total sulfur dioxide"] + 1e-6), alcohol_div_density=X.alcohol / X.density)
o_fe = np.zeros(len(y))
for tr_i, va_i in folds: o_fe[va_i] = lgb_reg(Xfe.iloc[tr_i], y[tr_i], Xfe.iloc[va_i], y[va_i])
o_tree = cv(tree); o_ridge = cv(ridge)
rows = [
    ("Intrinsic", "Logistic regression (argmax)", qwk(y, cv(logreg)), None),
    ("Intrinsic", "Ridge regression + coord. thresholds", qwk(y, apply_cuts(o_ridge, fit_cuts(o_ridge, y))), None),
    ("Intrinsic", f"Pruned decision tree ({gs.best_estimator_.get_n_leaves()} leaves) + coord. thr.", qwk(y, apply_cuts(o_tree, fit_cuts(o_tree, y))), None),
    ("Intrinsic", "EBM + coord. thresholds", qwk(y, apply_cuts(E["oof_ebm"], fit_cuts(E["oof_ebm"], y))), None),
    ("Post-hoc", "LightGBM classifier (argmax)", qwk(y, cv(lgb_clf)), None),
    ("Post-hoc", "LightGBM regression + rounding", qwk(y, np.clip(np.rint(o_lgb1), 3, 8)), None),
    ("Post-hoc", "  + Nelder-Mead QWK thresholds (v1)", qwk(y, apply_cuts(o_lgb1, nm_cuts(o_lgb1, y))), 0.4392),
    ("Post-hoc", "  + engineered features", qwk(y, apply_cuts(o_fe, nm_cuts(o_fe, y))), None),
    ("Post-hoc", "  + 3-seed bagging, coord.-ascent thresholds (v4*)", qwk(y, apply_cuts(s_lgb, fit_cuts(s_lgb, y))), 0.4459),
    ("Post-hoc", "  + average of 8 models (v5)", qwk(y, apply_cuts(s_avg, fit_cuts(s_avg, y))), 0.4459),
]
# cross-fitted QWK: cut-points fitted on the OOF scores of four folds, applied to the fifth (no label reuse)
fid = np.zeros(len(y), int)
for k, (_, va) in enumerate(folds): fid[va] = k
def crossfit(sc, fitter):
    p = np.zeros(len(y), int)
    for k in range(5): p[fid == k] = apply_cuts(sc[fid == k], fitter(sc[fid != k], y[fid != k]))
    return qwk(y, p)
xf = [rows[0][2], crossfit(o_ridge, fit_cuts), crossfit(o_tree, fit_cuts), crossfit(E["oof_ebm"], fit_cuts), rows[4][2], rows[5][2],
      crossfit(o_lgb1, nm_cuts), crossfit(o_fe, nm_cuts), crossfit(s_lgb, fit_cuts), crossfit(s_avg, fit_cuts)]
abl = pd.DataFrame(rows, columns=["family", "setting", "cv_qwk", "public"]); abl["cv_qwk"] = abl.cv_qwk.round(4)
abl.insert(3, "crossfit_qwk", np.round(xf, 4))
abl.to_csv(f"{a.out}/ablation_report.csv", index=False); print(abl.to_string(index=False)); R["ablation"] = abl.to_dict("records")
R["tree"] = {"ccp_alpha": ALPHA, "leaves": int(gs.best_estimator_.get_n_leaves()), "depth": int(gs.best_estimator_.get_depth())}

# paired honest comparison: Nelder-Mead vs coordinate ascent thresholds on the same score
d = []
for i in range(10):
    idx = np.random.default_rng(100 + i).permutation(len(y)); p, q = idx[:7500], idx[7500:]
    d.append(qwk(y[q], apply_cuts(s_lgb[q], fit_cuts(s_lgb[p], y[p]))) - qwk(y[q], apply_cuts(s_lgb[q], nm_cuts(s_lgb[p], y[p]))))
R["coord_minus_nm_halfsplit"] = {"mean": round(float(np.mean(d)), 4), "std": round(float(np.std(d)), 4), "wins": float(np.mean(np.array(d) > 0))}
print("coord - NM (held-out halves):", R["coord_minus_nm_halfsplit"])
c_nm, c_co = nm_cuts(s_lgb, y), fit_cuts(s_lgb, y); R["cuts_nm"] = c_nm.round(3).tolist(); R["cuts_coord"] = c_co.round(3).tolist()

# ---------------- Q3 fig: predicted distribution under different decision rules
fig, ax = plt.subplots(1, 2, figsize=(10, 2.6))
dist = pd.DataFrame({"true": pd.Series(y).value_counts(normalize=True),
                     "rounding": pd.Series(np.clip(np.rint(s_lgb), 3, 8)).value_counts(normalize=True),
                     "Nelder-Mead thr.": pd.Series(apply_cuts(s_lgb, c_nm)).value_counts(normalize=True),
                     "coord.-ascent thr.": pd.Series(apply_cuts(s_lgb, c_co)).value_counts(normalize=True)}).reindex(CLASSES).fillna(0)
dist.plot.bar(ax=ax[0], color=[GREY, ORANGE, RED, BLUE], width=0.8, rot=0)
ax[0].set_title("(a) Share of each predicted class (OOF)"); ax[0].set_xlabel("quality"); ax[0].legend(fontsize=7, frameon=False)
ax[1].hist(s_lgb, bins=80, color=GREY); 
for c in c_nm: ax[1].axvline(c, color=RED, ls="--", lw=1)
for c in c_co: ax[1].axvline(c, color=BLUE, lw=1.2)
ax[1].set_title("(b) OOF scores and cut-points"); ax[1].plot([],[],color=RED,ls="--",label="Nelder-Mead"); ax[1].plot([],[],color=BLUE,label="coord. ascent"); ax[1].legend(fontsize=7,frameon=False); ax[1].set_xlabel("predicted score")
plt.tight_layout(); plt.savefig(f"{a.out}/fig3_thresholds.png", dpi=220); plt.close()
R["pred_dist"] = dist.round(4).to_dict()

# ---------------- Q2 fig: trade-off
pts = [("Logistic reg.", 1, rows[0][2]), ("Ridge", 1.5, rows[1][2]), ("Pruned tree\n(6 rules)", 2, rows[2][2]),
       ("EBM", 3, rows[3][2]), ("LightGBM\n+SHAP", 4, rows[8][2]), ("8-model avg\n+SHAP", 5, rows[9][2])]
fig, axx = plt.subplots(figsize=(4.6, 2.6))
for nme, xx, yy in pts:
    axx.scatter(xx, yy, color=BLUE if "SHAP" in nme else GREEN, s=30, zorder=3); axx.annotate(nme, (xx, yy), textcoords="offset points", xytext=(14 if nme.startswith("Logistic") else 0, 6), ha="center", fontsize=7)
axx.set_xticks([1, 2, 3, 4, 5]); axx.set_xticklabels(["linear", "rules", "additive", "boosted\ntrees", "ensemble"], fontsize=7)
axx.set_ylabel("5-fold CV QWK"); axx.set_ylim(0.33, 0.44); axx.set_title("Explainability vs. performance (green: intrinsic)")
plt.tight_layout(); plt.savefig(f"{a.out}/fig2b_tradeoff.png", dpi=220); plt.close()

# ---------------- Q4: pruned tree + case study
t = DecisionTreeRegressor(min_samples_leaf=20, ccp_alpha=ALPHA, random_state=0).fit(X, y)
fig = plt.figure(figsize=(10, 3.0)); plot_tree(t, feature_names=F, filled=True, rounded=True, precision=2, fontsize=7, impurity=False)
plt.tight_layout(); plt.savefig(f"{a.out}/fig4a_tree.png", dpi=220); plt.close()
import shap
m = lgb.LGBMRegressor(**dict(LGB, random_state=42)); m.fit(X, y)  # full-data model for explanation
expl = shap.TreeExplainer(m); sv = expl(X.sample(3000, random_state=42))
CASE = 0  # first training wine; true quality 7
svc = expl(X.iloc[[CASE]])
fig = plt.figure(figsize=(4.8, 3.0)); shap.plots.beeswarm(sv, max_display=8, show=False, plot_size=None)
plt.gcf().set_size_inches(4.8, 3.0); plt.title("Global: SHAP beeswarm (3,000 samples)", fontsize=9); plt.tight_layout(); plt.savefig(f"{a.out}/fig4b_beeswarm.png", dpi=220, bbox_inches="tight"); plt.close()
fig = plt.figure(figsize=(5.6, 3.2)); shap.plots.waterfall(svc[0], max_display=8, show=False)
plt.gcf().set_size_inches(5.6, 3.2); plt.title(f"Local: wine #{CASE} (true quality {y[CASE]})", fontsize=9); plt.tight_layout(); plt.savefig(f"{a.out}/fig4c_case.png", dpi=220, bbox_inches="tight"); plt.close()
leaf_path = t.decision_path(X.iloc[[CASE]]).indices; tt = t.tree_
R["case"] = {"row": CASE, "true": int(y[CASE]), "features": X.iloc[CASE].round(4).to_dict(),
             "lgb_score": round(float(m.predict(X.iloc[[CASE]])[0]), 3), "lgb_class": int(apply_cuts(m.predict(X.iloc[[CASE]]), c_co)[0]),
             "shap_base": round(float(svc.base_values[0]), 3), "shap": dict(sorted({F[i]: round(float(v), 3) for i, v in enumerate(svc.values[0])}.items(), key=lambda kv: -abs(kv[1]))),
             "tree_path": [f"{F[tt.feature[n]]} {'<=' if X.iloc[CASE, tt.feature[n]] <= tt.threshold[n] else '>'} {tt.threshold[n]:.3f}" for n in leaf_path if tt.children_left[n] != -1],
             "tree_leaf_value": round(float(t.predict(X.iloc[[CASE]])[0]), 3)}
R["shap_mean_abs"] = dict(sorted({F[i]: round(float(v), 4) for i, v in enumerate(np.abs(sv.values).mean(0))}.items(), key=lambda kv: -kv[1]))
R["oof_corr_lgb_vs_others"] = {n: round(float(np.corrcoef(s_lgb, E["oof_" + n])[0, 1]), 4) for n in NAMES[1:]}
json.dump(R, open(f"{a.out}/report_numbers.json", "w"), indent=1, default=float)
print(json.dumps({k: R[k] for k in ["tree", "cuts_nm", "cuts_coord", "case", "shap_mean_abs", "oof_corr_lgb_vs_others"]}, indent=1, default=float))
