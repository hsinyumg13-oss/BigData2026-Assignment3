"""
Big Data Assignment 3 - Explainable Model for Wine Quality Inference
Student: 113701031

Usage:
    python asg3_pipeline.py --data ./data --final v1   # reproduces Kaggle v1 (public 0.4392)
    python asg3_pipeline.py --data ./data --final v2   # reproduces Kaggle v2 (public 0.4375)
    python asg3_pipeline.py --data ./data --final v4   # v2 + coordinate-ascent thresholds

Outputs (./outputs):
    01_quality_dist.png, 02_feature_corr.png, 03_corr_heatmap.png   -> Report Q1 Preliminary Analysis
    ablation.csv / ablation.md                                       -> Report Q3 Ablation Study
    04_shap_bar.png, 05_shap_beeswarm.png, 06_shap_case_*.png        -> Report Q4 Explainability
    07_lr_coef.png                                                   -> intrinsic baseline explanation
    submission_113701031.csv                                         -> upload to Kaggle
"""
import argparse, json, os, re, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import cohen_kappa_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import lightgbm as lgb

warnings.filterwarnings("ignore")
SEED = 42
N_FOLDS = 5
STUDENT_ID = "113701031"


# ----------------------------------------------------------------- utils
def snake(c):
    return re.sub(r"[^0-9a-zA-Z]+", "_", c.strip()).strip("_").lower()


def qwk(y, p):
    return cohen_kappa_score(y, p, weights="quadratic")


def add_features(df):
    d = df.copy()
    eps = 1e-6
    d["alcohol_x_sulphates"] = d["alcohol"] * d["sulphates"]
    d["total_acidity"] = d["fixed_acidity"] + d["volatile_acidity"] + d["citric_acid"]
    d["free_total_so2_ratio"] = d["free_sulfur_dioxide"] / (d["total_sulfur_dioxide"] + eps)
    d["alcohol_div_density"] = d["alcohol"] / (d["density"] + eps)
    d["sulphates_div_chlorides"] = d["sulphates"] / (d["chlorides"] + eps)
    d["volatile_div_citric"] = d["volatile_acidity"] / (d["citric_acid"] + 0.01)
    return d


class ThresholdRounder:
    """Turns a continuous score into ordinal classes; cut-points tuned to maximise QWK."""

    def __init__(self, classes):
        self.classes = np.array(sorted(classes))
        self.cuts = (self.classes[:-1] + self.classes[1:]) / 2.0  # plain rounding as start

    def _apply(self, x, cuts):
        return self.classes[np.searchsorted(np.sort(cuts), x)]

    def fit(self, x, y):
        f = lambda c: -qwk(y, self._apply(x, c))
        self.cuts = np.sort(minimize(f, self.cuts, method="Nelder-Mead",
                                     options={"maxiter": 2000, "xatol": 1e-4}).x)
        return self

    def predict(self, x):
        return self._apply(x, self.cuts)


class CoordThresholdRounder(ThresholdRounder):
    """Nelder-Mead often stops in a local optimum. Refine each cut-point in turn by grid search
    (coordinate ascent on QWK), restarting from several initialisations; keep the best."""

    def _coord(self, x, y, init, sweeps=4, grid=80):
        c = np.sort(np.array(init, float))
        for _ in range(sweeps):
            for k in range(len(c)):
                lo = c[k - 1] if k > 0 else x.min()
                hi = c[k + 1] if k < len(c) - 1 else x.max()
                cand = np.linspace(lo, hi, grid)
                scores = [qwk(y, self._apply(x, np.r_[c[:k], g, c[k + 1:]])) for g in cand]
                c[k] = cand[int(np.argmax(scores))]
        return np.sort(c)

    def fit(self, x, y):
        inits = [super().fit(x, y).cuts,
                 np.quantile(x, [0.01, 0.05, 0.40, 0.75, 0.97]),
                 (self.classes[:-1] + self.classes[1:]) / 2.0]
        best = max((self._coord(x, y, i) for i in inits), key=lambda c: qwk(y, self._apply(x, c)))
        self.cuts = best
        return self


LGB_REG = dict(objective="regression", learning_rate=0.03, n_estimators=5000,
               num_leaves=7, min_child_samples=100, subsample=0.8, subsample_freq=1,
               colsample_bytree=0.7, reg_lambda=5.0, random_state=SEED, verbose=-1,
               deterministic=True, force_row_wise=True, n_jobs=4)
LGB_CLF = dict(LGB_REG, objective="multiclass")


def cv_lgb(X, y, params, folds, extra=None, classifier=False):
    """Return OOF predictions (continuous for reg, class for clf) and mean best_iter."""
    oof = np.zeros(len(X)); iters = []
    classes = np.sort(np.unique(y))
    for tr, va in folds:
        Xtr, ytr = X.iloc[tr], y[tr]
        if extra is not None:  # extra (original) data only added to the training fold
            Xtr = pd.concat([Xtr, extra[0][X.columns]]); ytr = np.concatenate([ytr, extra[1]])
        M = lgb.LGBMClassifier if classifier else lgb.LGBMRegressor
        m = M(**params)
        m.fit(Xtr, ytr, eval_set=[(X.iloc[va], y[va])],
              callbacks=[lgb.early_stopping(150, verbose=False)])
        iters.append(m.best_iteration_)
        if classifier:
            oof[va] = m.classes_[m.predict_proba(X.iloc[va]).argmax(1)]
        else:
            oof[va] = m.predict(X.iloc[va])
    return oof, int(np.mean(iters))


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="./data")
    ap.add_argument("--extra", default=None, help="optional original UCI/Kaggle wine csv")
    ap.add_argument("--out", default="./outputs")
    ap.add_argument("--final", choices=["v1", "v2", "v4"], default="v4",
                    help="v1: 5-seed full-data refit; v2: 5-seed x 5-fold bagging; "
                         "v4: v2 + coordinate-ascent QWK thresholds")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    train = pd.read_csv(os.path.join(a.data, "train.csv"))
    test = pd.read_csv(os.path.join(a.data, "test.csv"))
    sample = pd.read_csv(os.path.join(a.data, "sample_submission.csv"))
    id_col, tgt_col = sample.columns[0], sample.columns[1]
    rename = {c: snake(c) for c in train.columns if c not in (id_col, tgt_col)}
    train = train.rename(columns=rename); test = test.rename(columns=rename)
    base_feats = [c for c in train.columns if c not in (id_col, tgt_col)]
    y = train[tgt_col].values.astype(int)
    classes = np.sort(np.unique(y))
    print(f"train {train.shape}, test {test.shape}, classes {classes.tolist()}")

    # ---------------- Q1 Preliminary analysis
    vc = train[tgt_col].value_counts().sort_index()
    plt.figure(figsize=(5, 3.2)); plt.bar(vc.index.astype(str), vc.values, color="#4C72B0")
    for i, v in enumerate(vc.values): plt.text(i, v, f"{v/len(y):.1%}", ha="center", va="bottom", fontsize=8)
    plt.xlabel("quality"); plt.ylabel("count"); plt.title("Target distribution (train)")
    plt.tight_layout(); plt.savefig(f"{a.out}/01_quality_dist.png", dpi=200); plt.close()

    sp = train[base_feats + [tgt_col]].corr(method="spearman")[tgt_col].drop(tgt_col).sort_values()
    plt.figure(figsize=(5, 3.6))
    plt.barh(sp.index, sp.values, color=["#C44E52" if v < 0 else "#55A868" for v in sp.values])
    plt.xlabel("Spearman rho with quality"); plt.title("Feature-target correlation")
    plt.tight_layout(); plt.savefig(f"{a.out}/02_feature_corr.png", dpi=200); plt.close()

    cm = train[base_feats].corr()
    plt.figure(figsize=(6, 5)); plt.imshow(cm, cmap="RdBu_r", vmin=-1, vmax=1); plt.colorbar()
    plt.xticks(range(len(base_feats)), base_feats, rotation=90, fontsize=7)
    plt.yticks(range(len(base_feats)), base_feats, fontsize=7)
    plt.title("Feature correlation (Pearson)"); plt.tight_layout()
    plt.savefig(f"{a.out}/03_corr_heatmap.png", dpi=200); plt.close()

    eda = {"n_train": len(train), "n_test": len(test), "class_counts": vc.to_dict(),
           "missing_train": int(train.isna().sum().sum()), "spearman": sp.round(3).to_dict()}

    # ---------------- feature sets
    Xb = train[base_feats]; Tb = test[base_feats]
    Xf = add_features(Xb); Tf = add_features(Tb)
    extra_b = extra_f = None
    if a.extra:
        ex = pd.read_csv(a.extra).rename(columns=lambda c: snake(c))
        ex = ex[[c for c in base_feats] + [snake(tgt_col)]].dropna()
        ey = ex[snake(tgt_col)].values.astype(int)
        extra_b = (ex[base_feats], ey); extra_f = (add_features(ex[base_feats]), ey)
        print(f"extra data rows: {len(ex)}")

    folds = list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(Xb, y))
    rows = []

    # A. Intrinsic baseline: multinomial logistic regression
    oof = np.zeros(len(y))
    for tr, va in folds:
        lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
        lr.fit(Xb.iloc[tr], y[tr]); oof[va] = lr.predict(Xb.iloc[va])
    rows.append(("A", "Logistic Regression (intrinsic, raw feats)", qwk(y, oof)))

    # B. LGBM multiclass, argmax
    oof, _ = cv_lgb(Xb, y, LGB_CLF, folds, classifier=True)
    rows.append(("B", "LightGBM classifier (argmax)", qwk(y, oof)))

    # C. LGBM regression + naive rounding
    oof_reg_b, it_b = cv_lgb(Xb, y, LGB_REG, folds)
    naive = np.clip(np.rint(oof_reg_b), classes.min(), classes.max()).astype(int)
    rows.append(("C", "LightGBM regression + rounding", qwk(y, naive)))

    # D. + QWK-optimised thresholds
    tr_b = ThresholdRounder(classes).fit(oof_reg_b, y)
    rows.append(("D", "C + QWK-optimised thresholds", qwk(y, tr_b.predict(oof_reg_b))))
    final = dict(X=Xb, T=Tb, oof=oof_reg_b, it=it_b, rounder=tr_b, extra=extra_b, tag="D")

    # E. + feature engineering
    oof_reg_f, it_f = cv_lgb(Xf, y, LGB_REG, folds)
    tr_f = ThresholdRounder(classes).fit(oof_reg_f, y)
    rows.append(("E", "D + engineered features", qwk(y, tr_f.predict(oof_reg_f))))
    if rows[-1][2] > rows[-2][2] + 0.002:  # keep simpler model unless FE clearly helps
        final = dict(X=Xf, T=Tf, oof=oof_reg_f, it=it_f, rounder=tr_f, extra=extra_f, tag="E")

    # F. + original data (optional)
    if extra_f is not None:
        Xu, ex_u = final["X"], final["extra"]
        oof_reg_x, it_x = cv_lgb(Xu, y, LGB_REG, folds, extra=ex_u)
        tr_x = ThresholdRounder(classes).fit(oof_reg_x, y)
        s = qwk(y, tr_x.predict(oof_reg_x))
        rows.append(("F", f"{final['tag']} + original UCI data in training", s))
        if s > max(r[2] for r in rows[:-1]):
            final = dict(X=Xu, T=final["T"], oof=oof_reg_x, it=it_x, rounder=tr_x, extra=ex_u, tag="F")

    abl = pd.DataFrame(rows, columns=["id", "setting", "cv_qwk"])
    abl["cv_qwk"] = abl["cv_qwk"].round(4)
    abl.to_csv(f"{a.out}/ablation.csv", index=False)
    with open(f"{a.out}/ablation.md", "w") as fh:
        fh.write("| ID | Setting | 5-fold CV QWK |\n|---|---|---|\n")
        for r in abl.itertuples(): fh.write(f"| {r.id} | {r.setting} | {r.cv_qwk:.4f} |\n")
    print(abl.to_string(index=False))

    # ---------------- final model + submission
    X, T = final["X"], final["T"]
    N_SEEDS = 5
    oof_all, test_pred, models = np.zeros(len(y)), np.zeros(len(T)), []
    if a.final == "v1":  # thresholds from single-seed CV OOF; 5 seeds refit on full train
        oof_all = final["oof"]
        for s in range(N_SEEDS):
            m = lgb.LGBMRegressor(**dict(LGB_REG, n_estimators=int(final["it"] * 1.1), random_state=SEED + s))
            m.fit(X, y); test_pred += m.predict(T) / N_SEEDS; models.append(m)
    else:  # v2: 5 seeds x 5 folds bagging, OOF averaged over seeds
        for s in range(N_SEEDS):
            for tr_i, va_i in StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED + s).split(X, y):
                Xtr, ytr = X.iloc[tr_i], y[tr_i]
                if final["tag"] == "F":
                    Xtr = pd.concat([Xtr, final["extra"][0][X.columns]]); ytr = np.concatenate([ytr, final["extra"][1]])
                m = lgb.LGBMRegressor(**dict(LGB_REG, random_state=SEED + s))
                m.fit(Xtr, ytr, eval_set=[(X.iloc[va_i], y[va_i])],
                      callbacks=[lgb.early_stopping(150, verbose=False)])
                oof_all[va_i] += m.predict(X.iloc[va_i]) / N_SEEDS
                test_pred += m.predict(T) / (N_SEEDS * N_FOLDS)
                models.append(m)
    final["oof"] = oof_all
    Rounder = CoordThresholdRounder if a.final == "v4" else ThresholdRounder
    final["rounder"] = Rounder(classes).fit(oof_all, y)
    cv_final = qwk(y, final["rounder"].predict(oof_all))
    print(f"final model CV QWK: {cv_final:.4f}")
    sub = sample.copy()
    sub[id_col] = test[id_col].values
    sub[tgt_col] = final["rounder"].predict(test_pred).astype(int)
    sub.to_csv(f"{a.out}/submission_{STUDENT_ID}_{a.final}.csv", index=False)
    print("prediction distribution:", sub[tgt_col].value_counts().sort_index().to_dict())

    # ---------------- Q4 explainability
    import shap
    expl = shap.TreeExplainer(models[0])
    Xs = X.sample(min(3000, len(X)), random_state=SEED)
    sv = expl(Xs)
    plt.figure(); shap.plots.bar(sv, max_display=15, show=False)
    plt.title("Global importance: mean |SHAP|"); plt.tight_layout()
    plt.savefig(f"{a.out}/04_shap_bar.png", dpi=200, bbox_inches="tight"); plt.close()
    plt.figure(); shap.plots.beeswarm(sv, max_display=15, show=False)
    plt.title("SHAP beeswarm"); plt.tight_layout()
    plt.savefig(f"{a.out}/05_shap_beeswarm.png", dpi=200, bbox_inches="tight"); plt.close()

    # case studies: one high-quality and one low-quality training sample, correctly classified
    oof_cls = final["rounder"].predict(final["oof"])
    cases = {}
    for name, target in [("high", classes.max() - 1), ("low", classes.min() + 1)]:
        idx = np.where((y == target) & (oof_cls == target))[0]
        if len(idx) == 0: idx = np.where(y == target)[0]
        i = int(idx[0]); sv_i = expl(X.iloc[[i]])
        plt.figure(); shap.plots.waterfall(sv_i[0], max_display=12, show=False)
        plt.title(f"Case {name}: train row {i}, true={y[i]}, pred={oof_cls[i]}")
        plt.tight_layout(); plt.savefig(f"{a.out}/06_shap_case_{name}.png", dpi=200, bbox_inches="tight"); plt.close()
        cases[name] = {"row": i, "true": int(y[i]), "pred": int(oof_cls[i]),
                       "score": round(float(models[0].predict(X.iloc[[i]])[0]), 3)}

    # intrinsic baseline coefficients (LR on standardized raw features; ordinal-ish view via regression)
    from sklearn.linear_model import LinearRegression
    lin = make_pipeline(StandardScaler(), LinearRegression()).fit(Xb, y)
    coef = pd.Series(lin[-1].coef_, index=base_feats).sort_values()
    plt.figure(figsize=(5, 3.6))
    plt.barh(coef.index, coef.values, color=["#C44E52" if v < 0 else "#55A868" for v in coef.values])
    plt.xlabel("standardized coefficient"); plt.title("Intrinsic view: linear model coefficients")
    plt.tight_layout(); plt.savefig(f"{a.out}/07_lr_coef.png", dpi=200); plt.close()

    summary = {"eda": eda, "ablation": abl.to_dict("records"), "final_setting": final["tag"],
               "thresholds": final["rounder"].cuts.round(3).tolist(), "final_cv_qwk": round(cv_final, 4),
               "cases": cases}
    json.dump(summary, open(f"{a.out}/summary.json", "w"), indent=2, default=str)
    print(json.dumps({k: summary[k] for k in ("final_setting", "thresholds", "cases")}, indent=2))


if __name__ == "__main__":
    main()
