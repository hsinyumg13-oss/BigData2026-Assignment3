"""Figures 4a-c of the report (final, enlarged versions). Run after asg3_report_figs.py: python fig4_explain.py"""
import json, os, numpy as np, pandas as pd, lightgbm as lgb, shap
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from asg3_ensemble import LGB
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
os.makedirs("report_figs", exist_ok=True)
tr = pd.read_csv("data/train.csv"); y = tr.quality.astype(int).values; X = tr.drop(columns=["id", "quality"]); F = list(X.columns)
m = lgb.LGBMRegressor(**dict(LGB, random_state=42)); m.fit(X, y)
ex = shap.TreeExplainer(m); sv = ex(X.sample(3000, random_state=42)); sc = ex(X.iloc[[0]])
# ---- (b) global beeswarm, all 11 features
plt.figure(); shap.plots.beeswarm(sv, max_display=11, show=False, plot_size=None, color_bar_label="feature value")
fig = plt.gcf(); fig.set_size_inches(5.0, 3.9)
ax = plt.gca(); ax.tick_params(labelsize=13); ax.set_xlabel("SHAP value (effect on predicted score)", fontsize=13)
plt.title("(b) Global: SHAP values of 3,000 wines", fontsize=13); plt.tight_layout()
plt.savefig("report_figs/fig4b_beeswarm.png", dpi=250, bbox_inches="tight"); plt.close()
# ---- (c) local waterfall, custom so that every value is readable
base = float(sc.base_values[0]); vals = sc.values[0]; xv = X.iloc[0]
order = np.argsort(-np.abs(vals)); top = order[:6]; rest = order[6:]
short = {"total sulfur dioxide": "total SO2", "free sulfur dioxide": "free SO2", "volatile acidity": "volatile acid.", "residual sugar": "resid. sugar", "fixed acidity": "fixed acid."}
names = [f"{short.get(F[i], F[i])} = {xv.iloc[i]:g}" for i in top] + [f"other {len(rest)} features"]
contrib = list(vals[top]) + [vals[rest].sum()]
fig, ax = plt.subplots(figsize=(5.2, 3.9)); cur = base
for k, (n, c) in enumerate(zip(names, contrib)):
    yk = len(names) - k
    ax.barh(yk, c, left=cur, color="#D7385E" if c > 0 else "#2F6DB5", height=0.62)
    ax.text(max(cur, cur + c) + 0.012, yk, f"{c:+.3f}", va="center", fontsize=13, zorder=5, bbox=dict(fc="white", ec="none", pad=0.5))
    cur += c
ax.set_yticks(range(len(names), 0, -1)); ax.set_yticklabels(names, fontsize=13)
ax.axvline(base, color="#888", ls="--", lw=1, zorder=0); ax.axvline(cur, color="#333", lw=1, zorder=0)
ax.text(base + 0.015, 0.55, f"average {base:.3f}", ha="left", va="bottom", fontsize=12, color="#555")
ax.text(cur + 0.01, len(names) + 0.7, f"f(x) = {cur:.3f}", ha="left", fontsize=13, fontweight="bold")
ax.set_xlim(base - 0.05, cur + 0.3); ax.set_ylim(0.3, len(names) + 1.2)
ax.set_xlabel("predicted quality score"); ax.set_title("(c) Local: wine #0 (true 7, predicted 7)", fontsize=13, pad=4)
plt.tight_layout(); plt.savefig("report_figs/fig4c_case.png", dpi=250, bbox_inches="tight"); plt.close()
print("base", round(base, 3), "f(x)", round(cur, 3), dict(zip(names, np.round(contrib, 3))))

# ---- (a) cost-complexity pruned tree (alpha from asg3_report_figs.py)
from sklearn.tree import DecisionTreeRegressor, plot_tree
a = json.load(open("report_figs/report_numbers.json"))["tree"]["ccp_alpha"]
t = DecisionTreeRegressor(min_samples_leaf=20, ccp_alpha=a, random_state=0).fit(X, y)
plt.figure(figsize=(8.5, 3.4)); plot_tree(t, feature_names=F, filled=True, rounded=True, precision=2, fontsize=10, impurity=False)
plt.tight_layout(); plt.savefig("report_figs/fig4a_tree.png", dpi=250); plt.close()
