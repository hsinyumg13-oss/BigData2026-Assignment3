"""Report Figure 2a: model framework with the training (OOF) and test data flows drawn separately."""
import os
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
fig, ax = plt.subplots(figsize=(10, 3.1)); ax.axis("off"); ax.set_xlim(-2, 100); ax.set_ylim(-1, 33)
def box(x, y, w, h, t, c, fs=7.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=c, ec="#444", lw=0.8))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs)
def arr(x1, y1, x2, y2, c="#333", ls="-"):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="->", lw=1.1, color=c, linestyle=ls))
TR, TE = "#2F6DB5", "#C46A1A"
box(0, 22, 12, 8, "train.csv\n15,000 wines\n(with labels)", "#EEF2F7")
box(0, 4, 12, 8, "test.csv\n10,000 wines\n(no labels)", "#FBEFE3")
box(17, 13, 21, 17, "Stage 1: 8 regressors,\nstratified 5-fold CV\nLightGBM (3 seeds), ordinal LGBM,\nXGBoost, CatBoost, RandomForest,\nHistGB, EBM, Ridge", "#DCE8F5")
box(43, 22, 15, 8, "Stage 2: average\nOOF scores s(x)\n(training wines)", "#DCE8F5")
box(43, 4, 15, 8, "Stage 2: average\ntest scores s(x)\n(mean of fold models)", "#FBEFE3")
box(63, 22, 17, 8, "Stage 3: fit 5 QWK\ncut-points on OOF only\n(Nelder-Mead + coord. ascent)", "#FBE8D3")
box(63, 4, 17, 8, "apply the same\n5 cut-points\nto test scores", "#FBE8D3")
box(84, 4, 15, 8, "quality 3-8\n-> Kaggle submission", "#EEF2F7")
box(84, 22, 15, 8, "Explanations: TreeSHAP\non LightGBM; pruned tree\n& EBM as cross-check", "#F3E6F5", 7)
arr(12, 26, 17, 24, TR); arr(12, 8, 17, 17, TE)
arr(38, 24, 43, 26, TR); arr(38, 18, 43, 8, TE)
arr(58, 26, 63, 26, TR); arr(58, 8, 63, 8, TE); arr(71.5, 22, 71.5, 12.6, "#555", "--"); arr(80, 8, 84, 8, TE)
ax.text(73, 17, "cut-points", fontsize=7, color="#555")
ax.text(0, -0.8, "blue arrows: training wines (labels used)    orange arrows: test wines (labels never used)", fontsize=7, color="#444")
plt.tight_layout(); os.makedirs("report_figs", exist_ok=True); plt.savefig("report_figs/fig2a_framework.png", dpi=220)
