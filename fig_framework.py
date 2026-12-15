import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
fig,ax=plt.subplots(figsize=(10,2.7)); ax.axis("off"); ax.set_xlim(-2,100); ax.set_ylim(0,30)
def box(x,y,w,h,t,c,fs=7.5):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.4,rounding_size=1.2",fc=c,ec="#444",lw=0.8)); ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=fs)
def arr(x1,y1,x2,y2): ax.annotate("",(x2,y2),(x1,y1),arrowprops=dict(arrowstyle="->",lw=1,color="#333"))
box(0,11,11,8,"train.csv\n15,000 wines\n11 features","#EEF2F7")
box(15,20,19,8,"Stage 1: regressors (5-fold OOF)\nLightGBM x3 seeds, ordinal LGBM,\nXGB, CatBoost, RF, HistGB","#DCE8F5")
box(15,2,19,8,"Intrinsic models\nEBM (additive shape functions)\nRidge (linear)","#DFF0E3")
box(39,11,15,8,"Stage 2: average\ncontinuous quality\nscore s(x)","#DCE8F5")
box(59,11,17,8,"Stage 3: QWK cut-points\nNelder-Mead init +\ncoordinate ascent on OOF","#FBE8D3")
box(81,11,17,8,"quality in {3..8}\n-> Kaggle submission","#EEF2F7")
box(59,0.5,39,7,"Explanations: SHAP (global beeswarm + local waterfall) on LightGBM;\npruned 6-leaf tree and EBM shapes as intrinsic cross-check","#F3E6F5",7)
arr(11,15,15,24); arr(11,15,15,6); arr(34,24,39,16); arr(34,6,39,14); arr(54,15,59,15); arr(76,15,81,15); arr(67.5,11,67.5,7.6)
plt.tight_layout(); import os; os.makedirs("report_figs",exist_ok=True); plt.savefig("report_figs/fig2a_framework.png",dpi=220)
