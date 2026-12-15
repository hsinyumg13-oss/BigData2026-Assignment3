import numpy as np, pandas as pd, sys, time, json, os
sys.path.insert(0, '.')
from sklearn.model_selection import StratifiedKFold, GridSearchCV, KFold
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (AdaBoostRegressor, GradientBoostingRegressor, BaggingRegressor,
                              RandomForestRegressor, ExtraTreesRegressor)
from asg3_ensemble import qwk, apply_cuts, fit_cuts
os.makedirs('zoo',exist_ok=True); tr=pd.read_csv('data/train.csv'); te=pd.read_csv('data/test.csv')
y=tr.quality.astype(int).values; X=tr.drop(columns=['id','quality']); T=te[X.columns]
folds=list(StratifiedKFold(5,shuffle=True,random_state=42).split(X,y))
def run(name, make):
    t=time.time(); oof=np.zeros(len(y)); tp=np.zeros(len(T))
    for a,b in folds:
        m=make(); m.fit(X.iloc[a],y[a]); oof[b]=m.predict(X.iloc[b]); tp+=m.predict(T)/5
    np.save(f'zoo/s_{name}.npy',{'oof':oof,'test':tp},allow_pickle=True)
    print(f'{name:28s} CV QWK {qwk(y,apply_cuts(oof,fit_cuts(oof,y))):.4f}  ({time.time()-t:.0f}s)',flush=True)
w=sys.argv[1]
if w=='tree':
    # cost-complexity pruning: pick ccp_alpha by inner CV on MSE
    path=DecisionTreeRegressor(min_samples_leaf=20,random_state=0).cost_complexity_pruning_path(X,y)
    alphas=np.unique(np.quantile(path.ccp_alphas,np.linspace(0.5,0.999,40)))
    gs=GridSearchCV(DecisionTreeRegressor(min_samples_leaf=20,random_state=0),{'ccp_alpha':alphas},cv=KFold(5,shuffle=True,random_state=1),scoring='neg_mean_squared_error',n_jobs=2).fit(X,y)
    a=gs.best_params_['ccp_alpha']; t=gs.best_estimator_
    print('best ccp_alpha %.6f  leaves %d  depth %d'%(a,t.get_n_leaves(),t.get_depth())); json.dump({'ccp_alpha':a},open('tree_ccp.json','w'))
    run('tree_ccp', lambda: DecisionTreeRegressor(min_samples_leaf=20,ccp_alpha=a,random_state=0))
    for d in (3,4,5,6): run(f'tree_depth{d}', lambda d=d: DecisionTreeRegressor(max_depth=d,min_samples_leaf=50,random_state=0))
    run('bagging_tree', lambda: BaggingRegressor(DecisionTreeRegressor(min_samples_leaf=20),n_estimators=300,max_samples=0.8,n_jobs=2,random_state=42))
if w=='boost':
    run('adaboost_d3', lambda: AdaBoostRegressor(DecisionTreeRegressor(max_depth=3),n_estimators=300,learning_rate=0.05,loss='square',random_state=42))
    run('adaboost_d5', lambda: AdaBoostRegressor(DecisionTreeRegressor(max_depth=5,min_samples_leaf=50),n_estimators=300,learning_rate=0.05,loss='linear',random_state=42))
    run('sk_gbr', lambda: GradientBoostingRegressor(n_estimators=2000,learning_rate=0.02,max_depth=3,min_samples_leaf=100,subsample=0.8,n_iter_no_change=100,validation_fraction=0.15,random_state=42))
if w=='rf':
    for leaf in (5,10,20,40,80):
        for mf in (0.33,0.6):
            run(f'rf_leaf{leaf}_mf{mf}', lambda leaf=leaf,mf=mf: RandomForestRegressor(500,min_samples_leaf=leaf,max_features=mf,n_jobs=2,random_state=42))
    run('et_leaf10', lambda: ExtraTreesRegressor(500,min_samples_leaf=10,max_features=0.7,n_jobs=2,random_state=42))
