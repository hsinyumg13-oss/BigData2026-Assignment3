import numpy as np, pandas as pd, lightgbm as lgb, networkx as nx, sys, time
sys.path.insert(0, '.')
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.semi_supervised import LabelSpreading
from asg3_ensemble import qwk, apply_cuts, fit_cuts, LGB, CLASSES
tr=pd.read_csv('data/train.csv'); te=pd.read_csv('data/test.csv')
y=tr.quality.astype(int).values; X=tr.drop(columns=['id','quality']); T=te[X.columns]
F=list(X.columns)
# feature space for graph: quantile-normal, alcohol up-weighted (it carries most signal) and plain
A=pd.concat([X,T]); qt=QuantileTransformer(output_distribution='normal',random_state=0).fit(A)
Z_all=qt.transform(A); ntr=len(X)
folds=list(StratifiedKFold(5,shuffle=True,random_state=42).split(X,y))
def score(name,oof): print(f'{name:34s} CV QWK {qwk(y,apply_cuts(oof,fit_cuts(oof,y))):.4f}',flush=True)
def lgb_cv(Xf):
    oof=np.zeros(len(y))
    for a,b in folds:
        m=lgb.LGBMRegressor(**dict(LGB,random_state=42)); m.fit(Xf.iloc[a],y[a],eval_set=[(Xf.iloc[b],y[b])],callbacks=[lgb.early_stopping(200,verbose=False)]); oof[b]=m.predict(Xf.iloc[b])
    return oof
w=sys.argv[1]
if w=='knnfeat':
    Ztr=Z_all[:ntr]
    for K in (25,100,300):
        oof_feat=np.zeros(len(y)); oof=np.zeros(len(y))
        for a,b in folds:
            nn=NearestNeighbors(n_neighbors=K+1).fit(Ztr[a])
            ia=nn.kneighbors(Ztr[a],return_distance=False)[:,1:]   # leave-one-out for train-fold rows
            ib=nn.kneighbors(Ztr[b],n_neighbors=K,return_distance=False)
            fa=y[a][ia].mean(1); fb=y[a][ib].mean(1)
            Xa=X.iloc[a].assign(nbr_mean=fa); Xb=X.iloc[b].assign(nbr_mean=fb)
            m=lgb.LGBMRegressor(**dict(LGB,random_state=42)); m.fit(Xa,y[a],eval_set=[(Xb,y[b])],callbacks=[lgb.early_stopping(200,verbose=False)]); oof[b]=m.predict(Xb); oof_feat[b]=fb
        score(f'kNN label mean only (k={K})',oof_feat); score(f'LGBM + kNN label mean (k={K})',oof)
if w=='community':
    t=time.time(); nn=NearestNeighbors(n_neighbors=16).fit(Z_all); idx=nn.kneighbors(Z_all,return_distance=False)[:,1:]
    G=nx.Graph(); G.add_edges_from((i,j) for i in range(len(Z_all)) for j in idx[i])
    for res in (0.5,1.0,3.0):
        comms=nx.community.louvain_communities(G,resolution=res,seed=0); lab=np.empty(len(Z_all),int)
        for c,nodes in enumerate(comms): lab[list(nodes)]=c
        ctr=lab[:ntr]; oof=np.zeros(len(y)); te_feat=np.zeros(len(y))
        for a,b in folds:  # fold-safe community target mean, smoothed
            g=pd.DataFrame({'c':ctr[a],'y':y[a]}).groupby('c').y.agg(['sum','count']); prior=y[a].mean(); k=20
            enc=lambda cc: ((g['sum'].reindex(cc).fillna(0)+k*prior)/(g['count'].reindex(cc).fillna(0)+k)).values
            # train rows: inner leave-one-out encoding
            s=g['sum'].reindex(ctr[a]).values-y[a]; n=g['count'].reindex(ctr[a]).values-1; fa=(s+k*prior)/(n+k)
            Xa=X.iloc[a].assign(comm_te=fa); Xb=X.iloc[b].assign(comm_te=enc(ctr[b]))
            m=lgb.LGBMRegressor(**dict(LGB,random_state=42)); m.fit(Xa,y[a],eval_set=[(Xb,y[b])],callbacks=[lgb.early_stopping(200,verbose=False)]); oof[b]=m.predict(Xb); te_feat[b]=Xb.comm_te
        print(f'louvain res={res}: {len(comms)} communities ({time.time()-t:.0f}s)')
        score(f'  community target-mean only',te_feat); score(f'  LGBM + community feature',oof)
if w=='spread':
    for K in (30,100):
        oof=np.zeros(len(y))
        for a,b in folds:
            lab=np.full(len(Z_all),-1); lab[a]=y[a]
            ls=LabelSpreading(kernel='knn',n_neighbors=K,alpha=0.5,max_iter=50,n_jobs=2).fit(Z_all,lab)
            oof[b]=ls.label_distributions_[b]@ls.classes_
        score(f'LabelSpreading kNN graph (k={K}) EV',oof)
if w=='stream':
    from river import tree, preprocessing
    oof=np.zeros(len(y))
    for a,b in folds:
        m=preprocessing.StandardScaler()|tree.HoeffdingAdaptiveTreeRegressor(grace_period=200,leaf_prediction='adaptive',seed=42)
        for _ in range(2):
            for i in a: m.learn_one(dict(zip(F,X.values[i])),y[i])
        oof[b]=[m.predict_one(dict(zip(F,X.values[i]))) for i in b]
    score('Hoeffding Adaptive Tree (stream)',oof)
