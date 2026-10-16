#!/usr/bin/env python3.12
"""Deterministic causal signed-feature diagnostics for a forward-return target."""
import argparse
import polars as pl,numpy as np,json
from scipy.optimize import minimize
from scipy.special import expit,ndtr
from scipy.stats import rankdata
def log_loss(y,p): p=np.clip(p,1e-12,1-1e-12); return float(np.mean(-y*np.log(p)-(1-y)*np.log(1-p)))
def brier_score_loss(y,p): return float(np.mean((y-p)**2))
def accuracy_score(y,z): return float(np.mean(y==z))
def roc_auc_score(y,p): r=rankdata(p); n1=y.sum(); n0=len(y)-n1; return float((r[y==1].sum()-n1*(n1+1)/2)/(n1*n0))
parser=argparse.ArgumentParser()
parser.add_argument('parquet')
parser.add_argument('--exchange',default='binance')
parser.add_argument('--symbol',default='BTC_USDT')
parser.add_argument('--rows',type=int,default=200000)
parser.add_argument('--output',default='docs/audits/forward_signal_diagnostic.json')
args=parser.parse_args()
d=pl.read_parquet(args.parquet).filter((pl.col('exchange')==args.exchange)&(pl.col('symbol')==args.symbol)).tail(args.rows).sort('timestamp')
o,h,l,c,v=[d[x].to_numpy().astype(float) for x in ['open','high','low','close','volume']]
r=np.r_[np.nan,np.diff(np.log(c))]; lv=np.log1p(v)
def lag_sum(k): return np.convolve(np.nan_to_num(r),np.ones(k),'full')[:len(r)]
ma20=np.convolve(c,np.ones(20)/20,'full')[:len(c)]; ma60=np.convolve(c,np.ones(60)/60,'full')[:len(c)]
X=np.c_[r,lag_sum(5),lag_sum(15),lag_sum(60),(c-o)/o,(h-np.maximum(o,c))/o,(np.minimum(o,c)-l)/o,c/ma20-1,c/ma60-1,np.r_[np.nan,np.diff(lv)]*r]
H=10; yret=np.r_[np.log(c[H:]/c[:-H]),np.full(H,np.nan)]; y=(yret>0).astype(int)
valid=np.arange(60,len(c)-H); X=X[valid]; y=y[valid]; yr=yret[valid]; ts=d['timestamp'].to_list(); ts=[str(ts[i]) for i in valid]
n=len(y); train_end=int(.7*n); b=int(.85*n); purge=70
tr=np.arange(0,train_end-purge); va=np.arange(train_end,b-purge); te=np.arange(b,n)
mu=X[tr].mean(0); sd=X[tr].std(0)+1e-12; Z=(X-mu)/sd
names=['r1','r5','r15','r60','body','upper_wick','lower_wick','ma20','ma60','volume_price']

def discrete_mi(x,y,bins=20):
 q=np.unique(np.quantile(x,np.linspace(0,1,bins+1))); xb=np.digitize(x,q[1:-1]); joint=np.zeros((len(q)-1,2));
 for i,j in zip(xb,y): joint[i,j]+=1
 joint/=joint.sum(); px=joint.sum(1,keepdims=True); py=joint.sum(0,keepdims=True); mask=joint>0; return float(np.sum(joint[mask]*np.log(joint[mask]/(px@py)[mask])))
mi=np.array([discrete_mi(Z[tr,i],y[tr]) for i in range(Z.shape[1])])
def metrics(p,idx):
 return {'n':len(idx),'balance':float(y[idx].mean()),'accuracy':accuracy_score(y[idx],p>=.5),'log_loss':log_loss(y[idx],p),'brier':brier_score_loss(y[idx],p),'auc':roc_auc_score(y[idx],p)}
prior=np.full(len(te),y[tr].mean())
Xt=np.c_[np.ones(len(tr)),Z[tr]]; Xe=np.c_[np.ones(len(te)),Z[te]]
def obj(w):
 z=Xt@w; return np.mean(np.logaddexp(0,z)-y[tr]*z)+.05*np.sum(w[1:]**2)
w=minimize(obj,np.zeros(Xt.shape[1]),method='L-BFGS-B').x; plr=expit(Xe@w)
alpha=10.; A=Xt.T@Xt+alpha*np.diag([0]+[1]*(Xt.shape[1]-1)); wr=np.linalg.solve(A,Xt.T@yr[tr]); pr=Xe@wr; scale=np.std(yr[tr]-Xt@wr); prp=ndtr(pr/scale)
rng=np.random.default_rng(2304); dif=[]; block=240; starts=np.arange(0,len(te)-block+1,block)
for _ in range(1000):
 ix=np.concatenate([te[s:s+block] for s in rng.choice(starts,len(starts),replace=True)])
 dif.append(log_loss(y[ix],plr[ix-te[0]])-log_loss(y[ix],prior[ix-te[0]]))
out={'selection':{'rows':len(d),'start':str(d['timestamp'][0]),'end':str(d['timestamp'][-1]),'horizon':H,'lookback':60,'purge':purge,'train':[ts[tr[0]],ts[tr[-1]]],'validation':[ts[va[0]],ts[va[-1]]],'test':[ts[te[0]],ts[te[-1]]]},'class_balance':{'train':float(y[tr].mean()),'validation':float(y[va].mean()),'test':float(y[te].mean())},'feature_point_biserial':dict(zip(names,[float(np.corrcoef(Z[tr,i],y[tr])[0,1]) for i in range(len(names))])),'mutual_information':dict(zip(names,map(float,mi))),'constant':metrics(prior,te),'logistic':metrics(plr,te),'ridge_gaussian_direction':metrics(prp,te),'logloss_logistic_minus_constant_block_ci':{'mean':float(np.mean(dif)),'ci95':list(map(float,np.quantile(dif,[.025,.975]))),'block_minutes':block,'reps':1000}}
json.dump(out,open(args.output,'w'),indent=2); print(json.dumps(out,indent=2))
