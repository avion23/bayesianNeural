import json, csv, gc
import numpy as np, pandas as pd, torch, cma
from datetime import datetime
from pathlib import Path
from src import BNN, SinglePassDataset, set_seed
from src.trainer import batch_train_step
from src.multitask_loss import MultiTaskLossWrapper
from src.utils import smooth_kl_annealing
OUTPUT_DIR = Path("results/evaluations/cma_multi_asset_results")
ASSETS = {'btc':"btc_training_fixed.csv",'eth':"ethusdt_training_data_full.csv"}
BOUNDS = {"gamma":(0.995,0.999),"horizon":(1000,2000),"learning_rate":(0.0005,0.002),
          "hidden_size":(200,400),"batch_size":(64,256),"vol_weight":(0.1,0.5)}
def sigmoid(x): return 1/(1+np.exp(-np.clip(x,-500,500)))
def corr(p,t): return 0.0 if len(p)<10 or np.isnan(c:=np.corrcoef(p,t)[0,1]) else c
def denormalize(x):
    p = sigmoid(x)
    r = {}
    for i,k in enumerate(BOUNDS): 
        lo,hi = BOUNDS[k]
        v = lo + p[i] * (hi - lo)
        if k in ("horizon","hidden_size","batch_size"):
            v = int(round(v))
            v = max(lo, min(hi, (v//8*8) if k!="horizon" else v))
        r[k] = v
    return r
def train_eval(hp, train, val, device, epochs=10, window=256):
    try:
        set_seed(42)
        tr = SinglePassDataset(train, window, stride=5, gamma=hp['gamma'], horizon=hp['horizon'])
        va = SinglePassDataset(val, window, stride=20, gamma=hp['gamma'], horizon=hp['horizon'],
                             input_stats=tr.input_stats, target_stats=(tr.target_mean,tr.target_std),
                             preprocessor=tr.preprocessor)
        tl = torch.utils.data.DataLoader(tr, batch_size=hp['batch_size'], shuffle=True, num_workers=0)
        vl = torch.utils.data.DataLoader(va, batch_size=hp['batch_size'], shuffle=False, num_workers=0)
        m = BNN(window, [hp['hidden_size']*2, hp['hidden_size']], [hp['hidden_size'], 3],
               use_student_t=True, predict_volatility=True).to(device)
        w = MultiTaskLossWrapper().to(device)
        opt = torch.optim.Adam(list(m.parameters()) + list(w.parameters()), lr=hp['learning_rate'])
        
        for e in range(epochs):
            m.train(); w.train()
            beta = smooth_kl_annealing(e, epochs, 0.1)
            for xp,xv,t,v in tl:
                batch_train_step(m, opt, xp, xv, t, v, len(tr), beta, use_student_t=True, multitask_wrapper=w)
        
        m.eval(); w.eval()
        P,T,Vp,Vt = [],[],[],[]
        with torch.no_grad():
            for xp,xv,t,v in vl:
                o = m(xp.to(device), xv.to(device))
                P.extend(o[0].cpu()); T.extend(t)
                Vp.extend(o[3].cpu()); Vt.extend(v)
        
        return corr(P,T), corr(Vp,Vt)
    except Exception:
        return 0.0, 0.0
    finally:
        del tr,va,tl,vl,m,w,opt
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
def evaluate(norm, asset_data, fitness_mode, device):
    hp = denormalize(norm)
    res = {}
    f = 0
    for a,(tr,val) in asset_data.items():
        mc,vc = train_eval(hp, tr, val, device)
        fit = mc + 0.3*vc if fitness_mode=='combined' else (mc if fitness_mode=='main_only' else vc)
        res[a] = (mc,vc,fit)
        f += fit
    return -f/len(asset_data), res, hp
def main(mode='combined', maxevals=200, assets=['btc','eth']):
    OUTPUT_DIR.mkdir(exist_ok=True)
    dev = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    ad = {}
    for a in assets:
        d = pd.read_csv(ASSETS[a])
        d = d.iloc[-150000:].reset_index(drop=True) if a=='btc' else d.iloc[-200000:].reset_index(drop=True)
        sp = int(len(d)*0.8)
        g = 2500 + 512
        ad[a] = (d.iloc[:sp-g], d.iloc[sp:])
    
    es = cma.CMAEvolutionStrategy([0]*6, 0.5, {'popsize':12, 'maxfevals':maxevals, 'bounds':[6*[-3],6*[3]], 'timeout':10800})
    log = open(OUTPUT_DIR/"cma_multi_asset_log.csv", "a", newline="")
    writer = None
    it = 0
    
    while not es.stop():
        sols = es.ask()
        vals = []
        for s in sols:
            loss,res,hp = evaluate(s, ad, mode, dev)
            vals.append(loss)
            row = {"ts":datetime.utcnow().isoformat(), **hp,
                   **{f"{a}_mc":mc for a,(mc,vc,f) in res.items()},
                   **{f"{a}_vc":vc for a,(mc,vc,f) in res.items()},
                   "avg_fit":-loss}
            if writer is None:
                writer = csv.DictWriter(log, row.keys())
                writer.writeheader()
            writer.writerow(row)
            log.flush()
        es.tell(sols, vals)
        if it%5==0:
            print(f"Iter {it}: best avg={-es.result.fbest:.4f}")
        it += 1
    
    log.close()
    best = denormalize(es.result.xbest)
    with open(OUTPUT_DIR/"best_multi_asset_params.json", "w") as f:
        json.dump({"assets":assets, "hp":best, "best":-es.result.fbest}, f, indent=2)
if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv)>1 else 'combined'
    evals = int(sys.argv[2]) if len(sys.argv)>2 else 200
    assets = sys.argv[3].split(',') if len(sys.argv)>3 else ['btc','eth']
    main(mode, evals, assets)