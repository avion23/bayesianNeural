import json, csv, gc
import numpy as np, pandas as pd, torch, cma
from datetime import datetime
from pathlib import Path
from src import BNN, SinglePassDataset, set_seed
from src.trainer import batch_train_step
from src.multitask_loss import MultiTaskLossWrapper
from src.utils import smooth_kl_annealing

# Force float32 globally for MPS performance
torch.set_default_dtype(torch.float32)
OUTPUT_DIR = Path("results/evaluations/cma_multi_asset_results")
ASSETS = {'btc':"btc_training_fixed.csv",'eth':"ethusdt_training_data_full.csv"}
BOUNDS = {"gamma":(0.994,0.999),"horizon":(800,2500),"learning_rate":(0.0003,0.005),
          "hidden_size":(128,512),"batch_size":(32,512),"vol_weight":(0.05,0.8),
          "prior_std":(0.1,2.0),"beta_schedule":(0,2)}
def sigmoid(x): return 1/(1+np.exp(-np.clip(x,-500,500)))
def corr(p,t): 
    if len(p) < 10: return 0.0
    # Fast correlation for MPS - avoid torch.corrcoef
    try:
        c = np.corrcoef(p, t)[0,1]
        return 0.0 if np.isnan(c) else c
    except:
        return 0.0
SCHEDULES = ['linear', 'cosine', 'exponential']
def denormalize(x):
    p = sigmoid(x)
    r = {}
    for i,k in enumerate(BOUNDS): 
        lo,hi = BOUNDS[k]
        v = lo + p[i] * (hi - lo)
        if k in ("horizon","hidden_size","batch_size"):
            v = int(round(v))
            if k == "batch_size":
                # M1 Max neural engine optimization: multiples of 4
                v = max(lo, min(hi, int(round(v/4.0))*4))
            elif k != "horizon":
                v = max(lo, min(hi, (v//8*8)))
            else:
                v = max(lo, min(hi, v))
        elif k == "beta_schedule":
            v = SCHEDULES[int(v) % len(SCHEDULES)]
        r[k] = v
    return r
def train_eval(hp, train, val, device, epochs=5, window=256):
    try:
        set_seed(42)
        tr = SinglePassDataset(train, window, stride=5, gamma=hp['gamma'], horizon=hp['horizon'])
        va = SinglePassDataset(val, window, stride=20, gamma=hp['gamma'], horizon=hp['horizon'],
                             input_stats=tr.input_stats, target_stats=(tr.target_mean,tr.target_std),
                             preprocessor=tr.preprocessor)
        tl = torch.utils.data.DataLoader(tr, batch_size=hp['batch_size'], shuffle=True, num_workers=0)
        vl = torch.utils.data.DataLoader(va, batch_size=hp['batch_size'], shuffle=False, num_workers=0)
        m = BNN(window, [hp['hidden_size']*2, hp['hidden_size']], [hp['hidden_size'], 3],
               prior_std=hp['prior_std'], use_student_t=True, predict_volatility=True).to(device)
        w = MultiTaskLossWrapper().to(device)
        opt = torch.optim.Adam(list(m.parameters()) + list(w.parameters()), lr=hp['learning_rate'])
        
        for e in range(epochs):
            m.train(); w.train()
            beta = smooth_kl_annealing(e, epochs, 0.1, schedule_type=hp['beta_schedule'])
            for xp,xv,t,v in tl:
                # Transfer to device (pin_memory doesn't auto-transfer to MPS)
                xp, xv, t, v = xp.to(device), xv.to(device), t.to(device), v.to(device)
                batch_train_step(m, opt, xp, xv, t, v, len(tr), beta, use_student_t=True, multitask_wrapper=w)
        
        m.eval(); w.eval()
        P,T,Vp,Vt = [],[],[],[]
        with torch.no_grad():
            for xp,xv,t,v in vl:
                # Transfer to device (pin_memory doesn't auto-transfer to MPS)
                xp, xv, t, v = xp.to(device), xv.to(device), t.to(device), v.to(device)
                o = m(xp, xv)
                P.extend(o[0].cpu().numpy()); T.extend(t.cpu().numpy())
                Vp.extend(o[3].cpu().numpy()); Vt.extend(v.cpu().numpy())
        
        # Direct NumPy arrays - avoid tensor conversion overhead
        pred_tensor = np.array(P)
        tgt_tensor = np.array(T)
        vpred_tensor = np.array(Vp)  
        vtgt_tensor = np.array(Vt)
        
        return corr(pred_tensor,tgt_tensor), corr(vpred_tensor,vtgt_tensor)
    except Exception as e:
        print(f"Training failed: {e}")
        import traceback
        traceback.print_exc()
        return 0.0, 0.0
    finally:
        if 'tr' in locals(): del tr
        if 'va' in locals(): del va  
        if 'tl' in locals(): del tl
        if 'vl' in locals(): del vl
        if 'm' in locals(): del m
        if 'w' in locals(): del w
        if 'opt' in locals(): del opt
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
def evaluate(norm, asset_data, fitness_mode, device):
    hp = denormalize(norm)
    # Convert hyperparameters to appropriate types for MPS compatibility
    int_params = {'horizon', 'hidden_size', 'batch_size'}
    hp = {k: int(v) if k in int_params else (float(np.float32(v)) if isinstance(v, (int, float)) else v) 
          for k, v in hp.items()}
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
    
    es = cma.CMAEvolutionStrategy([0]*8, 0.5, {'popsize':10, 'maxfevals':maxevals, 'bounds':[8*[-3],8*[3]], 'verbose':-1})
    log = open(OUTPUT_DIR/"cma_multi_asset_log.csv", "a", newline="")
    writer = None
    it = 0
    
    while not es.stop():
        sols = es.ask()
        vals = []
        eval_failures = 0
        for i,s in enumerate(sols):
            try:
                loss,res,hp = evaluate(s, ad, mode, dev)
                vals.append(loss)
                print(f"  Sol {i+1}/{len(sols)}: fit={-loss:.4f}")
                row = {"ts":datetime.utcnow().isoformat(), "iter":it, "sol":i, **hp,
                       **{f"{a}_mc":mc for a,(mc,vc,f) in res.items()},
                       **{f"{a}_vc":vc for a,(mc,vc,f) in res.items()},
                       "avg_fit":-loss, "eval_status":"success"}
            except Exception as e:
                print(f"  Sol {i+1}/{len(sols)}: FAILED - {e}")
                vals.append(1.0)
                eval_failures += 1
                row = {"ts":datetime.utcnow().isoformat(), "iter":it, "sol":i, 
                       "avg_fit":0.0, "eval_status":f"failed: {e}"}
            
            if writer is None:
                writer = csv.DictWriter(log, fieldnames=[*row.keys()])
                writer.writeheader()
            writer.writerow(row)
            log.flush()
        es.tell(sols, vals)
        print(f"Iter {it}: best={-es.result.fbest:.4f}, current_best={-min(vals):.4f}, failures={eval_failures}/{len(sols)}")
        
        if es.stop():
            stop_dict = es.stop()
            print(f"\nCMA-ES STOPPING: {stop_dict}")
            print(f"Evals used: {es.result.evaluations}/{maxevals}")
            break
        it += 1
    
    log.close()
    best = denormalize(es.result.xbest)
    print(f"\nBest hyperparameters (fitness={-es.result.fbest:.4f}):")
    for k,v in best.items():
        print(f"  {k}: {v}")
    with open(OUTPUT_DIR/"best_multi_asset_params.json", "w") as f:
        json.dump({"assets":assets, "hp":best, "best":-es.result.fbest}, f, indent=2)
    print(f"\nResults saved to {OUTPUT_DIR}/best_multi_asset_params.json")
if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv)>1 else 'combined'
    evals = int(sys.argv[2]) if len(sys.argv)>2 else 200
    assets = sys.argv[3].split(',') if len(sys.argv)>3 else ['btc','eth']
    main(mode, evals, assets)