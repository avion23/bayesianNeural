import json, csv, gc
import numpy as np, pandas as pd, torch, cma
from datetime import datetime
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from src import BNN, SinglePassDataset, set_seed
from src.trainer import batch_train_step
from src.multitask_loss import MultiTaskLossWrapper
from src.utils import smooth_kl_annealing

torch.set_default_dtype(torch.float32)
OUTPUT_DIR = Path("results/evaluations/cma_multi_asset_results")
ASSETS = {'btc':"btc_training_fixed.csv",'eth':"ethusdt_training_data_full.csv"}
BOUNDS = {"gamma":(0.994,0.999),"horizon":(800,2500),"learning_rate":(0.0003,0.005),
          "hidden_size":(128,512),"batch_size":(32,512),"vol_weight":(0.05,0.8),
          "prior_std":(0.1,2.0),"beta_schedule":(0,2)}
def sigmoid(x): return 1/(1+np.exp(-np.clip(x,-500,500)))
def corr(p,t): return 0.0 if len(p)<10 else float(np.nan_to_num(np.corrcoef(p,t)[0,1]))
SCHEDULES = ['linear','cosine','exponential']
def denormalize(x):
    p = sigmoid(x)
    r = {}
    for i,k in enumerate(BOUNDS):
        lo,hi = BOUNDS[k]; v = lo + p[i]*(hi-lo)
        if k in ("horizon","hidden_size","batch_size"):
            v = int(round(v))
            v = max(lo,min(hi,(v//(4 if k=="batch_size" else 8))*(4 if k=="batch_size" else 8)))
        elif k=="beta_schedule": v = SCHEDULES[int(v)%len(SCHEDULES)]
        r[k]=v
    return r
def train_eval(hp,train,val,device,epochs=5,window=256):
    set_seed(42)
    tr = SinglePassDataset(train, window, stride=5, gamma=hp['gamma'], horizon=hp['horizon'])
    va = SinglePassDataset(val, window, stride=20, gamma=hp['gamma'], horizon=hp['horizon'],
                           input_stats=tr.input_stats, target_stats=(tr.target_mean,tr.target_std),
                           preprocessor=tr.preprocessor)
    tl = torch.utils.data.DataLoader(tr, batch_size=hp['batch_size'], shuffle=True)
    vl = torch.utils.data.DataLoader(va, batch_size=hp['batch_size'], shuffle=False)
    m = BNN(window,[hp['hidden_size']*2,hp['hidden_size']],[hp['hidden_size'],3],
            prior_std=hp['prior_std'],use_student_t=True,predict_volatility=True).to(device)
    w = MultiTaskLossWrapper().to(device)
    opt = torch.optim.Adam(list(m.parameters())+list(w.parameters()),lr=hp['learning_rate'])
    for e in range(epochs):
        beta = smooth_kl_annealing(e,epochs,0.1,schedule_type=hp['beta_schedule'])
        for xp,xv,t,v in tl: batch_train_step(m,opt,xp.to(device),xv.to(device),t.to(device),v.to(device),len(tr),beta,None,True,True,0.2,w)
    P,T,Vp,Vt=[],[],[],[]
    m.eval(); w.eval()
    with torch.no_grad():
        for xp,xv,t,v in vl:
            o = m(xp.to(device),xv.to(device))
            P+=o[0].cpu().numpy().tolist();T+=t.cpu().numpy().tolist()
            Vp+=o[3].cpu().numpy().tolist();Vt+=v.cpu().numpy().tolist()
    gc.collect(); return corr(P,T), corr(Vp,Vt)
def evaluate(norm,asset_data,fitness_mode,device):
    hp=denormalize(norm)
    intp={'horizon','hidden_size','batch_size'}
    hp={k:int(v) if k in intp else (float(np.float32(v)) if isinstance(v,(int,float)) else v) for k,v in hp.items()}
    res,f={},0
    for a,(tr,val) in asset_data.items():
        mc,vc=train_eval(hp,tr,val,device)
        fit=mc+0.3*vc if fitness_mode=='combined' else (mc if fitness_mode=='main_only' else vc)
        res[a]=(mc,vc,fit); f+=fit
    return -f/len(asset_data),res,hp

def worker(args): 
    s,ad,mode,dev= args
    try: return 1,evaluate(s,ad,mode,dev)
    except Exception as e: return 0,(1.0,{},{})

def main(mode='combined',maxevals=10000,assets=['btc','eth'],workers=8):
    OUTPUT_DIR.mkdir(exist_ok=True)
    dev='cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    ad={}
    for a in assets:
        d=pd.read_csv(ASSETS[a]); d=d.iloc[-150000:].reset_index(drop=True) if a=='btc' else d.iloc[-200000:].reset_index(drop=True)
        sp=int(len(d)*0.8); g=2500+512; ad[a]=(d.iloc[:sp-g],d.iloc[sp:])
    es=cma.CMAEvolutionStrategy([-0.51,-1.66,-2.24,-1.1,1.34,-2.35,-0.08,0.0],0.5,{'popsize':10,'maxfevals':maxevals,'bounds':[8*[-3],8*[3]],'verbose':-1})
    log=open(OUTPUT_DIR/"cma_multi_asset_log.csv","a",newline=""); writer=None; it=0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        while not es.stop():
            sols=es.ask()
            tasks=[ex.submit(worker,(s,ad,mode,dev)) for s in sols]
            vals,eval_failures=[],0
            for i,fut in enumerate(tasks):
                ok,(loss,res,hp)=fut.result()
                if ok: row={"ts":datetime.utcnow().isoformat(),"iter":it,"sol":i,**hp,
                            **{f"{a}_mc":mc for a,(mc,vc,f) in res.items()},
                            **{f"{a}_vc":vc for a,(mc,vc,f) in res.items()},
                            "avg_fit":-loss,"eval_status":"success"}
                else: row={"ts":datetime.utcnow().isoformat(),"iter":it,"sol":i,"avg_fit":0.0,"eval_status":"failed"}; loss=1.0; eval_failures+=1
                vals.append(loss)
                if writer is None: writer=csv.DictWriter(log,fieldnames=row.keys()); writer.writeheader()
                writer.writerow(row); log.flush()
            es.tell(sols,vals)
            print(f"Iter {it}: best={-es.result.fbest:.4f}, current_best={-min(vals):.4f}, failures={eval_failures}/{len(sols)}")
            it+=1
    log.close(); best=denormalize(es.result.xbest)
    with open(OUTPUT_DIR/"best_multi_asset_params.json","w") as f: json.dump({"assets":assets,"hp":best,"best":-es.result.fbest},f,indent=2)
if __name__=="__main__":
    import sys
    mode=sys.argv[1] if len(sys.argv)>1 else 'combined'
    evals=int(sys.argv[2]) if len(sys.argv)>2 else 200
    assets=sys.argv[3].split(',') if len(sys.argv)>3 else ['btc','eth']
    main(mode,evals,assets)