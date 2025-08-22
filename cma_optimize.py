import json, csv, gc
import numpy as np, pandas as pd, torch, cma
from datetime import datetime
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from src import BNN, SinglePassDataset, set_seed
from src.trainer import batch_train_step
from src.multitask_loss import MultiTaskLossWrapper
from src.utils import beta_schedule

torch.set_default_dtype(torch.float32)
OUTPUT_DIR = Path("results/evaluations/cma_multi_asset_results")
ASSETS = {'btc':"btc_training_fixed.csv",'eth':"ethusdt_training_data_full.csv",'doge':"doge_training_data.csv",'bnb':"bnb_training_data.csv"}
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

def normalize(hp):
    x = []
    for k in BOUNDS:
        lo,hi = BOUNDS[k]
        if k == "beta_schedule":
            v = SCHEDULES.index(hp[k]) + 0.5
        else:
            v = hp[k]
        norm_v = (v - lo) / (hi - lo)
        norm_v = max(0.001, min(0.999, norm_v))
        logit_v = np.log(norm_v / (1 - norm_v))
        logit_v = max(-2.9, min(2.9, logit_v))
        x.append(logit_v)
    return x
def load_multi_asset(assets, window, gamma, horizon):
    result = {}
    for a in assets:
        d = pd.read_csv(ASSETS[a])
        d = d.iloc[-150000:] if a=='btc' else d.iloc[-200000:]
        d = d.reset_index(drop=True)
        sp = int(len(d)*0.8)
        gap = horizon + window + 100
        tr, va = d.iloc[:sp-gap], d.iloc[sp:]
        result[a] = (tr, va)
    return result

class MultiAssetDataset(torch.utils.data.Dataset):
    def __init__(self, asset_data, window, stride, gamma, horizon, is_validation=False):
        self.samples = []
        self.normalizers = {}
        for a,(tr,va) in asset_data.items():
            if len(tr) < window + horizon + 100:
                continue
            tr_ds = SinglePassDataset(tr, window, stride=stride, gamma=gamma, horizon=horizon)
            input_stats = tuple(tr_ds.input_stats)
            target_stats = (tr_ds.target_mean, tr_ds.target_std)
            self.normalizers[a] = (input_stats, target_stats, tr_ds.preprocessor)
            if is_validation and va is not None and len(va) >= window + 50:
                va_ds = SinglePassDataset(va, window, stride=stride, gamma=gamma, horizon=horizon,
                                        input_stats=input_stats, target_stats=target_stats, 
                                        preprocessor=tr_ds.preprocessor)
                for i in range(len(va_ds)):
                    self.samples.append((a, va_ds, i))
            elif not is_validation:
                for i in range(len(tr_ds)):
                    self.samples.append((a, tr_ds, i))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        asset, dataset, i = self.samples[idx]
        return dataset[i]

def train_eval(hp,asset_splits,device,epochs=5,window=256):
    set_seed(42)
    tr_ds = MultiAssetDataset(asset_splits, window, stride=5, gamma=hp['gamma'], horizon=hp['horizon'], is_validation=False)
    va_ds = MultiAssetDataset(asset_splits, window, stride=20, gamma=hp['gamma'], horizon=hp['horizon'], is_validation=True)
    
    tl = torch.utils.data.DataLoader(tr_ds, batch_size=hp['batch_size'], shuffle=True)
    vl = torch.utils.data.DataLoader(va_ds, batch_size=hp['batch_size'], shuffle=False)
    m = BNN(window,[hp['hidden_size']*2,hp['hidden_size']],[hp['hidden_size'],3],
            prior_std=hp['prior_std'],likelihood="student-t",predict_volatility=True).to(device)
    w = MultiTaskLossWrapper().to(device)
    opt = torch.optim.Adam(list(m.parameters())+list(w.parameters()),lr=hp['learning_rate'])
    for e in range(epochs):
        beta = beta_schedule(e,epochs,len(tr_ds),"epoch",hp['beta_schedule'],max_beta=0.1)
        for xp,xv,t,v in tl: batch_train_step(m,opt,xp.to(device),xv.to(device),t.to(device),v.to(device),dataset_size=len(tr_ds),beta=beta,vol_weight=0.2,multitask_wrapper=w)
    P,T,Vp,Vt=[],[],[],[]
    m.eval(); w.eval()
    with torch.no_grad():
        for xp,xv,t,v in vl:
            o = m(xp.to(device),xv.to(device))
            P+=o["mean"].cpu().numpy().tolist();T+=t.cpu().numpy().tolist()
            Vp+=o["volatility"].cpu().numpy().tolist();Vt+=v.cpu().numpy().tolist()
    gc.collect(); return corr(P,T), corr(Vp,Vt)
def evaluate(norm,assets,fitness_mode,device):
    hp=denormalize(norm)
    intp={'horizon','hidden_size','batch_size'}
    hp={k:int(v) if k in intp else (float(np.float32(v)) if isinstance(v,(int,float)) else v) for k,v in hp.items()}
    asset_splits = load_multi_asset(assets, window=256, gamma=hp['gamma'], horizon=hp['horizon'])
    mc,vc = train_eval(hp,asset_splits,device)
    fit = mc+0.3*vc if fitness_mode=="combined" else (mc if fitness_mode=="main_only" else vc)
    return -fit,(mc,vc),hp

def worker(args): 
    s,assets,mode,dev= args
    try: return 1,evaluate(s,assets,mode,dev)
    except Exception as e: return 0,(1.0,(0,0),{})

def main(mode='combined',maxevals=10000,assets=['btc','eth'],workers=8):
    OUTPUT_DIR.mkdir(exist_ok=True)
    dev='cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    try:
        with open(OUTPUT_DIR/"best_multi_asset_params.json") as f:
            best_data = json.load(f)
            start_point = normalize(best_data['hp'])
            print(f"Starting from previous best: {best_data['best']:.4f}")
    except:
        start_point = [-0.51,-1.66,-2.24,-1.1,1.34,-2.35,-0.08,0.0]
        print("Starting from default initialization")
    
    es=cma.CMAEvolutionStrategy(start_point,0.5,{'popsize':10,'maxfevals':maxevals,'bounds':[8*[-3],8*[3]],'verbose':-1})
    
    log=open(OUTPUT_DIR/"cma_multi_asset_log.csv","a",newline=""); writer=None; it=0
    hall_of_fame=[]
    running_best_fitness=-np.inf
    running_best_params=None
    gen_stats=[]
    
    with ProcessPoolExecutor(max_workers=workers) as ex:
        while not es.stop():
            sols=es.ask()
            tasks=[ex.submit(worker,(s,assets,mode,dev)) for s in sols]
            vals,eval_failures,candidates=[],0,[]
            
            for i,fut in enumerate(tasks):
                ok,(loss,(mc,vc),hp)=fut.result()
                if ok: 
                    fitness=-loss
                    row={"ts":datetime.utcnow().isoformat(),"iter":it,"sol":i,**hp,
                         "mc":mc,"vc":vc,"avg_fit":fitness,"eval_status":"success"}
                    candidates.append((fitness,hp,mc,vc))
                    if fitness>running_best_fitness:
                        running_best_fitness=fitness
                        running_best_params=hp.copy()
                        hall_of_fame.append({"iter":it,"fitness":fitness,"params":hp.copy(),"mc":mc,"vc":vc})
                else: 
                    hp_default={k:0.0 if k!="beta_schedule" else "linear" for k in BOUNDS}
                    row={"ts":datetime.utcnow().isoformat(),"iter":it,"sol":i,**hp_default,
                         "mc":0.0,"vc":0.0,"avg_fit":0.0,"eval_status":"failed"}
                    loss=10.0; eval_failures+=1
                vals.append(loss)
                if writer is None: writer=csv.DictWriter(log,fieldnames=row.keys()); writer.writeheader()
                writer.writerow(row); log.flush()
            
            es.tell(sols,vals)
            gen_fits=[f for f,_,_,_ in candidates]
            if gen_fits:
                gen_stats.append({"iter":it,"min_fit":min(gen_fits),"mean_fit":np.mean(gen_fits),"max_fit":max(gen_fits),"std_fit":np.std(gen_fits)})
                current_best_fitness=max(gen_fits)
            else:
                current_best_fitness=0.0
            
            print(f"Iter {it}: running_best={running_best_fitness:.4f}, current_best={current_best_fitness:.4f}, gen_mean={np.mean(gen_fits) if gen_fits else 0:.4f}, failures={eval_failures}/{len(sols)}")
            it+=1
    
    log.close()
    
    with open(OUTPUT_DIR/"best_multi_asset_params.json","w") as f: 
        json.dump({"assets":assets,"hp":running_best_params,"best":running_best_fitness},f,indent=2)
    
    with open(OUTPUT_DIR/"hall_of_fame.json","w") as f:
        json.dump(hall_of_fame[-20:],f,indent=2)
    
    with open(OUTPUT_DIR/"generation_stats.json","w") as f:
        json.dump(gen_stats,f,indent=2)
    
    print(f"\nFinal Results:")
    print(f"Best fitness: {running_best_fitness:.4f}")
    print(f"Best params: {running_best_params}")
    print(f"Hall of fame entries: {len(hall_of_fame)}")
    print(f"Convergence after {it} iterations")
if __name__=="__main__":
    import sys
    mode=sys.argv[1] if len(sys.argv)>1 else 'combined'
    evals=int(sys.argv[2]) if len(sys.argv)>2 else 200
    assets=sys.argv[3].split(',') if len(sys.argv)>3 else ['btc','eth']
    main(mode,evals,assets)