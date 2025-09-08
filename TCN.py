# -*- coding: utf-8 -*-
"""
Temporal Convolutional Network + Channel Attention for HNB-EEG regression
"""

import os, sys, math, json, random
from pathlib import Path
from typing import Optional, List, Dict
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# ---------- common utils ----------
def resolve_eeg_dataset_class():
    if "EEGChallengeDataset" in globals() and callable(globals()["EEGChallengeDataset"]):
        return globals()["EEGChallengeDataset"]
    import importlib, importlib.util, inspect
    tried=[]; spec=os.environ.get("EEG_DATASET_CLASS","").strip()
    if spec:
        try:
            m,c=spec.split(":"); mod=importlib.import_module(m); return getattr(mod,c)
        except Exception as e: tried.append(f"ENV:{spec}->{e}")
    modules=["hnb_eeg","eeg_challenge","eegchallenge","eeg_hnb","eeg_dataset","dataset","data","eeg"]
    classes=["EEGChallengeDataset","HNBEEGDataset","HNB_EEG_Dataset"]
    for m in modules:
        try:
            mod=importlib.import_module(m)
            for c in classes:
                if hasattr(mod,c):
                    cls=getattr(mod,c)
                    if inspect.isclass(cls): return cls
        except Exception as e: tried.append(f"import {m}->{e}")
    root=Path.cwd()
    for f in list(root.glob("*.py"))+list(root.glob("*/*.py")):
        try:
            name=f"_auto_{abs(hash(f.as_posix()))}"
            spec=importlib.util.spec_from_file_location(name,f.as_posix())
            if spec and spec.loader:
                mod=importlib.util.module_from_spec(spec); sys.modules[name]=mod
                spec.loader.exec_module(mod)
                for c in classes:
                    if hasattr(mod,c): return getattr(mod,c)
        except Exception as e: tried.append(f"load {f}->{e}")
    raise ImportError("EEGChallengeDataset not found")
try:
    import mne
except Exception:
    mne=None

def set_seed(s=42):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
def _to_scalar(v):
    if hasattr(v,"item") and not isinstance(v,(str,bytes)):
        try: return v.item()
        except Exception: pass
    return v
def _to_dict(v):
    if v is None: return {}
    if isinstance(v,dict): return v
    try: return dict(v)
    except Exception:
        try: return v.to_dict()
        except Exception: return {}
def build_meta(ds)->pd.DataFrame:
    rows=[]
    for i,item in enumerate(ds.datasets):
        desc=_to_dict(getattr(item,"description",None))
        rec=_to_dict(getattr(item,"record",None))
        subj=_to_scalar(desc.get("subject")) or _to_scalar(desc.get("participant_id"))
        task=_to_scalar(desc.get("task"))
        labels={}
        for k in ["p_factor","internalizing","externalizing","attention","age","sex","gender"]:
            labels[k]=_to_scalar(desc.get(k))
        part=_to_dict(rec.get("participant_tsv"))
        for k in ["p_factor","internalizing","externalizing","attention","age","sex","gender"]:
            if labels.get(k) is None: labels[k]=_to_scalar(part.get(k))
        rows.append({"idx":i,"subject":subj,"task":task,**labels})
    meta=pd.DataFrame(rows)
    return meta.rename(columns={c:c.lower() for c in meta.columns})
def fetch_eeg_item(item, target_sr=128, max_len_s=4.0):
    try:
        raw=getattr(item,"raw",None)
        if raw is not None:
            if mne is not None and isinstance(raw,mne.io.BaseRaw):
                raw=raw.copy().load_data()
                sf=float(raw.info.get("sfreq",target_sr))
                if abs(sf-target_sr)>1e-6: raw.resample(target_sr); sf=target_sr
                T=int(max_len_s*sf); X=raw.get_data(); C,Ttot=X.shape
                if Ttot>=T: return X[:,:T]
                pad=np.zeros((C,T-Ttot),X.dtype); return np.concatenate([X,pad],1)
            elif isinstance(raw,np.ndarray) and raw.ndim==2:
                C,Ttot=raw.shape; T=int(max_len_s*target_sr)
                if Ttot>=T: return raw[:,:T]
                pad=np.zeros((C,T-Ttot),raw.dtype); return np.concatenate([raw,pad],1)
    except Exception: pass
    rec=_to_dict(getattr(item,"record",None))
    for k in ["eeg","eeg_numpy","eeg_npy","signal","data"]:
        if k in rec:
            arr=rec[k]
            try:
                if isinstance(arr,str) and Path(arr).exists():
                    X=np.load(arr) if arr.endswith(".npy") else None
                elif isinstance(arr,np.ndarray): X=arr
                else: X=None
                if X is not None and X.ndim==2:
                    C,Ttot=X.shape; T=int(max_len_s*target_sr)
                    if Ttot>=T: return X[:,:T]
                    pad=np.zeros((C,T-Ttot),X.dtype); return np.concatenate([X,pad],1)
            except Exception: continue
    return None

class BasicEEGDataset(Dataset):
    def __init__(self, ds, meta, idx_list, tcols=("p_factor","internalizing","attention"),
                 target_sr=128, max_len_s=4.0):
        self.ds=ds; self.meta=meta; self.idx_list=idx_list
        self.tcols=[c.lower() for c in tcols]; self.sr=target_sr; self.maxlen=max_len_s
    def __len__(self): return len(self.idx_list)
    def __getitem__(self,k:int):
        idx=self.idx_list[k]; item=self.ds.datasets[idx]
        X=fetch_eeg_item(item,self.sr,self.maxlen)
        if X is None:
            C,T=1,int(self.sr*self.maxlen); X=np.zeros((C,T),np.float32)
        X=X.astype(np.float32); mu=X.mean(1,keepdims=True); sd=X.std(1,keepdims=True)+1e-6
        X=(X-mu)/sd
        row=self.meta.loc[self.meta["idx"]==idx].iloc[0]
        y=np.array([float(row.get(c,np.nan)) for c in self.tcols],np.float32)
        return {"idx":idx,"signal":torch.tensor(X),"y":torch.tensor(y)}

def metrics_reg(y_true, y_pred):
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    def pr(a,b):
        a=a.ravel(); b=b.ravel()
        if np.std(a)<1e-8 or np.std(b)<1e-8: return 0.0
        return float(np.corrcoef(a,b)[0,1])
    out={}; names=["p_factor","internalizing","attention"]
    maes=[]; rmses=[]; r2s=[]; prs=[]
    for j,n in enumerate(names):
        yt=y_true[:,j]; yp=y_pred[:,j]
        m=np.isfinite(yt)&np.isfinite(yp)
        if m.sum()==0: mae=rmse=r2=p=np.nan
        else:
            mae=mean_absolute_error(yt[m],yp[m])
            rmse=math.sqrt(mean_squared_error(yt[m],yp[m]))
            r2=r2_score(yt[m],yp[m]); p=pr(yt[m],yp[m])
        out[f"{n}_MAE"]=mae; out[f"{n}_RMSE"]=rmse; out[f"{n}_R2"]=r2; out[f"{n}_Pearson"]=p
        maes.append(mae); rmses.append(rmse); r2s.append(r2); prs.append(p)
    out["MAE_macro"]=float(np.nanmean(maes)); out["RMSE_macro"]=float(np.nanmean(rmses))
    out["R2_macro"]=float(np.nanmean(r2s)); out["Pearson_macro"]=float(np.nanmean(prs))
    return out

# ---------- TCN blocks ----------
class Chomp1d(nn.Module):
    def __init__(self, chomp):
        super().__init__(); self.chomp=chomp
    def forward(self, x): return x[..., :-self.chomp] if self.chomp>0 else x

class TCNBlock(nn.Module):
    def __init__(self, in_ch, out_ch, k=5, d=1, p=0.1):
        super().__init__()
        pad=(k-1)*d
        self.net=nn.Sequential(
            nn.Conv1d(in_ch,out_ch,k, padding=pad, dilation=d),
            Chomp1d(pad), nn.ReLU(True),
            nn.Conv1d(out_ch,out_ch,k, padding=pad, dilation=d),
            Chomp1d(pad), nn.ReLU(True),
            nn.Dropout(p)
        )
        self.down=nn.Conv1d(in_ch,out_ch,1) if in_ch!=out_ch else nn.Identity()
    def forward(self,x):
        return self.net(x)+self.down(x)

class TCNEncoder(nn.Module):
    def __init__(self, in_ch=1, hid=32, layers=4):
        super().__init__()
        blocks=[]
        ch=in_ch
        for i in range(layers):
            blocks.append(TCNBlock(ch, hid, k=7, d=2**i, p=0.1))
            ch=hid
        self.net=nn.Sequential(*blocks)
    def forward(self,x):  # x:(B,1,T)
        z=self.net(x)      # (B,hid,T)
        z=F.adaptive_avg_pool1d(z,1).squeeze(-1)  # (B,hid)
        return z

class TCNAttentionReg(nn.Module):
    def __init__(self, chans, samples, hid=32, out_dim=3):
        super().__init__()
        # 为每个通道共享 TCN
        self.enc = TCNEncoder(in_ch=1, hid=hid, layers=4)
        self.query = nn.Parameter(torch.randn(1,hid))
        self.head = nn.Sequential(nn.Linear(hid,128), nn.ReLU(True), nn.Dropout(0.2),
                                  nn.Linear(128,out_dim))
    def forward(self, x):  # x:(C,T)
        if x.dim()==2: x=x.unsqueeze(0)
        B,C,T=x.shape
        x=x.view(B*C,1,T)
        z=self.enc(x)          # (B*C,hid)
        z=z.view(B,C,-1)       # (B,C,hid)
        # 简单通道注意力（query 与通道特征点积）
        q=self.query           # (1,hid)
        att=torch.softmax((z*q).sum(-1), dim=1).unsqueeze(-1)  # (B,C,1)
        g=(z*att).sum(1)       # (B,hid)
        return self.head(g)

# ---------- train/eval ----------
def train_one_epoch(model, loader, optim, device):
    model.train(); tot=0; n=0
    for b in loader:
        sig=b["signal"].to(device); y=b["y"].to(device)
        pred=model(sig); loss=F.mse_loss(pred,y)
        optim.zero_grad(); loss.backward(); optim.step()
        tot+=float(loss.item()); n+=1
    return tot/max(1,n)

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval(); ys=[]; ps=[]
    for b in loader:
        sig=b["signal"].to(device)
        y=b["y"].cpu().numpy()
        pred=model(sig).detach().cpu().numpy()
        ys.append(y); ps.append(pred)
    if not ys: return {}
    y_true=np.vstack(ys); y_pred=np.vstack(ps)
    return metrics_reg(y_true, y_pred)

def main():
    set_seed(42)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    EEGChallengeDataset=resolve_eeg_dataset_class(); ds=EEGChallengeDataset(release="R5", cache_dir="./cache")
    meta=build_meta(ds); tcols=["p_factor","internalizing","attention"]
    keep=np.any(meta[tcols].notna().values, axis=1); meta=meta.loc[keep].reset_index(drop=True)
    if "subject" not in meta.columns: meta["subject"]=meta["idx"]
    meta["subject"]=meta["subject"].fillna(meta["idx"]).astype(str)

    from sklearn.model_selection import GroupKFold
    gkf=GroupKFold(n_splits=5); idx_all=meta["idx"].tolist(); groups=meta["subject"].tolist()
    results=[]; fold=0
    for tr,te in gkf.split(idx_all, groups=groups):
        fold+=1
        tr_ids=[idx_all[i] for i in tr]; te_ids=[idx_all[i] for i in te]
        tl=DataLoader(BasicEEGDataset(ds,meta,tr_ids,tcols,128,4.0), batch_size=1, shuffle=True)
        vl=DataLoader(BasicEEGDataset(ds,meta,te_ids,tcols,128,4.0), batch_size=1, shuffle=False)
        s=next(iter(tl))["signal"]; C,T=s.shape[-2],s.shape[-1]
        model=TCNAttentionReg(chans=C, samples=T, hid=32, out_dim=3).to(device)
        opt=torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        sch=torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3)
        best=float("inf"); bestm=None; patience=8; bad=0; max_epochs=30
        for ep in range(1, max_epochs+1):
            tloss=train_one_epoch(model, tl, opt, device)
            vm=evaluate(model, vl, device); score=vm.get("MAE_macro", np.inf); sch.step(score)
            if score<best: best=score; bestm=vm; bad=0
            else:
                bad+=1
                if bad>=patience: break
            print(f"[TCN][Fold {fold}][Epoch {ep}] train={tloss:.4f} val_MAE={vm.get('MAE_macro',np.nan):.4f}")
        print(f"[TCN][Fold {fold}] best:", json.dumps(bestm,indent=2,ensure_ascii=False)); results.append(bestm)
    keys=list(results[0].keys()); mean={k: float(np.nanmean([r[k] for r in results])) for k in keys}
    print("\n==== 5-Fold Macro Averages (TCN+Attention) ====")
    for k,v in mean.items(): print(f"{k}: {v:.4f}")

if __name__=="__main__":
    main()
