# -*- coding: utf-8 -*-
"""
Mind2Matter-style: EEG -> (semantic text embedding as intermediate) -> regression
Stage-1: EEG encoder predicts a small set of textual anchors (LLM embedding space)
Stage-2: fuse anchors to predict targets
"""

import os, sys, math, json, random
from pathlib import Path
from typing import Optional, List, Dict
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# ---- Frozen text encoder (same as previous) ----
class FrozenTextEncoder(nn.Module):
    def __init__(self, device):
        super().__init__()
        self.device=device; self.use_hf=False; self.dim=384
        name=os.environ.get("LLM_MODEL_NAME","sentence-transformers/all-MiniLM-L6-v2")
        try:
            from transformers import AutoTokenizer, AutoModel
            self.tk=AutoTokenizer.from_pretrained(name,trust_remote_code=True)
            self.m=AutoModel.from_pretrained(name,trust_remote_code=True).to(device).eval()
            for p in self.m.parameters(): p.requires_grad=False
            out=self.m(**self.tk("hello",return_tensors="pt").to(device)).last_hidden_state
            self.dim=int(out.size(-1)); self.use_hf=True
            print(f"[TextEncoder] HF:{name} dim={self.dim}")
        except Exception as e:
            print(f"[TextEncoder] Fallback BiGRU ({e})")
            self.emb=nn.Embedding(128,self.dim); self.gru=nn.GRU(self.dim,self.dim//2,bidirectional=True,batch_first=True)
            for p in self.parameters(): p.requires_grad=False
            self.to(device)
    @torch.no_grad()
    def encode(self, texts: List[str]):
        if self.use_hf:
            toks=self.tk(texts,return_tensors="pt",padding=True,truncation=True).to(self.m.device)
            hs=self.m(**toks).last_hidden_state
            return [hs[i,:toks["attention_mask"][i].sum()].detach() for i in range(hs.size(0))], hs.mean(1).detach()
        else:
            toks=[]; sents=[]
            for t in texts:
                arr=[ord(c)%128 for c in (t or "")[:256]] or [0]
                x=torch.tensor(arr,device=self.emb.weight.device).long()[None,:]
                y,_=self.gru(self.emb(x)); toks.append(y.squeeze(0).detach()); sents.append(y.mean(1).squeeze(0).detach())
            return toks, torch.stack(sents,0)

# ---- common data utils (short) ----
def resolve_eeg_dataset_class():
    if "EEGChallengeDataset" in globals() and callable(globals()["EEGChallengeDataset"]): return globals()["EEGChallengeDataset"]
    import importlib, importlib.util, inspect
    tried=[]; spec=os.environ.get("EEG_DATASET_CLASS","").strip()
    if spec:
        try:
            m,c=spec.split(":"); mod=importlib.import_module(m); return getattr(mod,c)
        except Exception as e: tried.append(f"ENV:{spec}->{e}")
    modules=["hnb_eeg","eeg_challenge","eegchallenge","eeg_hnb","eeg_dataset","dataset","data","eeg"]; classes=["EEGChallengeDataset","HNBEEGDataset","HNB_EEG_Dataset"]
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
        labels={k:_to_scalar(desc.get(k)) for k in ["p_factor","internalizing","externalizing","attention","age","sex","gender"]}
        part=_to_dict(rec.get("participant_tsv"))
        for k in list(labels.keys()):
            if labels.get(k) is None: labels[k]=_to_scalar(part.get(k))
        rows.append({"idx":i,"subject":subj,**labels})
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

class EEGSet(Dataset):
    def __init__(self, ds, meta, ids, tcols=("p_factor","internalizing","attention"), sr=128, maxs=4.0):
        self.ds=ds; self.meta=meta; self.ids=ids; self.tcols=[c.lower() for c in tcols]; self.sr=sr; self.maxs=maxs
    def __len__(self): return len(self.ids)
    def __getitem__(self,k):
        idx=self.ids[k]; item=self.ds.datasets[idx]
        X=fetch_eeg_item(item,self.sr,self.maxs)
        if X is None:
            C,T=1,int(self.sr*self.maxs); X=np.zeros((C,T),np.float32)
        X=X.astype(np.float32); mu=X.mean(1,keepdims=True); sd=X.std(1,keepdims=True)+1e-6; X=(X-mu)/sd
        row=self.meta.loc[self.meta["idx"]==idx].iloc[0]
        y=np.array([float(row.get(c,np.nan)) for c in self.tcols],np.float32)
        return {"signal":torch.tensor(X), "y":torch.tensor(y)}

def metrics_reg(y_true,y_pred):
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

# ---- model ----
class EEGEncoder(nn.Module):
    def __init__(self, out_dim=256):
        super().__init__()
        self.net=nn.Sequential(
            nn.Conv1d(1,32,9,padding=4), nn.ReLU(True), nn.MaxPool1d(2),
            nn.Conv1d(32,64,9,padding=4), nn.ReLU(True), nn.MaxPool1d(2),
            nn.Conv1d(64,128,9,padding=4), nn.ReLU(True), nn.AdaptiveAvgPool1d(1)
        )
        self.proj=nn.Linear(128,out_dim)
    def forward(self,x):
        if x.dim()==2: x=x.unsqueeze(0)
        B,C,T=x.shape
        z=x.unsqueeze(2).reshape(B*C,1,T)
        z=self.net(z).squeeze(-1)
        z=self.proj(z).view(B,C,-1)
        return z.mean(1)  # (B,out_dim)

class Mind2MatterReg(nn.Module):
    def __init__(self, txt:FrozenTextEncoder, eeg_dim=256, anchors=6, heads=4, out_dim=3):
        super().__init__()
        self.txt=txt
        self.eeg=EEGEncoder(out_dim=eeg_dim)
        # 语义锚点（固定短语），用作中介
        phrases=[
            "fronto-parietal integration", "frontal theta activity",
            "parietal alpha power", "temporal beta activity",
            "global brain connectivity", "attention control network"
        ]
        toks,_=self.txt.encode(phrases)
        self.register_buffer("anchor_mat", torch.stack([t.mean(0) for t in toks],0))  # (A,Dt)
        self.proj_txt=nn.Linear(self.txt.dim, eeg_dim, bias=False)
        self.head=nn.Sequential(nn.Linear(eeg_dim,128), nn.ReLU(True), nn.Dropout(0.2), nn.Linear(128,out_dim))
    def forward(self, sig):
        g=self.eeg(sig)                    # (1,D)
        A=self.proj_txt(self.anchor_mat)   # (A,D)
        # 与锚点做注意力得到语义中介
        att=torch.softmax(torch.matmul(g, A.t()), dim=-1)  # (1,A)
        z=torch.matmul(att, A)             # (1,D)
        out=self.head(0.5*g + 0.5*z)
        return out

def train_one_epoch(model, loader, optim, device):
    model.train(); tot=0
