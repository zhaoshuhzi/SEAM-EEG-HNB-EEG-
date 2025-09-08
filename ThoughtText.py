# -*- coding: utf-8 -*-
"""
Thought2Text-style (EEG -> text-LLM embedding) adapted for regression
Key idea: EEG encoder + projection to LLM token space + cross-attention fusion with an instruction prompt,
then pooled to predict (p_factor, internalizing, attention).
"""

import os, sys, math, json, random
from pathlib import Path
from typing import Optional, List, Dict, Tuple
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# ---------- Frozen text encoder ----------
class FrozenTextEncoder(nn.Module):
    def __init__(self, device):
        super().__init__()
        self.device=device; self.use_hf=False; self.dim=384
        self.tokenizer=None; self.hf_model=None
        name=os.environ.get("LLM_MODEL_NAME","sentence-transformers/all-MiniLM-L6-v2")
        try:
            from transformers import AutoTokenizer, AutoModel
            self.tokenizer=AutoTokenizer.from_pretrained(name, trust_remote_code=True)
            self.hf_model=AutoModel.from_pretrained(name, trust_remote_code=True)
            for p in self.hf_model.parameters(): p.requires_grad=False
            self.hf_model.eval().to(device)
            out=self.hf_model(**self.tokenizer("hello",return_tensors="pt").to(device)).last_hidden_state
            self.dim=int(out.size(-1)); self.use_hf=True
            print(f"[TextEncoder] HF: {name} dim={self.dim}")
        except Exception as e:
            print(f"[TextEncoder] HF unavailable, fallback BiGRU ({e})")
            self.char_emb=nn.Embedding(128,self.dim)
            self.gru=nn.GRU(self.dim,self.dim//2,bidirectional=True,batch_first=True)
            for p in self.parameters(): p.requires_grad=False
            self.to(device)
    @torch.no_grad()
    def encode(self, texts: List[str]):
        if self.use_hf:
            toks=self.tokenizer(texts,return_tensors="pt",padding=True,truncation=True).to(self.device)
            out=self.hf_model(**toks).last_hidden_state
            lens=toks["attention_mask"].sum(1).tolist()
            token_list=[out[i,:lens[i]].detach() for i in range(out.size(0))]
            sent=out.mean(1).detach()
            return token_list, sent
        else:
            toks=[]; sents=[]
            for t in texts:
                arr=[ord(c)%128 for c in (t or "")[:256]] or [0]
                x=torch.tensor(arr,device=self.device).long()[None,:]
                y,_=self.gru(self.char_emb(x))
                toks.append(y.squeeze(0).detach()); sents.append(y.mean(1).squeeze(0).detach())
            return toks, torch.stack(sents,0)

# ---------- common data utils ----------
def resolve_eeg_dataset_class():
    if "EEGChallengeDataset" in globals() and callable(globals()["EEGChallengeDataset"]): return globals()["EEGChallengeDataset"]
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

class LLMEEGDataset(Dataset):
    def __init__(self, ds, meta, idx_list, tcols=("p_factor","internalizing","attention"), target_sr=128, max_len_s=4.0):
        self.ds=ds; self.meta=meta; self.ids=idx_list; self.tcols=[c.lower() for c in tcols]; self.sr=target_sr; self.maxlen=max_len_s
    def __len__(self): return len(self.ids)
    def __getitem__(self,k):
        idx=self.ids[k]; item=self.ds.datasets[idx]
        X=fetch_eeg_item(item,self.sr,self.maxlen)
        if X is None:
            C,T=1,int(self.sr*self.maxlen); X=np.zeros((C,T),np.float32)
        X=X.astype(np.float32); mu=X.mean(1,keepdims=True); sd=X.std(1,keepdims=True)+1e-6; X=(X-mu)/sd
        row=self.meta.loc[self.meta["idx"]==idx].iloc[0]
        y=np.array([float(row.get(c,np.nan)) for c in self.tcols],np.float32)
        desc=_to_dict(getattr(item,"description",None)); task=str(desc.get("task") or row.get("task") or "unknown")
        prompt=f"EEG task: {task}. Predict p_factor, internalizing, attention."
        return {"signal":torch.tensor(X), "y":torch.tensor(y), "prompt":prompt}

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

# ---------- Model ----------
class EEGEncoder(nn.Module):
    def __init__(self, out_dim=128):
        super().__init__()
        self.net=nn.Sequential(
            nn.Conv1d(1,16,9,padding=4), nn.ReLU(True), nn.MaxPool1d(2),
            nn.Conv1d(16,32,9,padding=4), nn.ReLU(True), nn.MaxPool1d(2),
            nn.Conv1d(32,64,9,padding=4), nn.ReLU(True), nn.AdaptiveAvgPool1d(1)
        )
        self.proj=nn.Linear(64,out_dim)
    def forward(self, x):  # x:(C,T)
        if x.dim()==2: x=x.unsqueeze(0)
        B,C,T=x.shape
        z=x.unsqueeze(2).reshape(B*C,1,T)
        z=self.net(z).squeeze(-1)
        z=self.proj(z).view(B,C,-1)   # (B,C,D)
        g=z.mean(1)                   # (B,D)
        return g

class T2TRegressor(nn.Module):
    def __init__(self, txt:FrozenTextEncoder, eeg_dim=128, heads=4, out_dim=3):
        super().__init__()
        self.txt=txt
        self.eeg=EEGEncoder(out_dim=eeg_dim)
        self.txt_proj=nn.Linear(self.txt.dim, eeg_dim, bias=False)
        self.attn=nn.MultiheadAttention(eeg_dim, heads, batch_first=True)
        self.head=nn.Sequential(nn.Linear(eeg_dim,128), nn.ReLU(True), nn.Dropout(0.2), nn.Linear(128,out_dim))
    def forward(self, sig, prompt:str):
        g=self.eeg(sig)             # (1,D)
        tok_list,_=self.txt.encode([prompt])
        Ttok=tok_list[0]            # (L,Dt)
        Ttok=self.txt_proj(Ttok)    # (L,D)
        q=g.unsqueeze(0)            # (1,1,D)
        k=v=Ttok.unsqueeze(0)       # (1,L,D)
        out,_=self.attn(q,k,v)      # (1,1,D)
        z=(out+q).squeeze(0).squeeze(0)  # (D,)
        return self.head(z.unsqueeze(0)) # (1,3)

# ---------- train/eval ----------
def train_one_epoch(model, loader, optim, device):
    model.train(); tot=0; n=0
    for b in loader:
        x=b["signal"].to(device); y=b["y"].to(device)
        pred=model(x, b["prompt"][0])
        loss=F.mse_loss(pred,y)
        optim.zero_grad(); loss.backward(); optim.step()
        tot+=float(loss.item()); n+=1
    return tot/max(1,n)
@torch.no_grad()
def evaluate(model, loader, device):
    model.eval(); ys=[]; ps=[]
    for b in loader:
        x=b["signal"].to(device); y=b["y"].cpu().numpy()
        p=model(x, b["prompt"][0]).detach().cpu().numpy()
        ys.append(y); ps.append(p)
    if not ys: return {}
    y_true=np.vstack(ys); y_pred=np.vstack(ps)
    return metrics_reg(y_true,y_pred)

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

    txt=FrozenTextEncoder(device)
    results=[]; fold=0
    for tr,te in gkf.split(idx_all, groups=groups):
        fold+=1
        tl=DataLoader(LLMEEGDataset(ds,meta,[idx_all[i] for i in tr],tcols), batch_size=1, shuffle=True)
        vl=DataLoader(LLMEEGDataset(ds,meta,[idx_all[i] for i in te],tcols), batch_size=1, shuffle=False)
        model=T2TRegressor(txt, eeg_dim=128, heads=4, out_dim=3).to(device)
        opt=torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        sch=torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3)
        best=float("inf"); bestm=None; patience=8; bad=0; max_epochs=30
        for ep in range(1,max_epochs+1):
            tloss=train_one_epoch(model, tl, opt, device)
            vm=evaluate(model, vl, device); score=vm.get("MAE_macro", np.inf); sch.step(score)
            if score<best: best=score; bestm=vm; bad=0
            else:
                bad+=1
                if bad>=patience: break
            print(f"[Thought2Text-reg][Fold {fold}][Epoch {ep}] train={tloss:.4f} val_MAE={vm.get('MAE_macro',np.nan):.4f}")
        print(f"[Thought2Text-reg][Fold {fold}] best:", json.dumps(bestm,indent=2,ensure_ascii=False)); results.append(bestm)
    keys=list(results[0].keys()); mean={k: float(np.nanmean([r[k] for r in results])) for k in keys}
    print("\n==== 5-Fold Macro Averages (Thought2Text-style) ====")
    for k,v in mean.items(): print(f"{k}: {v:.4f}")

if __name__=="__main__":
    main()
