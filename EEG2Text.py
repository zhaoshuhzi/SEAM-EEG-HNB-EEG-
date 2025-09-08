# -*- coding: utf-8 -*-
"""
EEG2Text (regression): HNB-EEG 多任务回归
核心：多视角一致性（两种增广）+ 共享 EEG 编码器；无 LLM、无锚点

依赖：
pip install numpy pandas scikit-learn torch mne tqdm
"""
import os, sys, math, json, random
from pathlib import Path
from typing import Optional, List, Dict, Tuple
import numpy as np, pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

try: import mne
except Exception: mne=None

# ---------- 通用 ----------
def set_seed(s=42):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def _to_dict(v):
    if v is None: return {}
    if isinstance(v,dict): return v
    try: return dict(v)
    except Exception:
        try: return v.to_dict()
        except Exception: return {}

def _to_scalar(v):
    if hasattr(v,"item") and not isinstance(v,(str,bytes)):
        try: return v.item()
        except Exception: pass
    return v

def resolve_eeg_dataset_class():
    if "EEGChallengeDataset" in globals() and callable(globals()["EEGChallengeDataset"]):
        return globals()["EEGChallengeDataset"]
    import importlib, importlib.util, inspect
    tried=[]
    spec=os.environ.get("EEG_DATASET_CLASS","").strip()
    if spec:
        try:
            m,c=spec.split(":"); mod=importlib.import_module(m); cls=getattr(mod,c); return cls
        except Exception as e:
            tried.append(f"ENV {spec}->{e}")
    for m in ["hnb_eeg","eeg_challenge","eegchallenge","eeg_hnb","eeg_dataset","dataset","data","eeg"]:
        try:
            mod=importlib.import_module(m)
            for c in ["EEGChallengeDataset","HNBEEGDataset","HNB_EEG_Dataset"]:
                if hasattr(mod,c) and inspect.isclass(getattr(mod,c)): return getattr(mod,c)
        except Exception as e:
            tried.append(f"import {m}->{e}")
    root=Path.cwd()
    for f in list(root.glob("*.py"))+list(root.glob("*/*.py")):
        try:
            name=f"_auto_{abs(hash(f.as_posix()))}"
            spec=importlib.util.spec_from_file_location(name,f.as_posix())
            if spec and spec.loader:
                mod=importlib.util.module_from_spec(spec); sys.modules[name]=mod; spec.loader.exec_module(mod)
                for c in ["EEGChallengeDataset","HNBEEGDataset","HNB_EEG_Dataset"]:
                    if hasattr(mod,c): return getattr(mod,c)
        except Exception as e:
            tried.append(f"load {f}->{e}")
    raise ImportError("未能自动导入 EEGChallengeDataset:\n- "+"\n- ".join(tried[:20]))

def build_meta(ds)->pd.DataFrame:
    rows=[]
    for i,item in enumerate(ds.datasets):
        desc=_to_dict(getattr(item,"description",None))
        rec=_to_dict(getattr(item,"record",None))
        subj=_to_scalar(desc.get("subject")) or _to_scalar(desc.get("participant_id"))
        task=_to_scalar(desc.get("task"))
        labels={k:_to_scalar(desc.get(k)) for k in ["p_factor","internalizing","externalizing","attention","age","sex","gender"]}
        part=_to_dict(rec.get("participant_tsv"))
        for k in labels.keys():
            if labels.get(k) is None: labels[k]=_to_scalar(part.get(k))
        rows.append({"idx":i,"subject":subj,"task":task,**labels})
    return pd.DataFrame(rows).rename(columns={c:c.lower() for c in rows[0].keys()}) if rows else pd.DataFrame()

def fetch_eeg_item(item, target_sr=128, max_len_s=4.0):
    try:
        raw=getattr(item,"raw",None)
        if raw is not None:
            if mne is not None and isinstance(raw, mne.io.BaseRaw):
                raw=raw.copy().load_data(); sf=float(raw.info.get("sfreq", target_sr))
                if abs(sf-target_sr)>1e-6: raw.resample(target_sr); sf=target_sr
                T=int(max_len_s*sf); X=raw.get_data()
                C,Ttot=X.shape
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
            a=rec[k]
            try:
                X=np.load(a) if isinstance(a,str) and a.endswith(".npy") and Path(a).exists() else (a if isinstance(a,np.ndarray) else None)
                if X is not None and X.ndim==2:
                    C,Ttot=X.shape; T=int(max_len_s*target_sr)
                    if Ttot>=T: return X[:,:T]
                    pad=np.zeros((C,T-Ttot),X.dtype); return np.concatenate([X,pad],1)
            except Exception: continue
    return None

# ---------- 数据集 ----------
class HNBEegMVTDataset(Dataset):
    def __init__(self, ds, meta, idx_list, target_cols=("p_factor","internalizing","attention"),
                 target_sr=128, max_len_s=4.0):
        self.ds=ds; self.meta=meta; self.ids=idx_list
        self.cols=[c.lower() for c in target_cols]
        self.sr=target_sr; self.win=max_len_s
    def __len__(self): return len(self.ids)
    def __getitem__(self,k:int):
        idx=self.ids[k]; it=self.ds.datasets[idx]
        X=fetch_eeg_item(it,self.sr,self.win)
        if X is None:
            C,T=1,int(self.sr*self.win); X=np.zeros((C,T),np.float32)
        X=X.astype(np.float32); mu=X.mean(1,keepdims=True); std=X.std(1,keepdims=True)+1e-6
        X=(X-mu)/std
        row=self.meta.loc[self.meta["idx"]==idx].iloc[0]
        y=np.array([float(row.get(c,np.nan)) for c in self.cols], np.float32)
        return {"idx":idx,"signal":torch.tensor(X,torch.float32),"y":torch.tensor(y,torch.float32)}

# ---------- 模型 ----------
class EEGConvEnc(nn.Module):
    """时间卷积 + 通道池化 -> 全局向量"""
    def __init__(self, out_dim=128):
        super().__init__()
        self.conv=nn.Sequential(
            nn.Conv1d(1,32,7,padding=3), nn.ReLU(True), nn.MaxPool1d(2),
            nn.Conv1d(32,64,9,padding=4), nn.ReLU(True), nn.MaxPool1d(2),
            nn.Conv1d(64,64,9,padding=4), nn.ReLU(True), nn.AdaptiveAvgPool1d(1)
        )
        self.proj=nn.Linear(64, out_dim)
    def forward(self, x:torch.Tensor)->torch.Tensor:
        # x: (C,T)
        if x.dim()==2: x=x.unsqueeze(0)
        B,C,T=x.shape
        z=x.unsqueeze(2).reshape(B*C,1,T)
        z=self.conv(z).squeeze(-1)         # (B*C,64)
        z=self.proj(z).view(B,C,-1)        # (B,C,D)
        g=z.mean(1)                        # (B,D)
        return g.squeeze(0) if B==1 else g # (D) or (B,D)

def random_view(sig:torch.Tensor, noise_std=0.05, shift_frac=0.05)->torch.Tensor:
    """生成 view：轻微高斯噪声 + 循环时移"""
    x=sig.clone()
    if noise_std>0:
        x = x + noise_std*torch.randn_like(x)
    if shift_frac>0:
        T=x.size(-1); s=int(T*shift_frac)
        k=random.randint(-s,s)
        if k!=0:
            x = torch.roll(x, shifts=k, dims=-1)
    return x

class EEG2TextRegressor(nn.Module):
    def __init__(self, d=128, lambda_cons=0.1):
        super().__init__()
        self.enc=EEGConvEnc(out_dim=d)
        self.head=nn.Sequential(nn.Linear(d,128), nn.ReLU(True), nn.Dropout(0.2), nn.Linear(128,3))
        self.lambda_cons=lambda_cons
    def forward(self, sig:torch.Tensor, return_consistency=False):
        v1=random_view(sig, 0.05, 0.05)
        v2=random_view(sig, 0.05, 0.05)
        g1=self.enc(v1)        # (D)
        g2=self.enc(v2)        # (D)
        g=(g1+g2)/2
        pred=self.head(g.unsqueeze(0)).squeeze(0)  # (3,)
        if return_consistency:
            cons=F.mse_loss(g1, g2)
            return pred, cons
        return pred

# ---------- 训练评估 ----------
def metrics_reg(y_true:np.ndarray, y_pred:np.ndarray)->Dict[str,float]:
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    def pr(a,b):
        if a.std()<1e-8 or b.std()<1e-8: return 0.0
        return float(np.corrcoef(a,b)[0,1])
    out={}; names=["p_factor","internalizing","attention"]
    maes=[]; rmses=[]; r2s=[]; prs=[]
    for j,n in enumerate(names):
        yt=y_true[:,j]; yp=y_pred[:,j]
        m=np.isfinite(yt)&np.isfinite(yp)
        if m.sum()==0: mae=rmse=r2=r=np.nan
        else:
            mae=mean_absolute_error(yt[m],yp[m]); rmse=math.sqrt(mean_squared_error(yt[m],yp[m]))
            r2=r2_score(yt[m],yp[m]); r=pr(yt[m],yp[m])
        out[f"{n}_MAE"]=mae; out[f"{n}_RMSE"]=rmse; out[f"{n}_R2"]=r2; out[f"{n}_Pearson"]=r
        maes.append(mae); rmses.append(rmse); r2s.append(r2); prs.append(r)
    out["MAE_macro"]=float(np.nanmean(maes)); out["RMSE_macro"]=float(np.nanmean(rmses))
    out["R2_macro"]=float(np.nanmean(r2s));   out["Pearson_macro"]=float(np.nanmean(prs))
    return out

def train_one_epoch(model, loader, optim, device, lambda_cons=0.1):
    model.train(); total=0.0; n=0
    for b in loader:
        sig=b["signal"].to(device); y=b["y"].to(device).unsqueeze(0)
        pred, cons = model(sig, return_consistency=True)
        loss = F.mse_loss(pred.unsqueeze(0), y) + lambda_cons*cons
        optim.zero_grad(); loss.backward(); optim.step()
        total+=loss.item(); n+=1
    return total/max(1,n)

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval(); ys=[]; ps=[]
    for b in loader:
        sig=b["signal"].to(device); y=b["y"].cpu().numpy()[None,:]
        pred=model(sig, return_consistency=False).detach().cpu().numpy()[None,:]
        ys.append(y); ps.append(pred)
    if not ys: return {}
    y_true=np.vstack(ys); y_pred=np.vstack(ps)
    return metrics_reg(y_true,y_pred)

# ---------- 主 ----------
def main():
    set_seed(42)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    EEGChallengeDataset=resolve_eeg_dataset_class()
    ds=EEGChallengeDataset(release="R5", cache_dir="./cache")

    first=fetch_eeg_item(ds.datasets[0],128,4.0)
    print(f"Loaded: {len(ds.datasets)} items; first shape={None if first is None else first.shape}")

    meta=build_meta(ds)
    targets=["p_factor","internalizing","attention"]
    keep=np.any(meta[targets].notna().values, axis=1)
    meta=meta.loc[keep].reset_index(drop=True)
    if "subject" not in meta.columns: meta["subject"]=meta["idx"]
    meta["subject"]=meta["subject"].fillna(meta["idx"]).astype(str)

    from sklearn.model_selection import GroupKFold
    gkf=GroupKFold(n_splits=5)
    idx_all=meta["idx"].tolist(); groups=meta["subject"].tolist()

    results=[]; fold=0
    for tr,te in gkf.split(idx_all, groups=groups):
        fold+=1
        tr_ids=[idx_all[i] for i in tr]; te_ids=[idx_all[i] for i in te]
        train_set=HNBEegMVTDataset(ds,meta,tr_ids,targets); test_set=HNBEegMVTDataset(ds,meta,te_ids,targets)
        train_loader=DataLoader(train_set,batch_size=1,shuffle=True,num_workers=0)
        test_loader =DataLoader(test_set ,batch_size=1,shuffle=False,num_workers=0)

        model=EEG2TextRegressor(d=128, lambda_cons=0.1).to(device)
        optim=torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        sch=torch.optim.lr_scheduler.ReduceLROnPlateau(optim, mode="min", factor=0.5, patience=3)

        best=float("inf"); best_metrics=None; patience=8; bad=0
        for ep in range(1,31):
            tl=train_one_epoch(model, train_loader, optim, device, lambda_cons=0.1)
            vm=evaluate(model, test_loader, device); score=vm.get("MAE_macro", np.inf); sch.step(score)
            if score<best: best=score; best_metrics=vm; bad=0
            else:
                bad+=1
                if bad>=patience: break
            print(f"[Fold {fold:02d}][Epoch {ep:02d}] train={tl:.4f}  "
                  f"val_MAE={vm.get('MAE_macro',np.nan):.4f}  "
                  f"val_R2={vm.get('R2_macro',np.nan):.4f}")
        print(f"[Fold {fold:02d}] best:", json.dumps(best_metrics, ensure_ascii=False, indent=2))
        results.append(best_metrics)

    keys=list(results[0].keys()); mean={k: float(np.nanmean([r[k] for r in results])) for k in keys}
    print("\n==== 5-Fold Macro Averages (EEG2Text regression) ====")
    for k,v in mean.items(): print(f"{k}: {v:.4f}")

if __name__=="__main__":
    main()
