# -*- coding: utf-8 -*-
"""
EEG-GPT (regression): HNB-EEG 多任务回归（p_factor, internalizing, attention）
核心：冻结文本编码器 + FiLM(γ/β) 用任务提示调制 EEG 表征，再回归

依赖：
pip install numpy pandas scikit-learn torch mne tqdm
# 可选（冻结文本编码器）：
pip install transformers sentencepiece

可选环境变量：
LLM_MODEL_NAME="sentence-transformers/all-MiniLM-L6-v2"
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

# =========================
# 冻结文本编码器（句向量）
# =========================
class FrozenTextEncoder(nn.Module):
    def __init__(self, device):
        super().__init__()
        self.device = device
        self.use_hf = False
        self.dim = 384
        self.tokenizer = None
        self.hf_model = None
        name = os.environ.get("LLM_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
        try:
            from transformers import AutoTokenizer, AutoModel
            self.tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
            self.hf_model = AutoModel.from_pretrained(name, trust_remote_code=True).to(device)
            for p in self.hf_model.parameters(): p.requires_grad = False
            self.hf_model.eval()
            out = self.hf_model(**self.tokenizer("hi", return_tensors="pt").to(device)).last_hidden_state
            self.dim = int(out.size(-1))
            self.use_hf = True
            print(f"[TextEncoder] HF model loaded: {name}, dim={self.dim}")
        except Exception as e:
            print(f"[TextEncoder] HF unavailable -> fallback BiGRU ({e})")
            self.char_emb = nn.Embedding(128, self.dim)
            self.gru = nn.GRU(self.dim, self.dim//2, bidirectional=True, batch_first=True)
            for p in self.parameters(): p.requires_grad = False
            self.to(device)

    @torch.no_grad()
    def encode_sentence(self, text: str) -> torch.Tensor:
        if self.use_hf:
            toks = self.tokenizer([text], return_tensors="pt", padding=True, truncation=True).to(self.device)
            hs = self.hf_model(**toks).last_hidden_state  # (1,L,D)
            return hs.mean(1).squeeze(0).detach()        # (D,)
        # fallback
        arr = [ord(c)%128 for c in (text or "")[:256]] or [0]
        x = torch.tensor(arr, dtype=torch.long, device=self.device)[None,:]
        y,_ = self.gru(self.char_emb(x))
        return y.mean(1).squeeze(0).detach()

# =========================
# 自动解析 EEGChallengeDataset
# =========================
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

try: import mne
except Exception: mne=None

# =========================
# 通用 & 预处理
# =========================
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

def build_meta(ds) -> pd.DataFrame:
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
    meta=pd.DataFrame(rows)
    return meta.rename(columns={c:c.lower() for c in meta.columns})

def fetch_eeg_item(item, target_sr=128, max_len_s=4.0):
    try:
        raw=getattr(item,"raw",None)
        if raw is not None:
            if mne is not None and isinstance(raw, mne.io.BaseRaw):
                raw=raw.copy().load_data()
                sf=float(raw.info.get("sfreq", target_sr))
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

# 区域分组（简化）
DEFAULT_REGIONS=["frontal","central","parietal","temporal","occipital"]
def region_groups(C:int, ch_names:Optional[List[str]]=None)->Dict[str,List[int]]:
    g={r:[] for r in DEFAULT_REGIONS}
    if ch_names and len(ch_names)==C:
        for i,nm in enumerate(ch_names):
            u=str(nm).upper()
            if u.startswith(("FP","F")): g["frontal"].append(i)
            elif u.startswith(("C","FC")): g["central"].append(i)
            elif u.startswith(("P","CP")): g["parietal"].append(i)
            elif u.startswith(("T","FT","TP")): g["temporal"].append(i)
            elif u.startswith(("O",)): g["occipital"].append(i)
            else: g["central"].append(i)
    else:
        k=len(DEFAULT_REGIONS)
        for i in range(C): g[DEFAULT_REGIONS[i%k]].append(i)
    return {k:v for k,v in g.items() if v}

# =========================
# 数据集
# =========================
class HNBEegDataset(Dataset):
    def __init__(self, ds, meta, idx_list, target_cols=("p_factor","internalizing","attention"),
                 target_sr=128, max_len_s=4.0):
        self.ds=ds; self.meta=meta; self.idx_list=idx_list
        self.cols=[c.lower() for c in target_cols]
        self.target_sr=target_sr; self.max_len_s=max_len_s

    def __len__(self): return len(self.idx_list)

    def __getitem__(self,k:int):
        idx=self.idx_list[k]; item=self.ds.datasets[idx]
        X=fetch_eeg_item(item,self.target_sr,self.max_len_s)
        if X is None:
            C,T=1,int(self.max_len_s*self.target_sr); X=np.zeros((C,T),np.float32)
        X=X.astype(np.float32); mu=X.mean(1,keepdims=True); std=X.std(1,keepdims=True)+1e-6
        X=(X-mu)/std
        row=self.meta.loc[self.meta["idx"]==idx].iloc[0]
        y=np.array([float(row.get(c,np.nan)) for c in self.cols], np.float32)
        desc=_to_dict(getattr(item,"description",None)); task=str(desc.get("task") or row.get("task") or "unknown task")
        rec=_to_dict(getattr(item,"record",None)); ch_names=rec.get("channel_names",None)
        return {"idx":idx,"signal":torch.tensor(X,torch.float32),"y":torch.tensor(y,torch.float32),
                "task_text": f"EEG task: {task}. Predict p_factor, internalizing, attention.", "ch_names":ch_names}

# =========================
# 模型：EEG 编码 + FiLM(LLM)
# =========================
class EEGEncoder(nn.Module):
    """轻量 1D CNN 通道编码 -> (C,D)"""
    def __init__(self, out_dim=128):
        super().__init__()
        self.net=nn.Sequential(
            nn.Conv1d(1,16,9,padding=4), nn.ReLU(True), nn.MaxPool1d(2),
            nn.Conv1d(16,32,9,padding=4), nn.ReLU(True), nn.MaxPool1d(2),
            nn.Conv1d(32,32,9,padding=4), nn.ReLU(True), nn.AdaptiveAvgPool1d(1)
        )
        self.proj=nn.Linear(32, out_dim)
    def forward(self, signal:torch.Tensor)->torch.Tensor:
        if signal.dim()==2: signal=signal.unsqueeze(0)
        B,C,T=signal.shape
        x=signal.unsqueeze(2).reshape(B*C,1,T)
        x=self.net(x).squeeze(-1)   # (B*C,32)
        x=self.proj(x).view(B,C,-1) # (B,C,D)
        if B==1: x=x.squeeze(0)     # (C,D)
        return x

class FiLMAdapter(nn.Module):
    """从文本句向量生成 γ/β，调制 EEG tokens"""
    def __init__(self, text_dim:int, eeg_dim:int):
        super().__init__()
        self.proj = nn.Linear(text_dim, eeg_dim*2)
    def forward(self, eeg_tokens:torch.Tensor, text_vec:torch.Tensor)->torch.Tensor:
        # eeg_tokens: (N,Deeg)  text_vec: (Dtxt,)
        gb=self.proj(text_vec)  # (2*Deeg,)
        D=eeg_tokens.size(-1)
        gamma, beta = gb[:D], gb[D:]
        return eeg_tokens*(1+gamma) + beta

class EEGGPTRegressor(nn.Module):
    def __init__(self, txt_enc:FrozenTextEncoder, eeg_dim=128):
        super().__init__()
        self.txt=txt_enc
        self.eeg_enc=EEGEncoder(out_dim=eeg_dim)
        self.adapter=FiLMAdapter(text_dim=self.txt.dim, eeg_dim=eeg_dim)
        self.head=nn.Sequential(nn.Linear(eeg_dim,128), nn.ReLU(True), nn.Dropout(0.2), nn.Linear(128,3))
    def forward(self, signal:torch.Tensor, task_text:str, ch_names=None):
        tok=self.eeg_enc(signal)                 # (C,D)
        # 区域聚合 + 全局
        C=tok.size(0); groups=region_groups(C, ch_names)
        reg=[]
        for ids in groups.values():
            idx=torch.tensor(ids, device=tok.device, dtype=torch.long)
            reg.append(tok.index_select(0, idx).mean(0))
        reg_tok=torch.stack(reg,0) if reg else tok.mean(0,keepdim=True)
        global_tok=tok.mean(0,keepdim=True)
        eeg_tokens=torch.cat([tok, reg_tok, global_tok],0)  # (N,D)

        tvec=self.txt.encode_sentence(task_text).to(eeg_tokens.device)  # (Dtxt,)
        mod=self.adapter(eeg_tokens, tvec)   # (N,D)
        g=mod.mean(0,keepdim=True)          # (1,D)
        pred=self.head(g).squeeze(0)        # (3,)
        return pred

# =========================
# 训练与评估
# =========================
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

def train_one_epoch(model, loader, optim, device):
    model.train(); total=0.0; n=0
    for b in loader:
        sig=b["signal"].to(device); y=b["y"].to(device).unsqueeze(0)  # (1,3)
        pred=model(sig, b["task_text"][0], b["ch_names"])
        loss=F.mse_loss(pred.unsqueeze(0), y)
        optim.zero_grad(); loss.backward(); optim.step()
        total+=loss.item(); n+=1
    return total/max(1,n)

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval(); ys=[]; ps=[]
    for b in loader:
        sig=b["signal"].to(device); y=b["y"].cpu().numpy()[None,:]
        pred=model(sig, b["task_text"][0], b["ch_names"]).detach().cpu().numpy()[None,:]
        ys.append(y); ps.append(pred)
    if not ys: return {}
    y_true=np.vstack(ys); y_pred=np.vstack(ps)
    return metrics_reg(y_true,y_pred)

# =========================
# 主流程
# =========================
def main():
    set_seed(42)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    EEGChallengeDataset=resolve_eeg_dataset_class()
    ds=EEGChallengeDataset(release="R5", cache_dir="./cache")

    # quick check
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

    txt_enc=FrozenTextEncoder(device)
    results=[]; fold=0

    for tr,te in gkf.split(idx_all, groups=groups):
        fold+=1
        tr_ids=[idx_all[i] for i in tr]; te_ids=[idx_all[i] for i in te]
        train_set=HNBEegDataset(ds,meta,tr_ids,targets); test_set=HNBEegDataset(ds,meta,te_ids,targets)
        train_loader=DataLoader(train_set,batch_size=1,shuffle=True,num_workers=0)
        test_loader =DataLoader(test_set ,batch_size=1,shuffle=False,num_workers=0)

        model=EEGGPTRegressor(txt_enc, eeg_dim=128).to(device)
        optim=torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        sch=torch.optim.lr_scheduler.ReduceLROnPlateau(optim, mode="min", factor=0.5, patience=3)

        best=float("inf"); best_metrics=None; patience=8; bad=0
        for ep in range(1,31):
            tl=train_one_epoch(model, train_loader, optim, device)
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
    print("\n==== 5-Fold Macro Averages (EEG-GPT regression) ====")
    for k,v in mean.items(): print(f"{k}: {v:.4f}")

if __name__=="__main__":
    main()
