# -*- coding: utf-8 -*-
"""
HNB-EEG 多任务回归（p_factor, internalizing, attention）
模型：通道级 1D-CNN 编码 + 纯 PyTorch 实现的图注意力(GAT) + 多任务回归
指标：MAE, RMSE, R^2, Pearson r

依赖：
pip install numpy pandas scikit-learn torch mne tqdm
"""

import os
import sys
import math
import random
import json
from pathlib import Path
from typing import Tuple, Optional, List, Dict

import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# =========================
# 1) 自动解析并导入 EEGChallengeDataset
# =========================
def resolve_eeg_dataset_class():
    """
    返回 EEGChallengeDataset 类；尽量自动导入：
    优先级：
      A. 全局已定义
      B. 环境变量 EEG_DATASET_CLASS="pkg.mod:Class"
      C. 常见模块名 × 常见类名笛卡尔搜索并 import
      D. 在当前目录及子目录(深度≤2)扫描 .py 文件，动态加载模块并查找类
    找不到则抛出 ImportError（会包含已尝试过的路径提示）。
    """
    # A. 全局
    if "EEGChallengeDataset" in globals() and callable(globals()["EEGChallengeDataset"]):
        return globals()["EEGChallengeDataset"]

    import importlib, importlib.util, inspect

    tried = []

    # B. 环境变量
    spec = os.environ.get("EEG_DATASET_CLASS", "").strip()
    if spec:
        try:
            mod_path, cls_name = spec.split(":")
            mod = importlib.import_module(mod_path)
            cls = getattr(mod, cls_name)
            return cls
        except Exception as e:
            tried.append(f"ENV:{spec} -> {e}")

    # C. 常见模块×类名
    module_candidates = [
        "hnb_eeg", "eeg_challenge", "eegchallenge", "eeg_hnb",
        "eeg_dataset", "dataset", "data", "eeg",
        "your_pkg",
    ]
    class_candidates = [
        "EEGChallengeDataset", "HNBEEGDataset", "HNB_EEG_Dataset",
    ]
    for m in module_candidates:
        try:
            mod = importlib.import_module(m)
            for cname in class_candidates:
                if hasattr(mod, cname):
                    cls = getattr(mod, cname)
                    if inspect.isclass(cls):
                        return cls
            tried.append(f"import {m} (found: {dir(mod)[:8]}...)")
        except Exception as e:
            tried.append(f"import {m} -> {e}")

    # D. 扫描当前目录及子目录（深度≤2）下的 .py 文件并动态加载
    root = Path.cwd()
    py_files: List[Path] = []
    for d in [root] + [p for p in root.glob("*") if p.is_dir()] + [p for p in root.glob("*/*") if p.is_dir()]:
        for f in d.glob("*.py"):
            py_files.append(f)

    for f in py_files:
        mod_name = f"_auto_mod_{abs(hash(f.as_posix()))}"
        try:
            spec = importlib.util.spec_from_file_location(mod_name, f.as_posix())
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                sys.modules[mod_name] = mod
                spec.loader.exec_module(mod)  # 动态加载
                for cname in class_candidates:
                    if hasattr(mod, cname):
                        cls = getattr(mod, cname)
                        if inspect.isclass(cls):
                            return cls
        except Exception as e:
            tried.append(f"load {f} -> {e}")

    msg = "未能自动导入 EEGChallengeDataset。已尝试：\n  - " + "\n  - ".join(tried[:20])
    if len(tried) > 20:
        msg += f"\n  ... 其余 {len(tried)-20} 条略"
    raise ImportError(msg)

# 可选：MNE
try:
    import mne
except Exception:
    mne = None

# --------------------------
# 通用工具
# --------------------------
def set_seed(seed: int = 42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def _to_scalar(v):
    if hasattr(v, "item") and not isinstance(v, (str, bytes)):
        try: return v.item()
        except Exception: pass
    return v

def _to_dict(v):
    if v is None: return {}
    if isinstance(v, dict): return v
    try: return dict(v)
    except Exception:
        try: return v.to_dict()
        except Exception: return {}

def compute_corr_topk_edges(X: np.ndarray, topk: int = 8) -> Tuple[np.ndarray, np.ndarray]:
    C, T = X.shape
    with np.errstate(invalid="ignore"):
        corr = np.corrcoef(X)
    corr = np.nan_to_num(corr, nan=0.0); np.fill_diagonal(corr, 0.0)
    rows, cols = [], []
    for i in range(C):
        k = min(topk, C-1)
        if k <= 0: continue
        idx = np.argpartition(-np.abs(corr[i]), kth=k-1)[:k]
        for j in idx:
            if i != j:
                rows.append(i); cols.append(j)
    rows2 = rows + cols; cols2 = cols + rows
    return np.array(rows2, np.int64), np.array(cols2, np.int64)

def edge_index_to_adj(edge_row, edge_col, num_nodes, self_loop=True):
    A = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    A[edge_row, edge_col] = 1.0
    if self_loop: np.fill_diagonal(A, 1.0)
    return np.maximum(A, A.T)

# --------------------------
# 信号提取与数据表
# --------------------------
def build_meta(ds) -> pd.DataFrame:
    rows = []
    for i, item in enumerate(ds.datasets):
        desc = _to_dict(getattr(item, "description", None))
        rec  = _to_dict(getattr(item, "record", None))

        subj = _to_scalar(desc.get("subject"))
        if subj is None: subj = _to_scalar(desc.get("participant_id"))
        task = _to_scalar(desc.get("task"))

        labels = {}
        for k in ["p_factor","internalizing","externalizing","attention","age","sex","gender"]:
            labels[k] = _to_scalar(desc.get(k))
        part = _to_dict(rec.get("participant_tsv"))
        for k in ["p_factor","internalizing","externalizing","attention","age","sex","gender"]:
            if labels.get(k) is None:
                labels[k] = _to_scalar(part.get(k))
        rows.append({"idx": i, "subject": subj, "task": task, **labels})
    meta = pd.DataFrame(rows)
    meta = meta.rename(columns={c: c.lower() for c in meta.columns})
    return meta

def fetch_eeg_item(item, target_sr=128, max_len_s=4.0) -> Optional[np.ndarray]:
    try:
        raw = getattr(item, "raw", None)
        if raw is not None:
            if mne is not None and isinstance(raw, mne.io.BaseRaw):
                raw = raw.copy().load_data()
                sf = float(raw.info.get("sfreq", target_sr))
                if abs(sf - target_sr) > 1e-6:
                    raw.resample(target_sr); sf = target_sr
                T = int(max_len_s * sf)
                X = raw.get_data()  # (C, T_total)
                C, Ttot = X.shape
                if Ttot >= T: return X[:, :T]
                pad = np.zeros((C, T - Ttot), X.dtype); return np.concatenate([X, pad], 1)
            elif isinstance(raw, np.ndarray) and raw.ndim == 2:
                C, Ttot = raw.shape; T = int(max_len_s * target_sr)
                if Ttot >= T: return raw[:, :T]
                pad = np.zeros((C, T - Ttot), raw.dtype); return np.concatenate([raw, pad], 1)
    except Exception:
        pass
    rec = _to_dict(getattr(item, "record", None))
    for key in ["eeg","eeg_numpy","eeg_npy","signal","data"]:
        if key in rec:
            arr = rec[key]
            try:
                if isinstance(arr, str) and Path(arr).exists():
                    X = np.load(arr) if arr.endswith(".npy") else None
                elif isinstance(arr, np.ndarray):
                    X = arr
                else:
                    X = None
                if X is not None and X.ndim == 2:
                    C, Ttot = X.shape; T = int(max_len_s * target_sr)
                    if Ttot >= T: return X[:, :T]
                    pad = np.zeros((C, T - Ttot), X.dtype); return np.concatenate([X, pad], 1)
            except Exception:
                continue
    return None

# --------------------------
# 数据集（PyTorch）
# --------------------------
class HNBEegGraphDataset(Dataset):
    def __init__(self, ds, meta, idx_list, target_cols=("p_factor","internalizing","attention"),
                 target_sr=128, max_len_s=4.0, topk=8):
        self.ds = ds; self.meta = meta; self.idx_list = idx_list
        self.target_cols = [c.lower() for c in target_cols]
        self.target_sr = target_sr; self.max_len_s = max_len_s; self.topk = topk

    def __len__(self): return len(self.idx_list)

    def __getitem__(self, k: int):
        idx = self.idx_list[k]; item = self.ds.datasets[idx]
        X = fetch_eeg_item(item, self.target_sr, self.max_len_s)
        if X is None:
            C, T = 1, int(self.max_len_s*self.target_sr)
            X = np.zeros((C, T), np.float32)
        X = X.astype(np.float32)
        mu = X.mean(1, keepdims=True); std = X.std(1, keepdims=True) + 1e-6
        X = (X - mu) / std
        row, col = compute_corr_topk_edges(X, self.topk)
        A = edge_index_to_adj(row, col, X.shape[0], self_loop=True)

        row_meta = self.meta.loc[self.meta["idx"] == idx].iloc[0]
        y = np.array([float(row_meta.get(c, np.nan)) for c in self.target_cols], np.float32)

        return {
            "idx": idx,
            "signal": torch.tensor(X, dtype=torch.float32),   # (C, T)
            "adj":    torch.tensor(A, dtype=torch.float32),   # (C, C)
            "y":      torch.tensor(y, dtype=torch.float32)    # (3,)
        }

# --------------------------
# 模型：通道编码 + 纯 PyTorch GAT + 多任务头
# --------------------------
class ChannelEncoder1D(nn.Module):
    def __init__(self, in_len, hid=32, out_dim=64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1,16,9,padding=4), nn.ReLU(True), nn.MaxPool1d(2),
            nn.Conv1d(16,32,9,padding=4), nn.ReLU(True), nn.MaxPool1d(2),
            nn.Conv1d(32,hid,9,padding=4), nn.ReLU(True), nn.AdaptiveAvgPool1d(1)
        )
        self.proj = nn.Linear(hid, out_dim)
    def forward(self, signal: torch.Tensor):
        single = (signal.dim()==2)
        if single: signal = signal.unsqueeze(0)
        B,C,T = signal.shape
        x = signal.unsqueeze(2).reshape(B*C,1,T)
        x = self.conv(x).squeeze(-1)
        x = self.proj(x).view(B,C,-1)
        if single: x = x.squeeze(0)
        return x

class GATLayer(nn.Module):
    def __init__(self, in_dim, out_dim, heads=4, dropout=0.1, concat=True, negative_slope=0.2):
        super().__init__()
        self.out_dim=out_dim; self.heads=heads; self.concat=concat
        self.lin = nn.Linear(in_dim, out_dim*heads, bias=False)
        self.a_src = nn.Parameter(torch.empty(heads, out_dim))
        self.a_dst = nn.Parameter(torch.empty(heads, out_dim))
        self.drop = nn.Dropout(dropout)
        self.leaky = nn.LeakyReLU(negative_slope)
        nn.init.xavier_uniform_(self.lin.weight)
        nn.init.xavier_uniform_(self.a_src); nn.init.xavier_uniform_(self.a_dst)
    def forward(self, x, adj):
        single = (x.dim()==2)
        if single: x=x.unsqueeze(0); adj=adj.unsqueeze(0)
        B,N,F = x.shape; H=self.heads; D=self.out_dim
        Wh = self.lin(x).view(B,N,H,D)
        a_src = (Wh*self.a_src).sum(-1)  # (B,N,H)
        a_dst = (Wh*self.a_dst).sum(-1)  # (B,N,H)
        e = self.leaky(a_src.unsqueeze(2)+a_dst.unsqueeze(1)) # (B,N,N,H)
        mask = (adj>0).unsqueeze(-1)
        e = e.masked_fill(~mask, float('-inf'))
        alpha = self.drop(torch.softmax(e, dim=2))
        out = (alpha.unsqueeze(-1) * Wh.unsqueeze(1)).sum(2)  # (B,N,H,D)
        out = out.reshape(B,N,H*D) if self.concat else out.mean(2)
        if single: out = out.squeeze(0)
        return out

class GATRegressor(nn.Module):
    def __init__(self, in_len, node_dim=64, gat_hid=64, heads=4, gat_layers=2, out_dim=3):
        super().__init__()
        self.encoder = ChannelEncoder1D(in_len, out_dim=node_dim)
        self.gats = nn.ModuleList()
        in_ch = node_dim
        for _ in range(gat_layers):
            self.gats.append(GATLayer(in_ch, gat_hid, heads=heads, dropout=0.1, concat=True))
            in_ch = gat_hid*heads
        self.head = nn.Sequential(
            nn.Linear(in_ch,128), nn.ReLU(True), nn.Dropout(0.2),
            nn.Linear(128,out_dim)
        )
    def forward(self, signal, adj):
        h = self.encoder(signal)
        for gat in self.gats:
            h = F.elu(gat(h, adj))
        g = h.mean(1) if h.dim()==3 else h.mean(0, keepdim=True)
        return self.head(g)

# --------------------------
# 评价指标
# --------------------------
def metrics_reg(y_true, y_pred) -> Dict[str,float]:
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    def pr(a,b):
        a=a.ravel(); b=b.ravel()
        if a.std()<1e-8 or b.std()<1e-8: return 0.0
        return float(np.corrcoef(a,b)[0,1])
    out={}; maes=[]; rmses=[]; r2s=[]; prs=[]
    names=["p_factor","internalizing","attention"]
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
    out["MAE_macro"]=float(np.nanmean(maes))
    out["RMSE_macro"]=float(np.nanmean(rmses))
    out["R2_macro"]=float(np.nanmean(r2s))
    out["Pearson_macro"]=float(np.nanmean(prs))
    return out

def _shape_like_pred(y: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
    """
    将标签 y 的形状自适应为与 pred 一致（通常是 (B,3)，在此 B=1）。
    允许输入形状为 (3,), (1,3), (1,1,3) 等。
    """
    if y.dim() == 1:
        y = y.unsqueeze(0)              # (3,) -> (1,3)
    elif y.dim() == 3 and y.size(0) == 1:
        y = y.squeeze(0)                # (1,1,3) -> (1,3)
    # 最后再保底对齐
    if y.shape != pred.shape:
        y = y.reshape_as(pred)
    return y

def train_one_epoch(model, loader, optim, device):
    model.train(); total=0.0; n=0
    for b in loader:
        signal=b["signal"].to(device); adj=b["adj"].to(device)
        pred=model(signal,adj)                   # (1,3)
        y=_shape_like_pred(b["y"].to(device), pred)
        assert pred.shape == y.shape, f"pred {pred.shape} vs y {y.shape}"
        loss=F.mse_loss(pred,y)
        optim.zero_grad(); loss.backward(); optim.step()
        total+=float(loss.item()); n+=1
    return total/max(1,n)

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval(); ys=[]; ps=[]
    for b in loader:
        signal=b["signal"].to(device); adj=b["adj"].to(device)
        pred=model(signal,adj)                   # (1,3)
        y=_shape_like_pred(b["y"].to(device), pred)
        ys.append(y.cpu().numpy()); ps.append(pred.cpu().numpy())
    if not ys: return {}
    y_true=np.vstack(ys); y_pred=np.vstack(ps)
    return metrics_reg(y_true,y_pred)

# --------------------------
# 主流程
# --------------------------
def main():
    set_seed(42)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # === 自动导入并实例化数据集 ===
    EEGChallengeDataset = resolve_eeg_dataset_class()
    ds = EEGChallengeDataset(release="R5", cache_dir="./cache")

    # === 立刻验证：打印样本数、首样本 EEG shape 与标签（证明加载成功） ===
    n_items = len(ds.datasets)
    first_sig = fetch_eeg_item(ds.datasets[0], target_sr=128, max_len_s=4.0)
    first_desc = _to_dict(getattr(ds.datasets[0], "description", None))
    first_rec  = _to_dict(getattr(ds.datasets[0], "record", None))
    lbl = {k:_to_scalar(first_desc.get(k)) for k in ["p_factor","internalizing","attention"]}
    part = _to_dict(first_rec.get("participant_tsv"))
    for k in ["p_factor","internalizing","attention"]:
        if lbl.get(k) is None:
            lbl[k]=_to_scalar(part.get(k))
    print("=== DATASET CHECK ===")
    print(f"Total samples: {n_items}")
    print(f"First EEG shape: {None if first_sig is None else (first_sig.shape)}")
    print(f"First labels: p_factor={lbl.get('p_factor')}, internalizing={lbl.get('internalizing')}, attention={lbl.get('attention')}")
    print("=====================\n")

    # === 构建 meta 表并筛选 ===
    meta = build_meta(ds)
    target_cols = ["p_factor","internalizing","attention"]
    keep = np.any(meta[target_cols].notna().values, axis=1)
    meta = meta.loc[keep].reset_index(drop=True)

    if "subject" not in meta.columns:
        meta["subject"]=meta["idx"]
    meta["subject"]=meta["subject"].fillna(meta["idx"]).astype(str)

    from sklearn.model_selection import GroupKFold
    gkf=GroupKFold(n_splits=5)
    idx_all=meta["idx"].tolist(); groups=meta["subject"].tolist()

    results=[]; fold=0
    for tr_idx, te_idx in gkf.split(idx_all, groups=groups):
        fold+=1
        tr_ids=[idx_all[i] for i in tr_idx]; te_ids=[idx_all[i] for i in te_idx]
        train_set=HNBEegGraphDataset(ds,meta,tr_ids,target_cols=target_cols,target_sr=128,max_len_s=4.0,topk=8)
        test_set =HNBEegGraphDataset(ds,meta,te_ids ,target_cols=target_cols,target_sr=128,max_len_s=4.0,topk=8)
        train_loader=DataLoader(train_set,batch_size=1,shuffle=True,num_workers=0)
        test_loader =DataLoader(test_set ,batch_size=1,shuffle=False,num_workers=0)

        in_len=int(128*4.0)
        model=GATRegressor(in_len,node_dim=64,gat_hid=64,heads=4,gat_layers=2,out_dim=3).to(device)
        optim=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
        sched=torch.optim.lr_scheduler.ReduceLROnPlateau(optim, mode="min", factor=0.5, patience=3)

        best=float("inf"); best_metrics=None; patience=8; bad=0; max_epochs=30
        for ep in range(1,max_epochs+1):
            tl=train_one_epoch(model,train_loader,optim,device)
            vm=evaluate(model,test_loader,device)
            score=vm.get("MAE_macro",np.inf)

            sched.step(score)

            if score<best: best=score; best_metrics=vm; bad=0
            else:
                bad+=1
                if bad>=patience: break

            curr_lr = optim.param_groups[0]['lr']
            print(f"[Fold {fold:02d}][Epoch {ep:02d}] "
                  f"lr={curr_lr:.2e}  train_loss={tl:.4f}  "
                  f"val_MAE={vm.get('MAE_macro',np.nan):.4f}  "
                  f"val_RMSE={vm.get('RMSE_macro',np.nan):.4f}  "
                  f"val_R2={vm.get('R2_macro',np.nan):.4f}  "
                  f"val_Pearson={vm.get('Pearson_macro',np.nan):.4f}")

        print(f"[Fold {fold:02d}] best:", json.dumps(best_metrics, indent=2, ensure_ascii=False))
        results.append(best_metrics)

    keys=list(results[0].keys())
    mean={k: float(np.nanmean([r[k] for r in results])) for k in keys}
    print("\n==== 5-Fold Macro Averages ====")
    for k,v in mean.items():
        print(f"{k}: {v:.4f}")

if __name__=="__main__":
    main()
