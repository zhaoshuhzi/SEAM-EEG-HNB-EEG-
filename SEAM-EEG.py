# -*- coding: utf-8 -*-
"""
NeuroPrompt-EEG: HNB-EEG 多任务回归（p_factor, internalizing, attention）
模型：多尺度 EEG 编码器 + 跨任务文本适配器(CT-Adapter) + 语义锚点对齐(SAA) + 多尺度对齐(MSA)
指标：MAE, RMSE, R^2, Pearson r

依赖：
pip install numpy pandas scikit-learn torch mne tqdm
# 可选（强烈建议，用作冻结文本编码器）：
pip install transformers sentencepiece

环境变量（可选）：
LLM_MODEL_NAME="sentence-transformers/all-MiniLM-L6-v2"  # 或其它 HF 文本模型
"""

import os
import sys
import math
import json
import random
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
# 0) 文本与 LLM 编码器（冻结）
# =========================
class FrozenTextEncoder(nn.Module):
    """
    优先使用 HuggingFace 文本模型（冻结），返回：
    - token 级表示: (L, D)
    - 句向量: (D,)  为 token 平均
    回退：BiGRU 编码器（非 LLM，仅为可运行兜底）。
    """
    def __init__(self, device):
        super().__init__()
        self.device = device
        self.use_hf = False
        self.dim = 384  # 默认嵌入维（若加载到 HF 模型，会被覆盖）
        self.tokenizer = None
        self.hf_model = None

        model_name = os.environ.get("LLM_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
        try:
            from transformers import AutoTokenizer, AutoModel
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
            self.hf_model = AutoModel.from_pretrained(model_name, trust_remote_code=True)
            for p in self.hf_model.parameters():
                p.requires_grad = False
            self.hf_model.eval().to(device)
            # 探测输出维度
            test_ids = self.tokenizer("hello", return_tensors="pt").to(device)
            with torch.no_grad():
                out = self.hf_model(**test_ids).last_hidden_state  # (1,L,D)
            self.dim = int(out.size(-1))
            self.use_hf = True
            print(f"[TextEncoder] Using HF model: {model_name} (dim={self.dim})")
        except Exception as e:
            print(f"[TextEncoder] HF model not available -> fallback BiGRU ({e})")
            # 回退编码器（冻结）
            vocab_size = 128  # 简化：ASCII
            self.char_emb = nn.Embedding(vocab_size, self.dim)
            self.gru = nn.GRU(self.dim, self.dim // 2, num_layers=1,
                               bidirectional=True, batch_first=True)
            for p in self.parameters():
                p.requires_grad = False
            # 关键：将回退编码器移动到 device
            self.to(device)

    @torch.no_grad()
    def encode(self, texts: List[str]) -> Tuple[List[torch.Tensor], torch.Tensor]:
        """
        返回 (list_token_level, batch_sentence_level)
        list_token_level: 每条文本的 token 表示，list[ (Li, D) ]
        batch_sentence_level: (B, D)
        """
        if self.use_hf:
            toks = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True).to(self.device)
            out = self.hf_model(**toks).last_hidden_state  # (B,L,D)
            sent = out.mean(dim=1)  # (B,D)
            # 依据 attention_mask 取真实长度
            lens = toks["attention_mask"].sum(dim=1).tolist()
            token_list = [out[i, :lens[i]].detach() for i in range(out.size(0))]
            return token_list, sent.detach()
        else:
            # 回退：逐条处理
            token_list, sent_list = [], []
            for t in texts:
                t = (t or "")[:256]
                arr = [ord(ch) % 128 for ch in t] or [0]
                x = torch.tensor(arr, dtype=torch.long, device=self.device)[None, :]  # (1,L)
                emb = self.char_emb(x)  # (1,L,D)
                y, _ = self.gru(emb)    # (1,L,D)
                y = y.squeeze(0)        # (L,D)
                token_list.append(y.detach())
                sent_list.append(y.mean(dim=0).detach())
            sent = torch.stack(sent_list, dim=0)  # (B,D)
            return token_list, sent

# =========================
# 1) 自动解析并导入 EEGChallengeDataset
# =========================
def resolve_eeg_dataset_class():
    """
    返回 EEGChallengeDataset 类；优先：全局→ENV→常见包→扫描本地 .py
    """
    if "EEGChallengeDataset" in globals() and callable(globals()["EEGChallengeDataset"]):
        return globals()["EEGChallengeDataset"]
    import importlib, importlib.util, inspect

    tried = []
    spec = os.environ.get("EEG_DATASET_CLASS", "").strip()
    if spec:
        try:
            mod_path, cls_name = spec.split(":")
            mod = importlib.import_module(mod_path); cls = getattr(mod, cls_name)
            return cls
        except Exception as e:
            tried.append(f"ENV:{spec} -> {e}")

    modules = ["hnb_eeg","eeg_challenge","eegchallenge","eeg_hnb",
               "eeg_dataset","dataset","data","eeg","your_pkg"]
    classes = ["EEGChallengeDataset","HNBEEGDataset","HNB_EEG_Dataset"]
    for m in modules:
        try:
            mod = importlib.import_module(m)
            for cname in classes:
                if hasattr(mod, cname):
                    cls = getattr(mod, cname)
                    if inspect.isclass(cls): return cls
        except Exception as e:
            tried.append(f"import {m} -> {e}")

    root = Path.cwd()
    py_files = list(root.glob("*.py")) + list((root).glob("*/*.py"))
    for f in py_files:
        try:
            name = f"_auto_{abs(hash(f.as_posix()))}"
            spec = importlib.util.spec_from_file_location(name, f.as_posix())
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                sys.modules[name] = mod
                spec.loader.exec_module(mod)
                for cname in classes:
                    if hasattr(mod, cname):
                        return getattr(mod, cname)
        except Exception as e:
            tried.append(f"load {f} -> {e}")

    msg = "未能自动导入 EEGChallengeDataset。尝试过：\n- " + "\n- ".join(tried[:20])
    raise ImportError(msg)

# 可选：MNE
try:
    import mne
except Exception:
    mne = None

# --------------------------
# 2) 通用工具 & 数据预处理
# --------------------------
def set_seed(seed: int = 42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def _to_scalar(v):
    if hasattr(v,"item") and not isinstance(v,(str,bytes)):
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

def build_meta(ds) -> pd.DataFrame:
    rows = []
    for i, item in enumerate(ds.datasets):
        desc = _to_dict(getattr(item,"description",None))
        rec  = _to_dict(getattr(item,"record",None))
        subj = _to_scalar(desc.get("subject")) or _to_scalar(desc.get("participant_id"))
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
        raw = getattr(item,"raw",None)
        if raw is not None:
            if mne is not None and isinstance(raw, mne.io.BaseRaw):
                raw = raw.copy().load_data()
                sf = float(raw.info.get("sfreq", target_sr))
                if abs(sf-target_sr) > 1e-6:
                    raw.resample(target_sr); sf = target_sr
                T = int(max_len_s * sf)
                X = raw.get_data()
                C, Ttot = X.shape
                if Ttot >= T: return X[:, :T]
                pad = np.zeros((C, T-Ttot), X.dtype); return np.concatenate([X,pad],1)
            elif isinstance(raw, np.ndarray) and raw.ndim==2:
                C, Ttot = raw.shape; T = int(max_len_s*target_sr)
                if Ttot >= T: return raw[:, :T]
                pad = np.zeros((C, T-Ttot), raw.dtype); return np.concatenate([raw,pad],1)
    except Exception:
        pass
    rec = _to_dict(getattr(item,"record",None))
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
                if X is not None and X.ndim==2:
                    C, Ttot = X.shape; T = int(max_len_s*target_sr)
                    if Ttot >= T: return X[:, :T]
                    pad = np.zeros((C, T-Ttot), X.dtype); return np.concatenate([X,pad],1)
            except Exception:
                continue
    return None

# ---- 简易脑区分组（若无通道名，则均匀分组） ----
DEFAULT_REGIONS = ["frontal","central","parietal","temporal","occipital"]
def region_groups(C:int, ch_names:Optional[List[str]]=None) -> Dict[str, List[int]]:
    groups = {r: [] for r in DEFAULT_REGIONS}
    if ch_names and len(ch_names)==C:
        for i, name in enumerate(ch_names):
            up = str(name).upper()
            if up.startswith(("FP","F")): groups["frontal"].append(i)
            elif up.startswith(("C","FC")): groups["central"].append(i)
            elif up.startswith(("P","CP")): groups["parietal"].append(i)
            elif up.startswith(("T","FT","TP")): groups["temporal"].append(i)
            elif up.startswith(("O")): groups["occipital"].append(i)
            else:
                groups["central"].append(i)
    else:
        k = len(DEFAULT_REGIONS)
        for i in range(C):
            groups[DEFAULT_REGIONS[i % k]].append(i)
    groups = {k:v for k,v in groups.items() if len(v)>0}
    return groups

# --------------------------
# 3) 数据集（含任务文本）
# --------------------------
class HNBEegLLMDataset(Dataset):
    def __init__(self, ds, meta: pd.DataFrame, idx_list: List[int],
                 target_cols=("p_factor","internalizing","attention"),
                 target_sr=128, max_len_s=4.0):
        self.ds = ds
        self.meta = meta
        self.idx_list = idx_list
        self.target_cols = [c.lower() for c in target_cols]
        self.target_sr = target_sr
        self.max_len_s = max_len_s

    def __len__(self): return len(self.idx_list)

    def __getitem__(self, k: int):
        idx = self.idx_list[k]
        item = self.ds.datasets[idx]
        X = fetch_eeg_item(item, self.target_sr, self.max_len_s)
        if X is None:
            C, T = 1, int(self.max_len_s*self.target_sr)
            X = np.zeros((C, T), np.float32)
        X = X.astype(np.float32)
        mu = X.mean(1, keepdims=True); std = X.std(1, keepdims=True)+1e-6
        X = (X - mu) / std  # (C,T)

        row_meta = self.meta.loc[self.meta["idx"]==idx].iloc[0]
        y = np.array([float(row_meta.get(c, np.nan)) for c in self.target_cols], np.float32)

        desc = _to_dict(getattr(item,"description",None))
        task = str(desc.get("task") or row_meta.get("task") or "unknown task")
        task_text = f"EEG task: {task}. Predict psychological scores: p_factor, internalizing, attention."

        rec  = _to_dict(getattr(item,"record",None))
        ch_names = rec.get("channel_names", None)

        return {
            "idx": idx,
            "signal": torch.tensor(X, dtype=torch.float32),     # (C,T)
            "y": torch.tensor(y, dtype=torch.float32),          # (3,)
            "task_text": task_text,
            "ch_names": ch_names
        }

# --------------------------
# 4) 多尺度 EEG 编码器（MSA）
# --------------------------
class MultiScaleEEGEncoder(nn.Module):
    """
    - 多分支：不同 kernel / dilation，对应不同“频段/时间尺度”感受野
    - 通道级编码 -> (C, D)
    """
    def __init__(self, in_len: int, out_dim: int = 128):
        super().__init__()
        # 三个尺度分支：近似高/中/低频
        self.branch_hi = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=7, padding=3),
            nn.ReLU(True), nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=7, padding=3, dilation=1),
            nn.ReLU(True), nn.AdaptiveAvgPool1d(1)
        )
        self.branch_mid = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=17, padding=8, dilation=1),
            nn.ReLU(True), nn.MaxPool1d(4),
            nn.Conv1d(16, 32, kernel_size=17, padding=16, dilation=2),
            nn.ReLU(True), nn.AdaptiveAvgPool1d(1)
        )
        self.branch_low = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=33, padding=32, dilation=2),
            nn.ReLU(True), nn.MaxPool1d(8),
            nn.Conv1d(16, 32, kernel_size=33, padding=48, dilation=3),
            nn.ReLU(True), nn.AdaptiveAvgPool1d(1)
        )
        self.proj = nn.Linear(32*3, out_dim)

    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        """
        signal: (C,T) or (B,C,T)  -> return (C,D) or (B,C,D)
        """
        single = (signal.dim()==2)
        if single: signal = signal.unsqueeze(0)
        B,C,T = signal.shape
        x = signal.unsqueeze(2)             # (B,C,1,T)
        x = x.reshape(B*C,1,T)              # (B*C,1,T)

        h1 = self.branch_hi(x).squeeze(-1)   # (B*C,32)
        h2 = self.branch_mid(x).squeeze(-1)  # (B*C,32)
        h3 = self.branch_low(x).squeeze(-1)  # (B*C,32)

        h = torch.cat([h1,h2,h3], dim=1)     # (B*C,96)
        h = self.proj(h)                     # (B*C,D)
        h = h.view(B,C,-1)                   # (B,C,D)
        if single: h = h.squeeze(0)          # (C,D)
        return h

# --------------------------
# 5) 跨任务适配器（CT-Adapter）+ 预测头
# --------------------------
class CrossTaskAdapter(nn.Module):
    """
    EEG tokens 通过跨注意力从“任务文本 tokens / 语义锚点 token”中摄取条件信息。
    - eeg_tokens: (N, Deeg)
    - text_tokens: (Lt, Dtxt)  -> 先线性投影到 Deeg，再做跨注意力
    """
    def __init__(self, eeg_dim: int, text_dim: int, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.text_proj = nn.Linear(text_dim, eeg_dim, bias=False)  # 文本维度 -> EEG 维
        self.attn = nn.MultiheadAttention(embed_dim=eeg_dim, num_heads=heads, dropout=dropout, batch_first=True)
        self.gate = nn.Parameter(torch.tensor(0.5))  # 融合门控 α

        self.ffn = nn.Sequential(
            nn.Linear(eeg_dim, eeg_dim*2), nn.ReLU(True),
            nn.Dropout(dropout), nn.Linear(eeg_dim*2, eeg_dim)
        )
        self.norm1 = nn.LayerNorm(eeg_dim)
        self.norm2 = nn.LayerNorm(eeg_dim)

    def forward(self, eeg_tokens: torch.Tensor, text_tokens: torch.Tensor) -> torch.Tensor:
        """
        eeg_tokens: (N, Deeg) 或 (1,N,Deeg)
        text_tokens: (Lt, Dtxt) 或 (1,Lt,Dtxt)
        返回: (N, Deeg)
        """
        # 统一去掉多余 batch 维
        if eeg_tokens.dim() == 3 and eeg_tokens.size(0) == 1:
            eeg_tokens = eeg_tokens.squeeze(0)
        if text_tokens.dim() == 3 and text_tokens.size(0) == 1:
            text_tokens = text_tokens.squeeze(0)

        # 文本投影到 EEG 维度
        text_tokens = self.text_proj(text_tokens)  # (Lt, Deeg)

        # 自注意
        q = k = v = eeg_tokens.unsqueeze(0)      # (1,N,Deeg)
        self_attn, _ = self.attn(q, k, v, need_weights=False)

        # 跨注意（以文本为 K/V）
        cross_q = eeg_tokens.unsqueeze(0)         # (1,N,Deeg)
        cross_k = text_tokens.unsqueeze(0)        # (1,Lt,Deeg)
        cross_v = text_tokens.unsqueeze(0)        # (1,Lt,Deeg)
        cross_attn, _ = self.attn(cross_q, cross_k, cross_v, need_weights=False)

        h = self.gate * cross_attn + (1 - self.gate) * self_attn
        h = self.norm1(h + eeg_tokens.unsqueeze(0))
        h2 = self.ffn(h)
        out = self.norm2(h + h2).squeeze(0)       # (N,Deeg)
        return out

class NeuroPromptEEG(nn.Module):
    """
    NeuroPrompt-EEG 主模型：
    - 多尺度 EEG 编码器 -> 通道级 tokens
    - 脑区聚合（region mean）-> 区域 tokens + 全局 token
    - 冻结文本编码器得到：任务文本 tokens + 语义锚点 tokens
    - CT-Adapter 融合   -> 图级表示
    - 预测头：3 维回归
    - 语义锚点一致性：把预测前的3个子投影与锚点相似度拟合到归一化标签（0~1）
    """
    def __init__(self, text_encoder: FrozenTextEncoder,
                 eeg_dim: int = 128, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.txt = text_encoder
        self.eeg_dim = eeg_dim
        self.encoder = MultiScaleEEGEncoder(in_len=128*4, out_dim=eeg_dim)
        self.adapter = CrossTaskAdapter(eeg_dim=eeg_dim, text_dim=self.txt.dim, heads=heads, dropout=dropout)

        self.pred_head = nn.Sequential(
            nn.Linear(eeg_dim, 128), nn.ReLU(True), nn.Dropout(0.2),
            nn.Linear(128, 3)
        )
        self.anchor_proj = nn.ModuleList([
            nn.Sequential(nn.Linear(eeg_dim, 128), nn.ReLU(True), nn.Linear(128, self.txt.dim))
            for _ in range(3)
        ])

        self.anchor_texts = {
            "p_factor": [
                "global dysfunction in frontal and parietal networks",
                "abnormal theta in frontal lobe, widespread imbalance",
                "reduced integration across brain regions"
            ],
            "internalizing": [
                "frontal alpha asymmetry related to internalizing symptoms",
                "limbic and frontal beta alterations",
                "enhanced theta in temporal and frontal regions"
            ],
            "attention": [
                "increased frontal beta power and fronto-parietal coupling",
                "reduced parietal alpha linked to attention deficits",
                "frontal midline theta associated with sustained attention"
            ]
        }
        self.anchor_cache_tokens = None  # 训练时一次性编码

    def encode_anchors(self) -> Dict[str, torch.Tensor]:
        if self.anchor_cache_tokens is not None:
            return self.anchor_cache_tokens
        all_txt = []
        keys = []
        for k, lst in self.anchor_texts.items():
            for s in lst:
                all_txt.append(s); keys.append(k)
        token_list, sent = self.txt.encode(all_txt)  # tokens: list[(L,D)], sent:(B,D)
        A = {"p_factor": [], "internalizing": [], "attention": []}
        for (k, tok) in zip(keys, token_list):
            A[k].append(tok.mean(dim=0))  # (D,)
        for k in list(A.keys()):
            if len(A[k])>0:
                A[k] = torch.stack(A[k], dim=0).mean(dim=0)  # (D,)
            else:
                A[k] = torch.zeros(self.txt.dim, device=sent.device)
        self.anchor_cache_tokens = A
        return A

    def forward(self, signal: torch.Tensor, task_text: str, ch_names: Optional[List[str]] = None):
        device = signal.device
        # 1) 通道级 tokens（多尺度）
        tok_c = self.encoder(signal)             # (C, D) 或 (1,C,D)
        if tok_c.dim() == 3 and tok_c.size(0) == 1:
            tok_c = tok_c.squeeze(0)            # -> (C, D)

        # 2) 区域聚合 -> 区域 token + 全局 token
        C = tok_c.size(0)
        groups = region_groups(C, ch_names)
        region_tokens = []
        for r, idxs in groups.items():
            idx = torch.tensor(idxs, device=device, dtype=torch.long)
            region_tokens.append(tok_c.index_select(0, idx).mean(dim=0))
        region_tokens = torch.stack(region_tokens, dim=0) if len(region_tokens)>0 else tok_c.mean(dim=0, keepdim=True)
        global_tok = tok_c.mean(dim=0, keepdim=True)  # (1,D)

        eeg_tokens = torch.cat([tok_c, region_tokens, global_tok], dim=0)  # (N_eeg, D)

        # 3) 文本 tokens（任务指令 + 语义锚点）
        tok_list, sent_vec = self.txt.encode([task_text])
        task_tokens = tok_list[0]  # (Lt, Dtxt)
        anchors = self.encode_anchors()
        anchor_stack = torch.stack([anchors["p_factor"], anchors["internalizing"], anchors["attention"]], dim=0)  # (3,Dtxt)

        text_tokens = torch.cat([task_tokens, anchor_stack], dim=0)  # (Lt+3, Dtxt)

        # 4) CT-Adapter 融合（内部会将 text_tokens 投影到 eeg_dim）
        fused = self.adapter(eeg_tokens, text_tokens)  # (N,D)
        graph_vec = fused.mean(dim=0, keepdim=True)    # (1,D)

        # 5) 预测
        pred = self.pred_head(graph_vec)               # (1,3)

        # 6) 锚点对齐：将 graph_vec 映射到 3 个子空间，与各任务锚点对齐
        anchor_pred = []
        for j in range(3):
            anchor_pred.append(self.anchor_proj[j](graph_vec))  # (1,dim_txt)
        anchor_pred = torch.cat(anchor_pred, dim=0)             # (3,dim_txt)
        return pred.squeeze(0), anchor_pred, anchor_stack       # (3,), (3,Dtxt), (3,Dtxt)

# --------------------------
# 6) 训练与评估
# --------------------------
def metrics_reg(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str,float]:
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    def pr(a,b):
        a=a.ravel(); b=b.ravel()
        if np.std(a)<1e-8 or np.std(b)<1e-8: return 0.0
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

def pearson_macro_loss(y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
    # 1 - 平均 Pearson
    eps = 1e-8
    y_true = y_true - y_true.mean(dim=0, keepdim=True)
    y_pred = y_pred - y_pred.mean(dim=0, keepdim=True)
    num = (y_true * y_pred).sum(dim=0)
    den = torch.sqrt((y_true**2).sum(dim=0)+eps) * torch.sqrt((y_pred**2).sum(dim=0)+eps)
    r = num / (den + eps)
    return 1.0 - r.mean()

class LabelNormalizer:
    """将每折训练集的标签缩放到 [0,1]，用于锚点一致性损失"""
    def __init__(self, mins: np.ndarray, maxs: np.ndarray):
        self.mins = mins; self.maxs = maxs
    def __call__(self, y: torch.Tensor) -> torch.Tensor:
        y0 = (y - torch.tensor(self.mins, device=y.device)) / (torch.tensor(self.maxs-self.mins+1e-6, device=y.device))
        return torch.clamp(y0, 0.0, 1.0)

def train_one_epoch(model, loader, optim, device, normer, lambda_p=0.1, lambda_a=0.1):
    model.train(); total=0.0; n=0
    for b in loader:
        sig = b["signal"].to(device)            # (1,C,T) 或 (C,T)
        y   = b["y"].to(device)                 # (1,3) —— 不再额外 unsqueeze
        task_text = b["task_text"][0]
        ch_names = b["ch_names"][0] if isinstance(b["ch_names"], list) else b["ch_names"]

        pred, a_pred, a_true = model(sig, task_text, ch_names)  # pred:(3,)
        pred = pred.unsqueeze(0)  # (1,3) 与 y 对齐

        # 回归主损失
        loss_main = F.mse_loss(pred, y)
        # Pearson 宏损失
        loss_p = pearson_macro_loss(y, pred)
        # 语义锚点一致性：cosine(a_pred_j, a_true_j) 与 归一化 y_j 一致
        y_norm = normer(y.squeeze(0))  # (3,)
        cos = F.cosine_similarity(a_pred, a_true, dim=1)  # (3,)
        loss_anchor = F.mse_loss(torch.sigmoid(cos), y_norm)

        loss = loss_main + lambda_p*loss_p + lambda_a*loss_anchor

        optim.zero_grad()
        loss.backward()
        optim.step()

        total += float(loss.item()); n += 1
    return total/max(1,n)

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval(); ys=[]; ps=[]
    for b in loader:
        sig = b["signal"].to(device)
        y   = b["y"].cpu().numpy()             # (1,3) —— 不再 [None, :]
        task_text = b["task_text"][0]
        ch_names = b["ch_names"][0] if isinstance(b["ch_names"], list) else b["ch_names"]
        pred, _, _ = model(sig, task_text, ch_names)
        pred = pred.detach().cpu().numpy()[None,:]   # (1,3)
        ys.append(y); ps.append(pred)
    if not ys: return {}
    y_true=np.vstack(ys)   # (N,3)
    y_pred=np.vstack(ps)   # (N,3)
    return metrics_reg(y_true, y_pred)

# --------------------------
# 7) 主流程
# --------------------------
def main():
    set_seed(42)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # === 加载数据集 & 快速验证 ===
    EEGChallengeDataset = resolve_eeg_dataset_class()
    ds = EEGChallengeDataset(release="R5", cache_dir="./cache")

    n_items = len(ds.datasets)
    first_sig = fetch_eeg_item(ds.datasets[0], target_sr=128, max_len_s=4.0)
    first_desc = _to_dict(getattr(ds.datasets[0], "description", None))
    first_rec  = _to_dict(getattr(ds.datasets[0], "record", None))
    lbl = {k:_to_scalar(first_desc.get(k)) for k in ["p_factor","internalizing","attention"]}
    part = _to_dict(first_rec.get("participant_tsv"))
    for k in ["p_factor","internalizing","attention"]:
        if lbl.get(k) is None: lbl[k]=_to_scalar(part.get(k))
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

    # === K 折（按 subject 分组） ===
    from sklearn.model_selection import GroupKFold
    gkf=GroupKFold(n_splits=5)
    idx_all=meta["idx"].tolist(); groups=meta["subject"].tolist()

    # 冻结文本编码器
    txt_enc = FrozenTextEncoder(device)

    results=[]; fold=0
    for tr_idx, te_idx in gkf.split(idx_all, groups=groups):
        fold+=1
        tr_ids=[idx_all[i] for i in tr_idx]; te_ids=[idx_all[i] for i in te_idx]

        train_set = HNBEegLLMDataset(ds, meta, tr_ids, target_cols=target_cols, target_sr=128, max_len_s=4.0)
        test_set  = HNBEegLLMDataset(ds, meta, te_ids,  target_cols=target_cols, target_sr=128, max_len_s=4.0)

        train_loader=DataLoader(train_set,batch_size=1,shuffle=True,num_workers=0)
        test_loader =DataLoader(test_set ,batch_size=1,shuffle=False,num_workers=0)

        # 计算该折训练集标签的 min/max 供锚点归一化
        y_train = []
        for b in train_loader:
            y_train.append(b["y"].cpu().numpy())  # (1,3)
        y_train = np.vstack(y_train)              # (N,3)
        mins = np.nanmin(y_train, axis=0); maxs = np.nanmax(y_train, axis=0)
        normer = LabelNormalizer(mins, maxs)

        model = NeuroPromptEEG(txt_enc, eeg_dim=128, heads=4, dropout=0.1).to(device)
        optim = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optim, mode="min", factor=0.5, patience=3)

        best=float("inf"); best_metrics=None; patience=8; bad=0; max_epochs=30
        for ep in range(1, max_epochs+1):
            tl = train_one_epoch(model, train_loader, optim, device, normer, lambda_p=0.1, lambda_a=0.1)
            vm = evaluate(model, test_loader, device)
            score = vm.get("MAE_macro", np.inf)
            scheduler.step(score)

            if score < best: best=score; best_metrics=vm; bad=0
            else:
                bad+=1
                if bad>=patience: break

            print(f"[Fold {fold:02d}][Epoch {ep:02d}] "
                  f"train_loss={tl:.4f}  "
                  f"val_MAE={vm.get('MAE_macro',np.nan):.4f}  "
                  f"val_RMSE={vm.get('RMSE_macro',np.nan):.4f}  "
                  f"val_R2={vm.get('R2_macro',np.nan):.4f}  "
                  f"val_Pearson={vm.get('Pearson_macro',np.nan):.4f}")

        print(f"[Fold {fold:02d}] best:", json.dumps(best_metrics, indent=2, ensure_ascii=False))
        results.append(best_metrics)

    keys=list(results[0].keys())
    mean={k: float(np.nanmean([r[k] for r in results])) for k in keys}
    print("\n==== 5-Fold Macro Averages (NeuroPrompt-EEG) ====")
    for k,v in mean.items():
        print(f"{k}: {v:.4f}")

if __name__=="__main__":
    main()
