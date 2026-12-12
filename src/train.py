"""Training of task-specific heads on cached frozen-encoder features.

Model selection (early stopping, hyper-parameters, decision threshold) uses the
validation split only. The test split is touched exclusively by ``evaluate.py``.
"""
from __future__ import annotations

import copy
import math
import random
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .fusion_model import FocalLoss, ModelConfig, RobocallScamClassifier


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@dataclass
class TrainConfig:
    lr: float = 1e-3
    weight_decay: float = 1e-2
    batch_size: int = 32
    max_epochs: int = 60
    patience: int = 10
    warmup_frac: float = 0.1
    imbalance: str = "weighted_ce"   # weighted_ce | sampler | focal | none
    focal_gamma: float = 2.0
    select_metric: str = "roc_auc"    # validation metric for early stopping
    seed: int = 0
    model: ModelConfig = field(default_factory=ModelConfig)


# ---------------------------------------------------------------------------
class FeatureDataset(Dataset):
    """Holds per-recording variable-length feature sets in memory."""

    def __init__(self, idx, audio, text, meta, y):
        self.idx = np.asarray(idx)
        self.audio, self.text, self.meta, self.y = audio, text, meta, y

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        i = self.idx[k]
        return i, self.audio[i] if self.audio is not None else None, \
            self.text[i] if self.text is not None else None, \
            self.meta[i] if self.meta is not None else None, int(self.y[i])


def collate(batch):
    ids, A, T, M, Y = zip(*batch)
    out = {"index": torch.tensor(ids), "y": torch.tensor(Y)}
    if A[0] is not None:
        W = max(a.shape[0] for a in A)
        L, H = A[0].shape[1:]
        x = torch.zeros(len(A), W, L, H)
        m = torch.zeros(len(A), W, dtype=torch.bool)
        for j, a in enumerate(A):
            x[j, : a.shape[0]] = torch.from_numpy(a.astype(np.float32))
            m[j, : a.shape[0]] = True
        out["audio"], out["audio_mask"] = x, m
    if T[0] is not None:
        C = max(t.shape[0] for t in T)
        x = torch.zeros(len(T), C, T[0].shape[1])
        m = torch.zeros(len(T), C, dtype=torch.bool)
        for j, t in enumerate(T):
            x[j, : t.shape[0]] = torch.from_numpy(t.astype(np.float32))
            m[j, : t.shape[0]] = True
        out["text"], out["text_mask"] = x, m
    if M[0] is not None:
        out["meta"] = torch.from_numpy(np.stack(M).astype(np.float32))
    return out


def _to(batch, device):
    return {k: v.to(device) for k, v in batch.items()}


@torch.no_grad()
def predict(model, loader, device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    idx, prob, ys = [], [], []
    for b in loader:
        b = _to(b, device)
        p = torch.softmax(model(b)["logits"], -1)[:, 1]
        idx.append(b["index"].cpu().numpy()); prob.append(p.cpu().numpy()); ys.append(b["y"].cpu().numpy())
    return np.concatenate(idx), np.concatenate(prob), np.concatenate(ys)


def best_threshold(y, p, metric: str = "macro_f1") -> float:
    """Threshold maximising macro-F1 on *validation* predictions."""
    grid = np.unique(np.concatenate([np.linspace(0.05, 0.95, 91), p]))
    scores = [f1_score(y, (p >= t).astype(int), average="macro", zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def val_score(y, p, metric):
    if metric == "roc_auc":
        return roc_auc_score(y, p)
    if metric == "pr_auc":
        return average_precision_score(y, p)
    raise ValueError(metric)


# ---------------------------------------------------------------------------
def train_model(cfg: TrainConfig, data: dict, train_idx, val_idx, device: str = "cuda",
                verbose: bool = False) -> dict:
    set_seed(cfg.seed)
    y = data["y"]
    mods = cfg.model.modalities
    audio = data["audio"] if "audio" in mods else None
    text = data["text"] if "text" in mods else None
    meta = data["meta"] if "meta" in mods else None
    ds_tr = FeatureDataset(train_idx, audio, text, meta, y)
    ds_va = FeatureDataset(val_idx, audio, text, meta, y)

    ytr = y[train_idx]
    counts = np.bincount(ytr, minlength=2)
    cls_w = torch.tensor(len(ytr) / (2 * counts), dtype=torch.float32)

    g = torch.Generator().manual_seed(cfg.seed)
    if cfg.imbalance == "sampler":
        sw = cls_w.numpy()[ytr]
        sampler = WeightedRandomSampler(torch.tensor(sw, dtype=torch.double), len(ytr), replacement=True, generator=g)
        dl_tr = DataLoader(ds_tr, cfg.batch_size, sampler=sampler, collate_fn=collate)
    else:
        dl_tr = DataLoader(ds_tr, cfg.batch_size, shuffle=True, collate_fn=collate, generator=g)
    dl_va = DataLoader(ds_va, 64, shuffle=False, collate_fn=collate)

    if cfg.imbalance == "weighted_ce":
        crit = nn.CrossEntropyLoss(weight=cls_w.to(device))
    elif cfg.imbalance == "focal":
        crit = FocalLoss(cfg.focal_gamma, weight=cls_w.to(device))
    else:  # sampler or none
        crit = nn.CrossEntropyLoss()

    model = RobocallScamClassifier(cfg.model).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    total = cfg.max_epochs * math.ceil(len(ds_tr) / cfg.batch_size)
    warm = max(1, int(cfg.warmup_frac * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))

    best = {"score": -np.inf}
    history = []
    bad = 0
    t0 = time.time()
    for ep in range(cfg.max_epochs):
        model.train()
        tot = 0.0
        for b in dl_tr:
            b = _to(b, device)
            loss = crit(model(b)["logits"], b["y"])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tot += loss.item() * len(b["y"])
        _, pv, yv = predict(model, dl_va, device)
        s = val_score(yv, pv, cfg.select_metric)
        history.append({"epoch": ep, "train_loss": tot / len(ds_tr), f"val_{cfg.select_metric}": s})
        if verbose:
            print(history[-1])
        if s > best["score"] + 1e-4:
            best = {"score": s, "epoch": ep, "state": copy.deepcopy(model.state_dict())}
            bad = 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best["state"])
    iv, pv, yv = predict(model, dl_va, device)
    thr = best_threshold(yv, pv)
    return {"model": model, "val_score": best["score"], "best_epoch": best["epoch"],
            "threshold": thr, "val_idx": iv, "val_prob": pv, "val_y": yv,
            "history": history, "train_time_s": time.time() - t0,
            "config": asdict(cfg)}


def make_loader(data: dict, idx, modalities) -> DataLoader:
    ds = FeatureDataset(idx, data["audio"] if "audio" in modalities else None,
                        data["text"] if "text" in modalities else None,
                        data["meta"] if "meta" in modalities else None, data["y"])
    return DataLoader(ds, 64, shuffle=False, collate_fn=collate)
