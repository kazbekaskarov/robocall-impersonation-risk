"""Task-specific heads on top of frozen speech / language encoders.

Architecture (see results/figures/fig1_architecture.*):

  audio windows [W, L_a, 768] --ScalarMix(layers)--> [W, 768] --proj--> [W, d]
                                   --AttentivePool(windows)--> a in R^d
  text chunks   [C, 768] --proj--> [C, d] --AttentivePool(chunks)--> t in R^d
  metadata      [M]      --MLP-->  m in R^d          (optional)

  fusion in {concat, gated, xattn}  ->  MLP  ->  logits

* ScalarMix: softmax-normalised learnable weights over the encoder's hidden layers.
* AttentivePool: gated attention multiple-instance pooling (Ilse et al., 2018); it turns
  segment-level representations into one recording-level representation, so the model
  is trained and evaluated per recording, never per segment.
* concat: [a; t; m] -> MLP.
* gated: per-dimension sigmoid gate z = s(W[a;t]) mixes the modalities,
  h = z*a + (1-z)*t, then [h; |a-t|; a*t (; m)] -> MLP. The gate can learn to fall back
  to the more reliable modality per dimension.
* xattn: window tokens and chunk tokens (with modality embeddings) plus a learned [CLS]
  token pass through a small Transformer encoder, so every audio window can attend to
  every transcript chunk and vice versa; the [CLS] output feeds the classifier.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    modalities: tuple[str, ...] = ("audio", "text")  # any subset of audio,text,meta
    fusion: str = "gated"                             # concat | gated | xattn
    audio_dim: int = 768
    audio_layers: int = 13
    text_dim: int = 768
    meta_dim: int = 0
    hidden: int = 256
    dropout: float = 0.3
    n_fusion_layers: int = 1
    n_classes: int = 2
    modality_dropout: float = 0.0   # prob. of zeroing a whole modality during training
    pool: str = "attn"              # attn | mean   (segment -> recording aggregation)
    layer_mix: str = "scalar"       # scalar | last (how encoder layers are combined)


class ScalarMix(nn.Module):
    def __init__(self, n_layers: int):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(n_layers))
        self.gamma = nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B, W, L, H] -> [B, W, H]
        return self.gamma * torch.einsum("bwlh,l->bwh", x, F.softmax(self.w, 0))


class LastLayer(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, :, -1]


class MeanPool(nn.Module):
    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        w = mask.float() / mask.float().sum(1, keepdim=True).clamp(min=1)
        return torch.einsum("bn,bnd->bd", w, x), w


class AttentivePool(nn.Module):
    """Gated attention pooling over a masked set of instances."""

    def __init__(self, d: int, hidden: int = 128):
        super().__init__()
        self.v = nn.Linear(d, hidden)
        self.u = nn.Linear(d, hidden)
        self.w = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor):  # x [B,N,d], mask [B,N] bool
        s = self.w(torch.tanh(self.v(x)) * torch.sigmoid(self.u(x))).squeeze(-1)
        s = s.masked_fill(~mask, float("-inf"))
        a = torch.softmax(s, dim=1)
        return torch.einsum("bn,bnd->bd", a, x), a


def _proj(din: int, d: int, p: float) -> nn.Sequential:
    return nn.Sequential(nn.LayerNorm(din), nn.Dropout(p), nn.Linear(din, d), nn.GELU(), nn.LayerNorm(d))


def _mlp(din: int, d: int, n_layers: int, p: float, n_out: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    for _ in range(n_layers):
        layers += [nn.Linear(din, d), nn.GELU(), nn.Dropout(p)]
        din = d
    layers.append(nn.Linear(din, n_out))
    return nn.Sequential(*layers)


class RobocallScamClassifier(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        d, p = cfg.hidden, cfg.dropout
        self.use_a = "audio" in cfg.modalities
        self.use_t = "text" in cfg.modalities
        self.use_m = "meta" in cfg.modalities and cfg.meta_dim > 0
        if self.use_a:
            self.mix = ScalarMix(cfg.audio_layers) if cfg.layer_mix == "scalar" else LastLayer()
            self.a_proj = _proj(cfg.audio_dim, d, p)
            self.a_pool = AttentivePool(d) if cfg.pool == "attn" else MeanPool()
        if self.use_t:
            self.t_proj = _proj(cfg.text_dim, d, p)
            self.t_pool = AttentivePool(d) if cfg.pool == "attn" else MeanPool()
        if self.use_m:
            self.m_proj = nn.Sequential(nn.Linear(cfg.meta_dim, d), nn.GELU(), nn.Dropout(p))

        n_mod = self.use_a + self.use_t + self.use_m
        fusion = cfg.fusion if (self.use_a and self.use_t) else "concat"
        self.fusion = fusion
        if fusion == "concat":
            self.head = _mlp(n_mod * d, d, cfg.n_fusion_layers, p, cfg.n_classes)
        elif fusion == "gated":
            self.gate = nn.Linear(2 * d, d)
            self.head = _mlp(3 * d + (d if self.use_m else 0), d, cfg.n_fusion_layers, p, cfg.n_classes)
        elif fusion == "xattn":
            self.cls = nn.Parameter(torch.zeros(1, 1, d))
            self.mod_emb = nn.Parameter(torch.zeros(3, d))
            nn.init.normal_(self.cls, std=0.02)
            nn.init.normal_(self.mod_emb, std=0.02)
            enc = nn.TransformerEncoderLayer(d, nhead=4, dim_feedforward=2 * d, dropout=p,
                                             batch_first=True, norm_first=True)
            self.xenc = nn.TransformerEncoder(enc, num_layers=cfg.n_fusion_layers)
            self.head = nn.Sequential(nn.LayerNorm(d), nn.Dropout(p), nn.Linear(d, cfg.n_classes))
        else:
            raise ValueError(fusion)

    # ------------------------------------------------------------------
    def encode(self, batch: dict):
        out = {}
        if self.use_a:
            x = self.a_proj(self.mix(batch["audio"]))
            out["a_tokens"], out["a_mask"] = x, batch["audio_mask"]
            out["a"], out["a_attn"] = self.a_pool(x, batch["audio_mask"])
        if self.use_t:
            x = self.t_proj(batch["text"])
            out["t_tokens"], out["t_mask"] = x, batch["text_mask"]
            out["t"], out["t_attn"] = self.t_pool(x, batch["text_mask"])
        if self.use_m:
            out["m"] = self.m_proj(batch["meta"])
        return out

    def _modality_dropout(self, e: dict):
        if not self.training or self.cfg.modality_dropout <= 0 or not (self.use_a and self.use_t):
            return e
        B = e["a"].shape[0]
        r = torch.rand(B, device=e["a"].device)
        drop_a = (r < self.cfg.modality_dropout / 2).float()[:, None]
        drop_t = ((r >= self.cfg.modality_dropout / 2) & (r < self.cfg.modality_dropout)).float()[:, None]
        e["a"] = e["a"] * (1 - drop_a)
        e["t"] = e["t"] * (1 - drop_t)
        e["a_tokens"] = e["a_tokens"] * (1 - drop_a)[:, :, None]
        e["t_tokens"] = e["t_tokens"] * (1 - drop_t)[:, :, None]
        return e

    def forward(self, batch: dict) -> dict:
        e = self._modality_dropout(self.encode(batch))
        if self.fusion == "concat":
            parts = [e[k] for k in ("a", "t", "m") if k in e]
            logits = self.head(torch.cat(parts, -1))
        elif self.fusion == "gated":
            a, t = e["a"], e["t"]
            z = torch.sigmoid(self.gate(torch.cat([a, t], -1)))
            e["gate"] = z
            parts = [z * a + (1 - z) * t, (a - t).abs(), a * t]
            if "m" in e:
                parts.append(e["m"])
            logits = self.head(torch.cat(parts, -1))
        else:  # xattn
            B = e["a"].shape[0]
            toks = [self.cls.expand(B, -1, -1),
                    e["a_tokens"] + self.mod_emb[0], e["t_tokens"] + self.mod_emb[1]]
            masks = [torch.ones(B, 1, dtype=torch.bool, device=e["a"].device), e["a_mask"], e["t_mask"]]
            if "m" in e:
                toks.append((e["m"] + self.mod_emb[2])[:, None])
                masks.append(torch.ones(B, 1, dtype=torch.bool, device=e["a"].device))
            h = self.xenc(torch.cat(toks, 1), src_key_padding_mask=~torch.cat(masks, 1))
            logits = self.head(h[:, 0])
        e["logits"] = logits
        return e


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, weight: torch.Tensor | None = None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("weight", weight if weight is not None else None)

    def forward(self, logits, y):
        logp = F.log_softmax(logits, -1)
        ce = F.nll_loss(logp, y, weight=self.weight, reduction="none")
        pt = logp.gather(1, y[:, None]).squeeze(1).exp()
        return ((1 - pt) ** self.gamma * ce).mean()
