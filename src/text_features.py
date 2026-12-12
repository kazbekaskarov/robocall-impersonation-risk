"""Transcript cleaning and frozen language-model embeddings.

Cleaning is deliberately conservative: money amounts, phone numbers, URLs, company
names, account references and urgency phrases are preserved because they are the
very cues a scam detector may rely on.

Long transcripts are split into overlapping 512-token chunks; each chunk is
mean-pooled (average of the last four layers) so the downstream head can attend
over chunks rather than seeing only the first 512 tokens.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np


@dataclass
class TextConfig:
    model_name: str = "roberta-base"
    max_len: int = 512
    stride: int = 128
    max_chunks: int = 8


_ARTIFACTS = [
    re.compile(r"\[(?:music|noise|inaudible|silence|beep|blank_audio|unintelligible)[^\]]*\]", re.I),
    re.compile(r"\((?:music|noise|inaudible|silence|beep|unintelligible)[^)]*\)", re.I),
    re.compile(r"<\|[^|>]*\|>"),  # Whisper-style special tokens
]
_REPEAT_PUNCT = re.compile(r"([!?.,;:\-])\1{1,}")
_WS = re.compile(r"\s+")


def clean_transcript(text: object) -> str:
    """Normalise whitespace / punctuation and strip non-lexical ASR tags. Never removes
    digits, currency symbols, URLs, e-mail addresses or named entities."""
    if not isinstance(text, str):
        return ""
    t = text.replace(" ", " ")
    for pat in _ARTIFACTS:
        t = pat.sub(" ", t)
    t = re.sub(r"\.{3,}", "...", t)               # keep ellipsis as a single token
    t = _REPEAT_PUNCT.sub(lambda m: m.group(1) if m.group(1) != "." else m.group(0), t)
    t = _WS.sub(" ", t).strip()
    return t


def extract_text_embeddings(texts: list[str], cfg: TextConfig, device: str = "cuda") -> list[np.ndarray]:
    """Return, per transcript, an array [n_chunks, hidden] (float32)."""
    import torch
    from tqdm import tqdm
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg.model_name)
    model = AutoModel.from_pretrained(cfg.model_name).to(device).eval()
    out = []
    for t in tqdm(texts, desc="text embeddings"):
        enc = tok(t if t else tok.unk_token, truncation=True, max_length=cfg.max_len,
                  stride=cfg.stride, return_overflowing_tokens=True, padding="max_length",
                  return_tensors="pt")
        ids, mask = enc["input_ids"][: cfg.max_chunks], enc["attention_mask"][: cfg.max_chunks]
        with torch.no_grad():
            hs = model(input_ids=ids.to(device), attention_mask=mask.to(device),
                       output_hidden_states=True).hidden_states
            out.append(pool_last4(hs, mask.to(device)).cpu().numpy().astype("float32"))
    return out


def pool_last4(hidden_states, mask):
    """Average of the last four layers, mean-pooled over non-padding tokens -> [C, H]."""
    import torch

    h = torch.stack(hidden_states[-4:], 0).mean(0)
    m = mask.unsqueeze(-1).to(h.dtype)
    return (h * m).sum(1) / m.sum(1).clamp(min=1)
