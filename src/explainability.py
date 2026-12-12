"""Explainability for the multimodal model.

Text:  Integrated Gradients (Sundararajan et al., 2017) from the scam-vs-other logit
       margin of the trained heads, back through the frozen RoBERTa encoder, to the
       input token embeddings of the transcript (first 512-token chunk; any further
       chunks stay fixed). Baseline: the same sequence with every non-special token
       replaced by <pad>. Token scores are summed into words and averaged over the
       test set into word / bigram importances. Completeness error is reported.
Audio: (i) permutation importance of each modality, (ii) Spearman correlation of the
       predicted probability with interpretable acoustic descriptors, (iii) learned
       WavLM layer weights and gate statistics.
"""
from __future__ import annotations

import re
from collections import defaultdict

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from .text_features import TextConfig, pool_last4


def _margin(models, batch):
    out = 0
    for m in models:
        lg = m(batch)["logits"]
        out = out + (lg[:, 1] - lg[:, 0])
    return out / len(models)


def integrated_gradients_text(models, data, idx, texts, cfg: TextConfig, device="cuda",
                              n_steps: int = 32, micro: int = 8):
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg.model_name)
    enc_model = AutoModel.from_pretrained(cfg.model_name).to(device).eval()
    for p in enc_model.parameters():
        p.requires_grad_(False)
    for m in models:
        m.eval()
    emb_layer = enc_model.get_input_embeddings()
    results = []
    for i, text in zip(idx, texts):
        enc = tok(text, truncation=True, max_length=cfg.max_len, return_offsets_mapping=True, return_tensors="pt")
        ids = enc["input_ids"].to(device)
        mask = enc["attention_mask"].to(device)
        special = torch.tensor(tok.get_special_tokens_mask(ids[0].tolist(), already_has_special_tokens=True),
                               device=device).bool()
        base_ids = torch.where(special, ids[0], torch.full_like(ids[0], tok.pad_token_id))[None]
        x = emb_layer(ids).detach()
        x0 = emb_layer(base_ids).detach()

        # fixed parts of the batch for this recording
        fixed = {}
        if "audio" in data:
            a = torch.from_numpy(data["audio"][i].astype(np.float32))[None].to(device)
            fixed["audio"], fixed["audio_mask"] = a, torch.ones(1, a.shape[1], dtype=torch.bool, device=device)
        if "meta" in data:
            fixed["meta"] = torch.from_numpy(data["meta"][i:i + 1].astype(np.float32)).to(device)
        other_chunks = torch.from_numpy(data["text"][i][1:].astype(np.float32)).to(device)

        def f(inp_embeds):
            B = inp_embeds.shape[0]
            hs = enc_model(inputs_embeds=inp_embeds, attention_mask=mask.expand(B, -1),
                           output_hidden_states=True).hidden_states
            c0 = pool_last4(hs, mask.expand(B, -1))  # [B, H]
            t = torch.cat([c0[:, None], other_chunks[None].expand(B, -1, -1)], 1)
            b = {k: v.expand(B, *v.shape[1:]) for k, v in fixed.items()}
            b["text"], b["text_mask"] = t, torch.ones(B, t.shape[1], dtype=torch.bool, device=device)
            return _margin(models, b)

        alphas = (torch.arange(n_steps, device=device, dtype=torch.float32) + 0.5) / n_steps  # midpoint rule
        grads = torch.zeros_like(x[0])
        for s in range(0, n_steps, micro):
            al = alphas[s:s + micro][:, None, None]
            xi = (x0 + al * (x - x0)).requires_grad_(True)
            out = f(xi).sum()
            g, = torch.autograd.grad(out, xi)
            grads += g.sum(0)
        attr = ((x - x0)[0] * grads / n_steps).sum(-1)  # [L]
        with torch.no_grad():
            fx, fx0 = f(x).item(), f(x0).item()
        completeness = abs(attr.sum().item() - (fx - fx0)) / (abs(fx - fx0) + 1e-6)

        # tokens -> words via character offsets
        offs = enc["offset_mapping"][0].tolist()
        word_ids = enc.word_ids(0)
        words = defaultdict(lambda: [None, None, 0.0])
        for t, (wid, (s0, e0)) in enumerate(zip(word_ids, offs)):
            if wid is None:
                continue
            w = words[wid]
            w[0] = s0 if w[0] is None else min(w[0], s0)
            w[1] = e0 if w[1] is None else max(w[1], e0)
            w[2] += attr[t].item()
        wl = [(text[s:e], a) for _, (s, e, a) in sorted(words.items())]
        results.append({"index": int(i), "words": wl, "margin": fx, "baseline_margin": fx0,
                        "completeness_rel_error": completeness})
    return results


_NORM = re.compile(r"[^\w$%']+")


def aggregate_ngrams(results, min_docs: int = 5, top: int = 15):
    """Mean attribution of each unigram / bigram over the test documents containing it."""
    stats = defaultdict(lambda: [0.0, 0, set()])
    for r in results:
        toks = [(_NORM.sub("", w.lower()), a) for w, a in r["words"]]
        toks = [(w, a) for w, a in toks if w]
        grams = [(w, a) for w, a in toks] + \
                [(f"{toks[k][0]} {toks[k + 1][0]}", toks[k][1] + toks[k + 1][1]) for k in range(len(toks) - 1)]
        for g, a in grams:
            s = stats[g]
            s[0] += a; s[1] += 1; s[2].add(r["index"])
    rows = [(g, s[0] / s[1], len(s[2])) for g, s in stats.items() if len(s[2]) >= min_docs]
    rows.sort(key=lambda t: t[1])
    pos = sorted([r for r in rows if r[1] > 0], key=lambda t: -t[1])[:top]
    neg = [r for r in rows if r[1] < 0][:top]
    return pos, neg, rows


@torch.no_grad()
def permutation_importance(models, loader_fn, data, idx, y, modalities, n_rep: int = 20, seed: int = 0):
    """AUC drop when one modality is shuffled across test recordings (others intact)."""
    from .train import predict

    rng = np.random.default_rng(seed)
    base = _ens_prob(models, loader_fn(data, idx), predict)
    auc0 = roc_auc_score(y, base)
    out = {}
    for mod in modalities:
        drops = []
        for _ in range(n_rep):
            perm = rng.permutation(len(idx))
            d2 = dict(data)
            arr = data[mod]
            if isinstance(arr, list):
                shuffled = list(arr)
                for a, b in zip(idx, np.asarray(idx)[perm]):
                    shuffled[a] = arr[b]
            else:
                shuffled = arr.copy()
                shuffled[idx] = arr[np.asarray(idx)[perm]]
            d2[mod] = shuffled
            drops.append(auc0 - roc_auc_score(y, _ens_prob(models, loader_fn(d2, idx), predict)))
        out[mod] = {"auc_drop_mean": float(np.mean(drops)), "auc_drop_sd": float(np.std(drops))}
    return auc0, out


def _ens_prob(models, loader, predict):
    ps = []
    for m in models:
        _, p, _ = predict(m, loader, next(m.parameters()).device)
        ps.append(p)
    return np.mean(ps, 0)


def acoustic_correlations(prob, y, desc_df, cols):
    rows = []
    for c in cols:
        v = desc_df[c].to_numpy()
        r_all = spearmanr(v, prob).statistic
        r1 = spearmanr(v[y == 1], prob[y == 1]).statistic
        r0 = spearmanr(v[y == 0], prob[y == 0]).statistic
        rows.append((c, float(r_all), float(r1), float(r0)))
    return rows
