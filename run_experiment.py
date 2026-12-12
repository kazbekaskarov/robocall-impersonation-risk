"""End-to-end experiment: python run_experiment.py [--stages ...]

Stages (each caches its output, so a stage can be re-run on its own):
  data        validate, label, de-duplicate, group and split          -> data/processed
  features    frozen WavLM / RoBERTa embeddings + acoustic descriptors -> data/cache
  search      hyper-parameter search on the validation split           -> results/metrics/hparam_search.csv
  final       baselines + proposed model, 5 seeds, single test evaluation
  ablation    modality / fusion / architecture / imbalance ablations
  robustness  repeated grouped splits and leakage analysis (split strategy comparison)
  analysis    error analysis, explainability, figures, tables
"""
from __future__ import annotations

import argparse
import itertools
import json
import platform
import re
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

from src import figures as F
from src.audio_features import AudioConfig, acoustic_descriptors, extract_audio_embeddings, load_audio
from src.evaluate import bootstrap_ci, metrics_at, paired_bootstrap_delta
from src.explainability import (acoustic_correlations, aggregate_ngrams, integrated_gradients_text,
                                permutation_importance)
from src.fusion_model import ModelConfig, RobocallScamClassifier
from src.preprocessing import build_dataset, build_groups, grouped_split
from src.text_features import TextConfig, extract_text_embeddings
from src.train import TrainConfig, best_threshold, make_loader, predict, set_seed, train_model

ROOT = Path(__file__).resolve().parent
RAW, PROC, CACHE = ROOT / "data/raw", ROOT / "data/processed", ROOT / "data/cache"
RES, MET, FIG, PRED, MODELS = ROOT / "results", ROOT / "results/metrics", ROOT / "results/figures", \
    ROOT / "results/predictions", ROOT / "models"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEARCH_SEEDS = [0, 1, 2]
FINAL_SEEDS = [0, 1, 2, 3, 4]
SPLIT_SEED = 42
META_COLS = ["log_duration", "log_words", "words_per_s", "speech_ratio", "snr_proxy_db", "rms_db_mean",
             "zcr_mean", "spectral_centroid_mean", "spectral_flatness_mean", "clipping_ratio"]
ACOUSTIC = ["speech_ratio", "snr_proxy_db", "rms_db_mean", "zcr_mean", "spectral_centroid_mean",
            "spectral_flatness_mean", "clipping_ratio"]

for d in (PROC, CACHE, MET, FIG, PRED, MODELS):
    d.mkdir(parents=True, exist_ok=True)


def jdump(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


def mask_pii(text: str, n: int = 220) -> str:
    """Excerpts in reports: mask digit runs (phone numbers, case numbers) and truncate."""
    t = re.sub(r"\d[\d\-\s().]{5,}\d", "[NUMBER]", text)
    return t[:n] + ("..." if len(t) > n else "")


# ===========================================================================
# 1. data
# ===========================================================================
def stage_data():
    df, report = build_dataset(RAW, PROC, seed=SPLIT_SEED)
    allrows = pd.read_csv(PROC / "all_rows_with_validation.csv")
    readable = allrows[allrows.readable == True]  # noqa: E712
    uniq = readable.drop_duplicates("file_name")
    dur = uniq.duration_s.to_numpy()
    words = uniq.transcript.fillna("").str.split().str.len()
    hist_edges = [0, 5, 10, 20, 30, 60, 120, 300, np.inf]
    stats = {
        "total_metadata_rows": int(len(allrows)),
        "unique_file_names": int(allrows.file_name.nunique()),
        "english_rows": int((allrows.language == "en").sum()),
        "mandarin_chinese_rows": int((allrows.language == "zh").sum()),
        "language_distribution_unique_files": allrows.drop_duplicates("file_name").language.value_counts().to_dict(),
        "missing_audio": report["quality"]["missing_audio_files"],
        "unreadable_audio": report["quality"]["unreadable_or_empty_audio"],
        "missing_transcripts": report["quality"]["missing_or_empty_transcripts"],
        "duplicate_file_name_rows": report["quality"]["duplicate_file_name_rows"],
        "duplicate_audio_md5_rows": report["quality"]["duplicate_audio_md5_rows"],
        "duplicate_exact_transcript_rows": report["quality"]["duplicate_exact_transcript_rows"],
        "sample_rates": report["quality"]["sample_rates"],
        "channels": report["quality"]["channels"],
        "duration_s": {"n": int(len(dur)), "min": float(dur.min()), "max": float(dur.max()),
                       "mean": float(dur.mean()), "median": float(np.median(dur)), "std": float(dur.std()),
                       "p05": float(np.percentile(dur, 5)), "p95": float(np.percentile(dur, 95)),
                       "total_hours": float(dur.sum() / 3600)},
        "duration_histogram": {f"{a}-{b}s": int(((dur >= a) & (dur < b)).sum())
                               for a, b in zip(hist_edges[:-1], hist_edges[1:])},
        "transcript_words": {"min": int(words.min()), "max": int(words.max()), "mean": float(words.mean()),
                             "median": float(words.median())},
        "transcript_chars": {"mean": float(uniq.transcript.fillna("").str.len().mean()),
                             "median": float(uniq.transcript.fillna("").str.len().median())},
        "label_pipeline": report,
        "analysis_set": {
            "n": int(len(df)),
            "duration_s": {"min": float(df.duration_s.min()), "max": float(df.duration_s.max()),
                           "mean": float(df.duration_s.mean()), "median": float(df.duration_s.median())},
            "words": {"mean": float(df.transcript_words.mean()), "median": float(df.transcript_words.median())},
            "scheme_counts": df.scheme.value_counts().to_dict(),
            "label_source": df.label_source.value_counts().to_dict(),
            "ambiguous_label_rows": int(df.ambiguous.sum()),
        },
    }
    jdump(stats, MET / "dataset_report.json")
    F.fig_dataset(df, FIG)
    F.fig_durations(dur, df, FIG)
    print(json.dumps({k: stats[k] for k in ("total_metadata_rows", "english_rows", "mandarin_chinese_rows",
                                            "duration_s")}, indent=1))
    print(json.dumps(report["filtering"], indent=1)); print(report["splits"], report["class_distribution"])
    return df


# ===========================================================================
# 2. features
# ===========================================================================
def _save_ragged(path, arrs):
    lens = np.array([a.shape[0] for a in arrs])
    np.savez(path, data=np.concatenate(arrs, 0), offsets=np.concatenate([[0], np.cumsum(lens)]))


def _load_ragged(path):
    z = np.load(path)
    d, o = z["data"], z["offsets"]
    return [d[o[i]:o[i + 1]] for i in range(len(o) - 1)]


def stage_features(df):
    acfg, tcfg = AudioConfig(), TextConfig()
    paths = [RAW / f for f in df.file_name]
    t0 = time.time()
    if not (CACHE / "audio_wavlm.npz").exists():
        _save_ragged(CACHE / "audio_wavlm.npz", extract_audio_embeddings(paths, acfg, DEVICE))
    t_audio = time.time() - t0
    t0 = time.time()
    if not (CACHE / "text_roberta.npz").exists():
        _save_ragged(CACHE / "text_roberta.npz", extract_text_embeddings(df.transcript_clean.tolist(), tcfg, DEVICE))
    t_text = time.time() - t0
    if not (CACHE / "acoustic.csv").exists():
        rows = []
        for p in paths:
            wav, _, _ = load_audio(p)
            rows.append(acoustic_descriptors(wav))
        pd.DataFrame(rows).to_csv(CACHE / "acoustic.csv", index=False)
    jdump({"audio": asdict(acfg), "text": asdict(tcfg), "audio_extraction_s": t_audio,
           "text_extraction_s": t_text}, MET / "feature_config.json")


def load_data(df, split_col="split"):
    audio = _load_ragged(CACHE / "audio_wavlm.npz")
    text = _load_ragged(CACHE / "text_roberta.npz")
    ac = pd.read_csv(CACHE / "acoustic.csv")
    meta = pd.DataFrame({
        "log_duration": np.log1p(df.duration_s), "log_words": np.log1p(df.transcript_words),
        "words_per_s": df.transcript_words / df.duration_s.clip(lower=1)})
    meta = pd.concat([meta, ac], axis=1)[META_COLS].to_numpy(np.float32)
    tr = (df[split_col] == "train").to_numpy()
    mu, sd = meta[tr].mean(0), meta[tr].std(0) + 1e-6   # standardise with TRAIN statistics only
    meta = (meta - mu) / sd
    return {"audio": audio, "text": text, "meta": meta, "y": df.label.to_numpy().astype(int)}, ac


def split_idx(df, col="split"):
    return [np.where(df[col] == s)[0] for s in ("train", "val", "test")]


# ===========================================================================
# 3. hyper-parameter search (validation only)
# ===========================================================================
FAMILIES = {
    "audio_only": dict(modalities=("audio",)),
    "text_only": dict(modalities=("text",)),
    "fusion_concat": dict(modalities=("audio", "text"), fusion="concat"),
    "fusion_gated": dict(modalities=("audio", "text"), fusion="gated"),
    "fusion_xattn": dict(modalities=("audio", "text"), fusion="xattn"),
    "fusion_concat+meta": dict(modalities=("audio", "text", "meta"), fusion="concat"),
    "fusion_gated+meta": dict(modalities=("audio", "text", "meta"), fusion="gated"),
    "fusion_xattn+meta": dict(modalities=("audio", "text", "meta"), fusion="xattn"),
}
GRID = {"lr": [3e-4, 1e-3], "hidden": [128, 256], "dropout": [0.2, 0.4]}


def make_cfg(family, lr, hidden, dropout, seed=0, **extra):
    mc = ModelConfig(meta_dim=len(META_COLS), hidden=hidden, dropout=dropout,
                     **{**FAMILIES[family], **{k: v for k, v in extra.items() if k in ModelConfig.__dataclass_fields__}})
    tc = {k: v for k, v in extra.items() if k in TrainConfig.__dataclass_fields__}
    return TrainConfig(lr=lr, seed=seed, model=mc, **tc)


def stage_search(df, data):
    tr, va, _ = split_idx(df)
    out_csv = MET / "hparam_search.csv"
    done = pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame()
    rows = done.to_dict("records")
    for fam in FAMILIES:
        for lr, h, dp in itertools.product(GRID["lr"], GRID["hidden"], GRID["dropout"]):
            for s in SEARCH_SEEDS:
                key = dict(family=fam, lr=lr, hidden=h, dropout=dp, seed=s)
                if len(done) and ((done[list(key)] == pd.Series(key)).all(1)).any():
                    continue
                r = train_model(make_cfg(fam, lr, h, dp, s), data, tr, va, DEVICE)
                rows.append({**key, "val_roc_auc": r["val_score"], "best_epoch": r["best_epoch"],
                             "train_time_s": r["train_time_s"]})
                pd.DataFrame(rows).to_csv(out_csv, index=False)
        print(fam, "done", flush=True)
    res = pd.DataFrame(rows)
    agg = res.groupby(["family", "lr", "hidden", "dropout"]).val_roc_auc.agg(["mean", "std"]).reset_index()
    best = agg.loc[agg.groupby("family")["mean"].idxmax()].set_index("family")
    best.to_csv(MET / "hparam_best_per_family.csv")
    fusion_fams = [f for f in FAMILIES if f.startswith("fusion")]
    proposed = best.loc[fusion_fams, "mean"].idxmax()
    # second-stage tuning of the selected family: fusion depth and modality dropout
    b = best.loc[proposed]
    stage2 = []
    for nfl, mdrop in itertools.product([1, 2], [0.0, 0.2]):
        sc = []
        for s in SEARCH_SEEDS:
            cfg = make_cfg(proposed, b.lr, int(b.hidden), b.dropout, s, n_fusion_layers=nfl, modality_dropout=mdrop)
            sc.append(train_model(cfg, data, tr, va, DEVICE)["val_score"])
        stage2.append({"n_fusion_layers": nfl, "modality_dropout": mdrop, "val_roc_auc_mean": np.mean(sc),
                       "val_roc_auc_std": np.std(sc)})
    s2 = pd.DataFrame(stage2)
    s2.to_csv(MET / "hparam_stage2.csv", index=False)
    bb = s2.loc[s2.val_roc_auc_mean.idxmax()]
    sel = {"proposed_family": proposed, "lr": float(b.lr), "hidden": int(b.hidden), "dropout": float(b.dropout),
           "n_fusion_layers": int(bb.n_fusion_layers), "modality_dropout": float(bb.modality_dropout),
           "val_roc_auc_mean": float(bb.val_roc_auc_mean)}
    jdump(sel, MET / "selected_config.json")
    print(best); print(s2); print("selected:", sel)
    return sel


# ===========================================================================
# 4. training final models + test evaluation
# ===========================================================================
def train_ensemble(name, cfg_fn, df, data, seeds=FINAL_SEEDS, save=True, split_col="split"):
    tr, va, te = split_idx(df, split_col)
    models, vprobs, tprobs, info = [], [], [], []
    for s in seeds:
        r = train_model(cfg_fn(s), data, tr, va, DEVICE)
        m = r["model"]
        mods = m.cfg.modalities
        _, pt, _ = predict(m, make_loader(data, te, mods), DEVICE)
        models.append(m); vprobs.append(r["val_prob"]); tprobs.append(pt)
        info.append({"seed": s, "val_roc_auc": r["val_score"], "best_epoch": r["best_epoch"],
                     "train_time_s": r["train_time_s"], "threshold_single": r["threshold"],
                     "test_roc_auc_single": roc_auc_score(data["y"][te], pt),
                     "test_macro_f1_single_at_own_val_thr": metrics_at(data["y"][te], pt, r["threshold"])["macro_f1"],
                     "history": r["history"]})
        if save:
            torch.save({"state_dict": m.state_dict(), "config": r["config"]}, MODELS / f"{name}_seed{s}.pt")
    pv, pt = np.mean(vprobs, 0), np.mean(tprobs, 0)
    thr = best_threshold(data["y"][va], pv)
    return {"name": name, "models": models, "val_prob": pv, "test_prob": pt, "threshold": thr,
            "seed_info": info, "val_idx": va, "test_idx": te}


def tfidf_baseline(df, kind="lr", split_col="split"):
    tr, va, te = split_idx(df, split_col)
    X = df.transcript_clean.to_numpy(); y = df.label.to_numpy()
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=50000)
    Xtr = vec.fit_transform(X[tr]); Xva = vec.transform(X[va]); Xte = vec.transform(X[te])
    best = (-1, None)
    for C in [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100]:
        clf = (LogisticRegression(C=C, class_weight="balanced", max_iter=5000) if kind == "lr"
               else LinearSVC(C=C, class_weight="balanced", max_iter=20000))
        clf.fit(Xtr, y[tr])
        s = clf.decision_function(Xva)
        auc = roc_auc_score(y[va], s)
        if auc > best[0]:
            best = (auc, C, clf)
    auc, C, clf = best
    to_p = (lambda s: 1 / (1 + np.exp(-s)))  # monotone map of the decision score to (0,1)
    pv, pt = to_p(clf.decision_function(Xva)), to_p(clf.decision_function(Xte))
    thr = best_threshold(y[va], pv)
    return {"name": f"tfidf_{kind}", "val_prob": pv, "test_prob": pt, "threshold": thr, "C": C,
            "val_roc_auc": auc, "vectorizer": vec, "clf": clf, "val_idx": va, "test_idx": te}


def evaluate_run(run, df, groups=True):
    y = df.label.to_numpy()
    te, va = run["test_idx"], run["val_idx"]
    m = metrics_at(y[te], run["test_prob"], run["threshold"])
    ci = bootstrap_ci(y[te], run["test_prob"], run["threshold"], n_boot=2000, seed=0)
    ci_g = bootstrap_ci(y[te], run["test_prob"], run["threshold"], n_boot=2000, seed=0,
                        groups=df.group.to_numpy()[te]) if groups else None
    mv = metrics_at(y[va], run["val_prob"], run["threshold"])
    return m, ci, ci_g, mv


def selected_cfg_fn(sel, family=None, **override):
    fam = family or sel["proposed_family"]

    def fn(seed):
        kw = dict(n_fusion_layers=sel["n_fusion_layers"], modality_dropout=sel["modality_dropout"])
        kw.update(override)
        return make_cfg(fam, sel["lr"], sel["hidden"], sel["dropout"], seed, **kw)
    return fn


def family_cfg_fn(family):
    best = pd.read_csv(MET / "hparam_best_per_family.csv").set_index("family").loc[family]

    def fn(seed):
        return make_cfg(family, float(best.lr), int(best.hidden), float(best.dropout), seed)
    return fn


def save_predictions(run, df, tag):
    te = run["test_idx"]
    out = df.iloc[te][["file_name", "campaign", "scheme", "label", "ambiguous", "group"]].copy()
    out["prob_scam"] = run["test_prob"]
    out["pred"] = (run["test_prob"] >= run["threshold"]).astype(int)
    out["threshold"] = run["threshold"]
    out.to_csv(PRED / f"test_predictions_{tag}.csv", index=False)
    va = run["val_idx"]
    vo = df.iloc[va][["file_name", "label"]].copy(); vo["prob_scam"] = run["val_prob"]
    vo.to_csv(PRED / f"val_predictions_{tag}.csv", index=False)


def stage_final(df, data, sel):
    t0 = time.time()
    runs = {}
    runs["TF-IDF + LogReg"] = tfidf_baseline(df, "lr")
    runs["TF-IDF + LinearSVM"] = tfidf_baseline(df, "svm")
    runs["Audio-only (WavLM + head)"] = train_ensemble("audio_only", family_cfg_fn("audio_only"), df, data)
    runs["Text-only (RoBERTa + head)"] = train_ensemble("text_only", family_cfg_fn("text_only"), df, data)
    runs["Proposed multimodal"] = train_ensemble("proposed", selected_cfg_fn(sel), df, data)
    rows, full = [], {}
    for name, run in runs.items():
        m, ci, ci_g, mv = evaluate_run(run, df)
        tag = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
        save_predictions(run, df, tag)
        full[name] = {"test": m, "test_ci95_bootstrap": ci, "test_ci95_group_bootstrap": ci_g, "val": mv,
                      "seed_info": [{k: v for k, v in s.items() if k != "history"} for s in run.get("seed_info", [])]}
        row = {"model": name, **{k: m[k] for k in m}}
        for k, (lo, hi) in ci.items():
            row[f"{k}_lo"], row[f"{k}_hi"] = lo, hi
        rows.append(row)
    tab = pd.DataFrame(rows)
    tab.to_csv(MET / "test_results_main.csv", index=False)
    # paired comparisons proposed vs each baseline
    y = df.label.to_numpy(); te = runs["Proposed multimodal"]["test_idx"]
    P = runs["Proposed multimodal"]
    comps = {}
    for name, run in runs.items():
        if name == "Proposed multimodal":
            continue
        comps[name] = {k: paired_bootstrap_delta(y[te], P["test_prob"], P["threshold"], run["test_prob"],
                                                 run["threshold"], key=k) for k in ("macro_f1", "roc_auc", "recall_sensitivity")}
    jdump({"results": full, "paired_bootstrap_proposed_minus_baseline": comps,
           "selected_config": sel, "wall_time_s": time.time() - t0,
           "tfidf_C": {n: r.get("C") for n, r in runs.items() if "TF-IDF" in n}}, MET / "test_results_main.json")
    histories = {n: [s["history"] for s in r["seed_info"]] for n, r in runs.items() if "seed_info" in r}
    jdump(histories, MET / "training_histories.json")
    print(tab[["model", "macro_f1", "roc_auc", "pr_auc", "recall_sensitivity", "specificity", "balanced_accuracy"]])
    return runs


# ===========================================================================
# 5. ablations (same hyper-parameters as the proposed model, 5 seeds each)
# ===========================================================================
def stage_ablation(df, data, sel, runs):
    fam = sel["proposed_family"]
    fusion = fam.split("_")[1].split("+")[0]
    has_meta = "+meta" in fam
    variants = [
        ("Modality", "Audio only", "audio_only", {}),
        ("Modality", "Text only", "text_only", {}),
        ("Modality", "Metadata only", None, {"modalities": ("meta",)}),
        ("Modality", "Audio + text", f"fusion_{fusion}", {}),
        ("Modality", "Audio + text + metadata", f"fusion_{fusion}+meta", {}),
        ("Modality", "Text + metadata", None, {"modalities": ("text", "meta")}),
        ("Fusion", "Concat + MLP", f"fusion_concat{'+meta' if has_meta else ''}", {}),
        ("Fusion", "Gated fusion", f"fusion_gated{'+meta' if has_meta else ''}", {}),
        ("Fusion", "Cross-modal attention", f"fusion_xattn{'+meta' if has_meta else ''}", {}),
        ("Architecture", "Mean pooling (no attention)", fam, {"pool": "mean"}),
        ("Architecture", "Last WavLM layer (no layer mix)", fam, {"layer_mix": "last"}),
        ("Architecture", f"Modality dropout {'0' if sel['modality_dropout'] > 0 else '0.2'}", fam,
         {"modality_dropout": 0.0 if sel["modality_dropout"] > 0 else 0.2}),
        ("Imbalance", "Class-weighted CE", fam, {"imbalance": "weighted_ce"}),
        ("Imbalance", "Weighted sampling", fam, {"imbalance": "sampler"}),
        ("Imbalance", "Focal loss (g=2)", fam, {"imbalance": "focal"}),
        ("Imbalance", "Unweighted CE", fam, {"imbalance": "none"}),
    ]
    rows = []
    y = df.label.to_numpy()
    for group, name, family, over in variants:
        if family is None:  # modality subsets that are not a search family
            def fn(seed, over=over):
                mc = ModelConfig(meta_dim=len(META_COLS), hidden=sel["hidden"], dropout=sel["dropout"], **over)
                return TrainConfig(lr=sel["lr"], seed=seed, model=mc)
        else:
            fn = selected_cfg_fn(sel, family=family, **over)
        run = train_ensemble("abl_" + re.sub(r"[^a-z0-9]+", "_", name.lower()), fn, df, data, save=False)
        m, ci, _, mv = evaluate_run(run, df, groups=False)
        row = {"group": group, "name": name, "val_roc_auc": roc_auc_score(y[run["val_idx"]], run["val_prob"]),
               "val_macro_f1": mv["macro_f1"], **m}
        for k, (lo, hi) in ci.items():
            row[f"{k}_lo"], row[f"{k}_hi"] = lo, hi
        row["seed_sd_test_roc_auc"] = float(np.std([s["test_roc_auc_single"] for s in run["seed_info"]]))
        rows.append(row)
        print(group, name, f"val AUC {row['val_roc_auc']:.3f} test macroF1 {m['macro_f1']:.3f} AUC {m['roc_auc']:.3f}", flush=True)
    tab = pd.DataFrame(rows)
    tab.to_csv(MET / "ablation.csv", index=False)
    return tab


# ===========================================================================
# 6. robustness: repeated grouped splits + leakage analysis
# ===========================================================================
def stage_robustness(df, data_base, sel):
    y = df.label.to_numpy()
    rows = []
    # (a) repeated grouped splits with different split seeds
    for sseed in [1, 2, 3, 4, 5]:
        d = df.copy()
        d["rsplit"] = grouped_split(d.group.to_numpy(), y, seed=sseed, n_trials=5000)
        data, _ = load_data(d, "rsplit")
        cands = {"TF-IDF + LogReg": None, "Audio-only": family_cfg_fn("audio_only"),
                 "Text-only": family_cfg_fn("text_only"), "Proposed multimodal": selected_cfg_fn(sel)}
        for name, fn in cands.items():
            run = tfidf_baseline(d, "lr", "rsplit") if fn is None else \
                train_ensemble("rob", fn, d, data, seeds=[0, 1, 2], save=False, split_col="rsplit")
            m = metrics_at(y[run["test_idx"]], run["test_prob"], run["threshold"])
            rows.append({"analysis": "repeated_grouped_split", "split_seed": sseed, "model": name,
                         "n_test": len(run["test_idx"]), "test_pos_rate": float(y[run["test_idx"]].mean()), **m})
            print("split", sseed, name, f"{m['macro_f1']:.3f} {m['roc_auc']:.3f}", flush=True)
    # (b) leakage analysis: how optimistic are weaker splitting schemes?
    g_nd, _ = build_groups(df.assign(campaign_family=None), 0.8)  # MD5 + near-duplicate transcripts only
    for strategy in ["Random (row-level)", "Near-duplicate groups", "Campaign-family groups"]:
        for sseed in [1, 2, 3]:
            d = df.copy()
            if strategy.startswith("Random"):
                idx = np.arange(len(d))
                tr, rest = train_test_split(idx, test_size=0.30, stratify=y, random_state=sseed)
                va, te = train_test_split(rest, test_size=0.5, stratify=y[rest], random_state=sseed)
                s = np.empty(len(d), dtype=object); s[tr], s[va], s[te] = "train", "val", "test"
                d["lsplit"] = s
            elif strategy.startswith("Near"):
                d["lsplit"] = grouped_split(g_nd, y, seed=sseed, n_trials=5000)
            else:
                d["lsplit"] = grouped_split(d.group.to_numpy(), y, seed=sseed, n_trials=5000)
            data, _ = load_data(d, "lsplit")
            for name in ["TF-IDF + LogReg", "Proposed multimodal"]:
                run = tfidf_baseline(d, "lr", "lsplit") if name.startswith("TF") else \
                    train_ensemble("leak", selected_cfg_fn(sel), d, data, seeds=[0], save=False, split_col="lsplit")
                m = metrics_at(y[run["test_idx"]], run["test_prob"], run["threshold"])
                rows.append({"analysis": "leakage", "split_strategy": strategy, "split_seed": sseed, "model": name, **m})
                print(strategy, sseed, name, f"{m['macro_f1']:.3f} {m['roc_auc']:.3f}", flush=True)
    tab = pd.DataFrame(rows)
    tab.to_csv(MET / "robustness.csv", index=False)
    return tab


# ===========================================================================
# 7. error analysis, explainability, figures, tables
# ===========================================================================
def repeated_ngram_ratio(t: str, n: int = 3) -> float:
    w = t.lower().split()
    g = [" ".join(w[i:i + n]) for i in range(len(w) - n + 1)]
    return 1 - len(set(g)) / len(g) if g else 0.0


def stage_analysis(df, data, sel, runs, abl, rob):
    y = df.label.to_numpy()
    P = runs["Proposed multimodal"]
    te = P["test_idx"]
    ac = pd.read_csv(CACHE / "acoustic.csv")

    # ---------------- error analysis ----------------
    tr_vocab = set(" ".join(df.iloc[split_idx(df)[0]].transcript_clean.str.lower()).split())
    e = df.iloc[te][["file_name", "campaign", "scheme", "label", "ambiguous", "duration_s", "transcript_words",
                     "transcript_clean", "language"]].copy().reset_index(drop=True)
    e = pd.concat([e, ac.iloc[te].reset_index(drop=True)], axis=1)
    e["prob"] = P["test_prob"]; e["pred"] = (e.prob >= P["threshold"]).astype(int)
    e["outcome"] = np.select([(e.label == 1) & (e.pred == 1), (e.label == 0) & (e.pred == 0),
                              (e.label == 0) & (e.pred == 1)], ["TP", "TN", "FP"], "FN")
    e["oov_rate"] = e.transcript_clean.map(lambda t: np.mean([w not in tr_vocab for w in t.lower().split()]) if t else np.nan)
    e["repeated_trigram_ratio"] = e.transcript_clean.map(repeated_ngram_ratio)
    e["words_per_s"] = e.transcript_words / e.duration_s.clip(lower=1)
    cols = ["duration_s", "transcript_words", "words_per_s", "oov_rate", "repeated_trigram_ratio", "speech_ratio",
            "snr_proxy_db", "spectral_flatness_mean", "prob"]
    summary = e.groupby("outcome")[cols].median().round(3)
    summary["n"] = e.outcome.value_counts()
    summary.to_csv(MET / "error_analysis_by_outcome.csv")
    by_scheme = e.groupby(["scheme", "label"]).agg(n=("pred", "size"), correct=("pred", lambda s: 0)).reset_index()
    by_scheme["accuracy"] = [((e.scheme == r.scheme) & (e.label == r.label) & (e.pred == e.label)).sum() / r.n
                             for r in by_scheme.itertuples()]
    by_scheme.drop(columns="correct").sort_values("accuracy").to_csv(MET / "error_analysis_by_scheme.csv", index=False)
    ex = e[e.outcome.isin(["FP", "FN"])].sort_values("prob")
    ex = ex.assign(excerpt=ex.transcript_clean.map(mask_pii))
    ex[["outcome", "campaign", "scheme", "ambiguous", "prob", "duration_s", "transcript_words", "oov_rate",
        "repeated_trigram_ratio", "snr_proxy_db", "speech_ratio", "excerpt"]].to_csv(MET / "error_cases.csv", index=False)
    amb = e.ambiguous.to_numpy()
    sens = {"all_test": metrics_at(e.label.to_numpy(), e.prob.to_numpy(), P["threshold"]),
            "test_without_ambiguous_labels": metrics_at(e.label.to_numpy()[~amb], e.prob.to_numpy()[~amb], P["threshold"]),
            "n_ambiguous_in_test": int(amb.sum())}
    jdump(sens, MET / "sensitivity_ambiguous_labels.json")

    # ---------------- explainability ----------------
    mods = P["models"][0].cfg.modalities
    auc0, perm = permutation_importance(P["models"], lambda d, i: make_loader(d, i, mods), data, te, y[te],
                                        [m for m in ("audio", "text", "meta") if m in mods])
    corr = acoustic_correlations(P["test_prob"], y[te], ac.iloc[te].reset_index(drop=True), ACOUSTIC)
    mix_w = [torch.softmax(m.mix.w, 0).detach().cpu().numpy().tolist() for m in P["models"] if hasattr(m, "mix") and hasattr(m.mix, "w")]
    gate = None
    if P["models"][0].fusion == "gated":
        with torch.no_grad():
            gs = []
            for b in make_loader(data, te, mods):
                b = {k: v.to(DEVICE) for k, v in b.items()}
                gs.append(P["models"][0](b)["gate"].mean(1).cpu().numpy())
        g = np.concatenate(gs)
        gate = {"mean_gate_toward_audio": float(g.mean()), "sd": float(g.std()),
                "mean_gate_scam": float(g[y[te] == 1].mean()), "mean_gate_other": float(g[y[te] == 0].mean())}
    t0 = time.time()
    ig = integrated_gradients_text(P["models"], {k: v for k, v in data.items() if k in mods or k == "text"},
                                   te, df.iloc[te].transcript_clean.tolist(), TextConfig(), DEVICE)
    pos, neg, allg = aggregate_ngrams(ig, min_docs=5, top=15)
    jdump({"permutation_importance_auc": {"base_auc": auc0, **perm}, "acoustic_spearman": corr,
           "wavlm_layer_weights_per_seed": mix_w, "gate": gate,
           "ig_completeness_rel_error_median": float(np.median([r["completeness_rel_error"] for r in ig])),
           "ig_time_s": time.time() - t0, "top_scam_ngrams": pos, "top_other_ngrams": neg},
          MET / "explainability.json")
    pd.DataFrame(allg, columns=["ngram", "mean_ig", "n_docs"]).sort_values("mean_ig").to_csv(
        MET / "ig_ngram_attributions.csv", index=False)
    lr = runs["TF-IDF + LogReg"]
    coef = lr["clf"].coef_[0]; vocab = np.array(lr["vectorizer"].get_feature_names_out())
    o = np.argsort(coef)
    pd.DataFrame({"ngram": np.r_[vocab[o[-25:]][::-1], vocab[o[:25]]],
                  "coef": np.r_[coef[o[-25:]][::-1], coef[o[:25]]]}).to_csv(MET / "tfidf_lr_top_coefficients.csv", index=False)

    # ---------------- figures ----------------
    F.fig_architecture(FIG, sel["hidden"], sel["proposed_family"].split("_")[1].split("+")[0],
                       use_meta="+meta" in sel["proposed_family"])
    main = pd.read_csv(MET / "test_results_main.csv")
    rows = [{"name": r.model, "proposed": r.model.startswith("Proposed"), **{k: getattr(r, k) for k in main.columns if k != "model"}}
            for r in main.itertuples()]
    F.fig_model_comparison(rows, FIG)
    m = metrics_at(y[te], P["test_prob"], P["threshold"])
    F.fig_confusion(np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]]), FIG,
                    f"Proposed model, test set (n={len(te)}), threshold {P['threshold']:.2f} from validation")
    curves = [(n, y[r["test_idx"]], r["test_prob"], None) for n, r in runs.items()]
    order = ["Proposed multimodal"] + [n for n in runs if n != "Proposed multimodal"]
    curves = sorted(curves, key=lambda c: order.index(c[0]))
    F.fig_roc([(n, yy, p, roc_auc_score(yy, p)) for n, yy, p, _ in curves], FIG)
    from sklearn.metrics import average_precision_score
    F.fig_pr([(n, yy, p, average_precision_score(yy, p)) for n, yy, p, _ in curves], FIG)
    ref = {"Audio + text + metadata" if "+meta" in sel["proposed_family"] else "Audio + text"}.pop()
    F.fig_ablation(abl.to_dict("records"), FIG, ref_name=ref)
    F.fig_token_attributions(pos[:12], neg[:12], FIG)
    lk = rob[rob.analysis == "leakage"].groupby(["split_strategy", "model"]).macro_f1.agg(["mean", "std"]).reset_index()
    F.fig_leakage([{"split_strategy": r.split_strategy.replace(" groups", "\ngroups"), "model": r.model,
                    "macro_f1": r["mean"], "macro_f1_sd": r["std"]} for _, r in lk.iterrows()], FIG)
    F.fig_acoustic_corr(corr, FIG)

    # ---------------- LaTeX / CSV tables ----------------
    def ci_str(r, k):
        return f"{r[k]:.3f} [{r[k + '_lo']:.3f}, {r[k + '_hi']:.3f}]"
    keys = ["accuracy", "precision", "recall_sensitivity", "specificity", "f1", "macro_f1", "balanced_accuracy",
            "roc_auc", "pr_auc"]
    t = pd.DataFrame([{"Model": r["model"], **{k: ci_str(r, k) for k in keys}} for _, r in main.iterrows()])
    t.to_csv(MET / "table_main_with_ci.csv", index=False)
    t.to_latex(MET / "table_main_with_ci.tex", index=False, escape=True)
    abl[["group", "name", "val_roc_auc", "macro_f1", "roc_auc", "pr_auc", "recall_sensitivity", "specificity"]].round(3) \
        .to_latex(MET / "table_ablation.tex", index=False, escape=True)
    rs = rob[rob.analysis == "repeated_grouped_split"].groupby("model")[["macro_f1", "roc_auc", "recall_sensitivity", "specificity"]] \
        .agg(["mean", "std"]).round(3)
    rs.to_csv(MET / "table_repeated_splits.csv")
    rs.to_latex(MET / "table_repeated_splits.tex")
    print(summary); print(perm); print(pos[:10]); print(neg[:10])


# ===========================================================================
# 8. post-hoc threshold-transfer analysis (NOT a model-selection step)
# ===========================================================================
def stage_posthoc():
    """Explains the gap between ranking and thresholded metrics using saved predictions only.
    The 'test oracle' threshold is chosen on the test set and is an upper bound, never a result."""
    from sklearn.metrics import f1_score
    out = {}
    for f in sorted(PRED.glob("test_predictions_*.csv")):
        tag = f.stem.replace("test_predictions_", "")
        te = pd.read_csv(f); va = pd.read_csv(PRED / f"val_predictions_{tag}.csv")
        y, p, thr = te.label.to_numpy(), te.prob_scam.to_numpy(), float(te.threshold.iloc[0])
        grid = np.linspace(0.01, 0.99, 99)
        f1s = [f1_score(y, (p >= t).astype(int), average="macro") for t in grid]
        out[tag] = {
            "val_selected_threshold": thr,
            "at_val_threshold": metrics_at(y, p, thr),
            "at_0.5_posthoc": metrics_at(y, p, 0.5),
            "test_oracle_threshold_upper_bound": float(grid[int(np.argmax(f1s))]),
            "test_oracle_macro_f1_upper_bound": float(max(f1s)),
            "median_prob_class0_val": float(va[va.label == 0].prob_scam.median()),
            "median_prob_class0_test": float(te[te.label == 0].prob_scam.median()),
            "median_prob_class1_val": float(va[va.label == 1].prob_scam.median()),
            "median_prob_class1_test": float(te[te.label == 1].prob_scam.median()),
        }
    jdump(out, MET / "posthoc_threshold_analysis.json")
    for k, v in out.items():
        print(f"{k:32s} thr={v['val_selected_threshold']:.3g} mF1@val={v['at_val_threshold']['macro_f1']:.3f} "
              f"mF1@0.5={v['at_0.5_posthoc']['macro_f1']:.3f} oracle={v['test_oracle_macro_f1_upper_bound']:.3f} "
              f"medP0 val/test={v['median_prob_class0_val']:.3f}/{v['median_prob_class0_test']:.3f}")
    return out


# ===========================================================================
# 9. LLM baselines (zero-shot and RAG few-shot), same splits and protocol
# ===========================================================================
def _user_env(name):
    v = __import__("os").environ.get(name)
    if not v and platform.system() == "Windows":  # value set with `setx` in another terminal
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
                v = winreg.QueryValueEx(k, name)[0]
        except OSError:
            v = None
    return v


def stage_llm(df, data, models, k_per_class=4):
    from src.llm_baseline import LLMClassifier, retrieve_examples

    y = df.label.to_numpy()
    texts = df.transcript_clean.tolist()
    emb = np.stack([t.mean(0) for t in data["text"]])
    splits = {"main": df.split.to_numpy()}
    for s in [1, 2, 3, 4, 5]:
        splits[f"repeat{s}"] = grouped_split(df.group.to_numpy(), y, seed=s, n_trials=5000)
    main_pred = {n: pd.read_csv(PRED / f"test_predictions_{n}.csv")
                 for n in ("proposed_multimodal", "text_only_roberta_head")}
    llm_dir = RES / "llm"
    rows, full = [], {}
    for model in models:
        clf = LLMClassifier(model, llm_dir / f"cache_{model}.jsonl", api_key=_user_env("OPENAI_API_KEY"))
        t0 = time.time()
        zs = clf.classify([(str(i), texts[i], None) for i in range(len(df))])
        p_zero = np.array([zs[str(i)]["prob"] for i in range(len(df))], dtype=float)
        for sname, sp in splits.items():
            tr, va, te = (np.where(sp == k)[0] for k in ("train", "val", "test"))
            ex = retrieve_examples(emb, texts, y, tr, np.r_[va, te], k_per_class=k_per_class)
            rr = clf.classify([(str(i), texts[i], ex[int(i)]) for i in np.r_[va, te]])
            p_rag = np.full(len(df), np.nan)
            for i in np.r_[va, te]:
                p_rag[i] = rr[str(i)]["prob"]
            for mode, p in (("zero-shot", p_zero), (f"RAG {2 * k_per_class}-shot", p_rag)):
                n_nan = int(np.isnan(p[np.r_[va, te]]).sum())
                pp = np.where(np.isnan(p), 0.5, p)
                thr = best_threshold(y[va], pp[va])
                m_val = metrics_at(y[te], pp[te], thr)
                m_nat = metrics_at(y[te], pp[te], 0.5)
                row = {"model": model, "mode": mode, "split": sname, "n_test": len(te), "unparsed": n_nan,
                       "val_roc_auc": roc_auc_score(y[va], pp[va]), "val_threshold": thr,
                       **{f"{k}": v for k, v in m_val.items()},
                       **{f"{k}@0.5": v for k, v in m_nat.items() if k not in ("roc_auc", "pr_auc", "pr_auc_class0")}}
                rows.append(row)
                tag = f"{model}_{mode.split()[0].lower().replace('-', '')}_{sname}"
                out = df.iloc[te][["file_name", "campaign", "scheme", "label", "ambiguous"]].copy()
                out["prob_scam"], out["threshold_val"] = pp[te], thr
                out.to_csv(llm_dir / f"pred_{tag}.csv", index=False)
                if sname == "main":
                    ci = bootstrap_ci(y[te], pp[te], thr, n_boot=2000, seed=0)
                    ci_nat = bootstrap_ci(y[te], pp[te], 0.5, n_boot=2000, seed=0)
                    comps = {}
                    for ref, rp in main_pred.items():
                        assert (rp.file_name.to_numpy() == df.iloc[te].file_name.to_numpy()).all()
                        comps[ref] = {k: paired_bootstrap_delta(y[te], rp.prob_scam.to_numpy(), float(rp.threshold.iloc[0]),
                                                                pp[te], thr, key=k) for k in ("macro_f1", "roc_auc")}
                    sch = (out.assign(correct=((pp[te] >= thr).astype(int) == out.label.to_numpy()))
                              .groupby(["scheme", "label"]).correct.agg(n="size", accuracy="mean").reset_index())
                    full[f"{model} | {mode}"] = {"test": m_val, "test_ci95": ci, "test_at_0.5": m_nat,
                                                 "test_at_0.5_ci95": ci_nat, "val_threshold": thr,
                                                 "paired_bootstrap_reference_minus_llm": comps,
                                                 "accuracy_by_scheme": sch.to_dict("records")}
            print(model, sname, "done", flush=True)
        recs = list(clf.cache.values())
        full[f"{model} | usage"] = {"requests_cached": len(recs),
                                    "prompt_tokens": int(sum(r.get("prompt_tokens") or 0 for r in recs)),
                                    "completion_tokens": int(sum(r.get("completion_tokens") or 0 for r in recs)),
                                    "median_latency_s": float(np.median([r["latency_s"] for r in recs])),
                                    "model_returned": sorted({str(r.get("model_returned")) for r in recs}),
                                    "wall_time_s": time.time() - t0}
    tab = pd.DataFrame(rows)
    tab.to_csv(MET / "llm_results.csv", index=False)
    jdump({"k_per_class": k_per_class, "results": full}, MET / "llm_results.json")
    rep = tab[tab.split != "main"].groupby(["model", "mode"])[["macro_f1", "macro_f1@0.5", "roc_auc", "pr_auc",
                                                               "recall_sensitivity", "specificity"]].agg(["mean", "std"])
    rep.round(3).to_csv(MET / "llm_repeated_splits.csv")
    fig_rows = []
    rob = pd.read_csv(MET / "robustness.csv")
    rob = rob[rob.analysis == "repeated_grouped_split"]
    ref = pd.read_csv(MET / "test_results_main.csv").set_index("model")
    for name, main_name in (("TF-IDF + LogReg", "TF-IDF + LogReg"), ("Audio-only", "Audio-only (WavLM + head)"),
                            ("Text-only", "Text-only (RoBERTa + head)"), ("Proposed multimodal", "Proposed multimodal")):
        fig_rows.append({"name": name, "kind": "fine-tuned", "split": "main",
                         **{k: float(ref.loc[main_name, k]) for k in ("roc_auc", "macro_f1")}})
        fig_rows += [{"name": name, "kind": "fine-tuned", "split": f"repeat{int(r.split_seed)}",
                      "roc_auc": r.roc_auc, "macro_f1": r.macro_f1} for r in rob[rob.model == name].itertuples()]
    for r in tab.itertuples():
        fig_rows.append({"name": f"{r.model.rsplit('-', 3)[0]} {r.mode}", "kind": "LLM", "split": r.split,
                         "roc_auc": r.roc_auc, "macro_f1": r.macro_f1})
    F.fig_llm_comparison(fig_rows, FIG)
    print(tab[tab.split == "main"][["model", "mode", "macro_f1", "macro_f1@0.5", "roc_auc", "pr_auc",
                                     "recall_sensitivity", "specificity", "unparsed"]].round(3))
    print(rep.round(3))
    return tab


# ===========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="+", default=["data", "features", "search", "final", "ablation",
                                                    "robustness", "analysis", "posthoc"])
    ap.add_argument("--llm-models", nargs="+", default=[], help="OpenAI models for the 'llm' stage")
    args = ap.parse_args()
    env = {"python": platform.python_version(), "torch": torch.__version__, "device": DEVICE,
           "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else None, "platform": platform.platform()}
    jdump(env, MET / "environment.json")
    timings = {}
    t = time.time()
    if "data" in args.stages or not (PROC / "recordings.csv").exists():
        stage_data()
    timings["data"] = time.time() - t
    df = pd.read_csv(PROC / "recordings.csv")
    t = time.time()
    if "features" in args.stages:
        stage_features(df)
    timings["features"] = time.time() - t
    data, _ = load_data(df)
    t = time.time()
    sel = stage_search(df, data) if "search" in args.stages else json.load(open(MET / "selected_config.json"))
    timings["search"] = time.time() - t
    runs = abl = rob = None
    if {"final", "ablation", "analysis"} & set(args.stages):
        t = time.time(); runs = stage_final(df, data, sel); timings["final"] = time.time() - t
    if "ablation" in args.stages:
        t = time.time(); abl = stage_ablation(df, data, sel, runs); timings["ablation"] = time.time() - t
    elif (MET / "ablation.csv").exists():
        abl = pd.read_csv(MET / "ablation.csv")
    if "robustness" in args.stages:
        t = time.time(); rob = stage_robustness(df, data, sel); timings["robustness"] = time.time() - t
    elif (MET / "robustness.csv").exists():
        rob = pd.read_csv(MET / "robustness.csv")
    if "analysis" in args.stages:
        t = time.time(); stage_analysis(df, data, sel, runs, abl, rob); timings["analysis"] = time.time() - t
    if "posthoc" in args.stages:
        stage_posthoc()
    if "llm" in args.stages:
        t = time.time(); stage_llm(df, data, args.llm_models); timings["llm"] = time.time() - t
    prev = json.load(open(MET / "timings.json")) if (MET / "timings.json").exists() else {}
    prev.update(timings)
    jdump(prev, MET / "timings.json")


if __name__ == "__main__":
    main()
