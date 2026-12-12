"""Dataset validation, labelling, leakage-aware grouping and splitting.

Produces ``data/processed/recordings.csv`` (one row per valid, labelled, de-duplicated
recording) plus a data-quality report. Nothing here looks at model outputs.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


from .ftc_labels import parse_all
from .labels import LABEL_NAMES, campaign_family, map_campaign
from .text_features import clean_transcript

ID_FROM_NAME = re.compile(r"^(\d+)_(?:normalized|left)\.wav$")
CAMPAIGN_FROM_NAME = re.compile(r"Robocall-*_*(.+?)_(?:normalized|left)\.wav$")


def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. validation
# ---------------------------------------------------------------------------
def validate_rows(meta: pd.DataFrame, root: Path) -> pd.DataFrame:
    import soundfile as sf

    recs = []
    for i, r in meta.iterrows():
        p = root / r["file_name"]
        rec = {"row": i, "exists": p.exists(), "readable": False, "sr": np.nan,
               "channels": np.nan, "duration_s": np.nan, "md5": None, "error": None}
        if rec["exists"]:
            try:
                info = sf.info(str(p))
                rec.update(sr=info.samplerate, channels=info.channels,
                           duration_s=info.frames / info.samplerate)
                rec["readable"] = info.frames > 0
                rec["md5"] = file_md5(p)
            except Exception as e:  # corrupted / unsupported
                rec["error"] = f"{type(e).__name__}: {e}"
        recs.append(rec)
    return pd.DataFrame(recs).set_index("row")


# ---------------------------------------------------------------------------
# 2. labels from the FTC letters
# ---------------------------------------------------------------------------
def assign_campaigns(meta: pd.DataFrame, pdf_dir: Path) -> pd.DataFrame:
    chart = parse_all(pdf_dir)
    base = meta["file_name"].str.replace(r"^.*/", "", regex=True)
    rid = base.str.extract(ID_FROM_NAME)[0]

    # several letters may list the same recording; keep the majority *label* and report conflicts
    def vote(g: pd.DataFrame):
        labs = [map_campaign(c)[1] for c in g["campaign"]]
        labs = [l for l in labs if l is not None]
        lab = Counter(labs).most_common(1)[0][0] if labs else None
        camp = next((c for c in g["campaign"] if map_campaign(c)[1] == lab), g["campaign"].iloc[0])
        return pd.Series({"campaign": camp, "n_chart_rows": len(g),
                          "label_conflict": len(set(labs)) > 1})

    by_id = chart.groupby("recording_id")[["campaign"]].apply(vote)
    out = pd.DataFrame(index=meta.index)
    out["recording_id"] = rid
    out["campaign"] = rid.map(by_id["campaign"])
    out["label_conflict"] = rid.map(by_id["label_conflict"]).fillna(False).astype(bool)
    out["label_source"] = np.where(out["campaign"].notna(), "ftc_attachment_a", None)

    fn_camp = base.str.extract(CAMPAIGN_FROM_NAME)[0]
    fn_camp = fn_camp.fillna(base.where(base.str.contains("scam|impers", case=False)))
    use_fn = out["campaign"].isna() & fn_camp.notna()
    out.loc[use_fn, "campaign"] = fn_camp[use_fn]
    out.loc[use_fn, "label_source"] = "ftc_published_filename"

    mapped = out["campaign"].map(lambda c: map_campaign(c) if isinstance(c, str) else (None, None, None))
    out["scheme"] = [m[0] for m in mapped]
    out["label"] = [m[1] for m in mapped]
    out["ambiguous"] = [m[2] for m in mapped]
    out["campaign_family"] = out["campaign"].map(lambda c: campaign_family(c) if isinstance(c, str) else None)
    return out


# ---------------------------------------------------------------------------
# 3. duplicates and leakage groups
# ---------------------------------------------------------------------------
class _DSU:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def near_duplicate_pairs(texts: list[str], threshold: float) -> list[tuple[int, int, float]]:
    from sklearn.feature_extraction.text import TfidfVectorizer

    X = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, sublinear_tf=True).fit_transform(texts)
    S = (X @ X.T).tocoo()
    return [(i, j, v) for i, j, v in zip(S.row, S.col, S.data) if i < j and v >= threshold]


def build_groups(df: pd.DataFrame, text_threshold: float = 0.8) -> tuple[np.ndarray, dict]:
    """Connected components over three kinds of edges:
    identical audio (MD5), near-duplicate transcripts (char TF-IDF cosine >= threshold),
    and identical campaign family (same ITG script family, phase suffix removed)."""
    n = len(df)
    dsu = _DSU(n)
    stats = Counter()
    for col, kind in (("md5", "audio_md5"), ("campaign_family", "campaign_family")):
        first = {}
        for i, v in enumerate(df[col].tolist()):
            if v is None or (isinstance(v, float) and np.isnan(v)):
                continue
            if v in first:
                dsu.union(i, first[v]); stats[kind] += 1
            else:
                first[v] = i
    for i, j, _ in near_duplicate_pairs(df["transcript_clean"].tolist(), text_threshold):
        if dsu.find(i) != dsu.find(j):
            stats["near_dup_transcript_merges"] += 1
        dsu.union(i, j)
    roots = [dsu.find(i) for i in range(n)]
    remap = {r: k for k, r in enumerate(dict.fromkeys(roots))}
    return np.array([remap[r] for r in roots]), dict(stats)


def grouped_split(groups: np.ndarray, y: np.ndarray, fracs=(0.70, 0.15, 0.15),
                  seed: int = 42, n_trials: int = 20000) -> np.ndarray:
    """Assign whole groups to train/val/test, searching random group orders for the one
    whose split sizes and positive rates are closest to the targets."""
    rng = np.random.default_rng(seed)
    gids = np.unique(groups)
    g_n = np.array([(groups == g).sum() for g in gids])
    g_pos = np.array([y[groups == g].sum() for g in gids])
    N, P = len(y), y.sum()
    target_n = np.array(fracs) * N
    target_rate = P / N
    best, best_cost = None, np.inf
    for _ in range(n_trials):
        order = rng.permutation(len(gids))
        assign = np.empty(len(gids), dtype=int)
        filled = np.zeros(3)
        for g in order:
            # put the group into the split that is currently furthest below its target
            k = int(np.argmax((target_n - filled) / target_n))
            assign[g] = k
            filled[k] += g_n[g]
        sizes = np.array([g_n[assign == k].sum() for k in range(3)])
        pos = np.array([g_pos[assign == k].sum() for k in range(3)])
        if (sizes == 0).any() or (pos == 0).any() or (pos == sizes).any():
            continue
        rate = pos / sizes
        # 1) split sizes close to the targets; 2) validation and test prevalence matched, so a
        # threshold chosen on validation transfers to test; 3) weak pull toward overall prevalence
        cost = (np.abs(sizes / N - np.array(fracs)).sum() + abs(rate[1] - rate[2])
                + 0.1 * np.abs(rate - target_rate).sum())
        if cost < best_cost:
            best, best_cost = assign.copy(), cost
    split_of_group = dict(zip(gids, best))
    return np.array([("train", "val", "test")[split_of_group[g]] for g in groups])


# ---------------------------------------------------------------------------
# 4. end-to-end
# ---------------------------------------------------------------------------
def build_dataset(raw_dir: Path, out_dir: Path, text_threshold: float = 0.8, seed: int = 42,
                  english_only: bool = True) -> tuple[pd.DataFrame, dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(raw_dir / "metadata.csv")
    report: dict = {"raw_rows": int(len(meta))}

    val = validate_rows(meta, raw_dir)
    df = meta.join(val)
    df["transcript_clean"] = df["transcript"].map(clean_transcript)
    df["transcript_words"] = df["transcript_clean"].str.split().str.len().fillna(0).astype(int)
    df = df.join(assign_campaigns(meta, raw_dir / "pdf_files"))

    q = {
        "rows": int(len(df)),
        "language_counts": df["language"].value_counts(dropna=False).to_dict(),
        "missing_audio_files": int((~df["exists"]).sum()),
        "unreadable_or_empty_audio": int((df["exists"] & ~df["readable"]).sum()),
        "missing_or_empty_transcripts": int((df["transcript_clean"].str.len() == 0).sum()),
        "duplicate_file_name_rows": int(df["file_name"].duplicated().sum()),
        "duplicate_audio_md5_rows": int(df["md5"].dropna().duplicated().sum()),
        "duplicate_exact_transcript_rows": int(df["transcript_clean"].duplicated().sum()),
        "sample_rates": {int(k): int(v) for k, v in df["sr"].dropna().value_counts().items()},
        "channels": {int(k): int(v) for k, v in df["channels"].dropna().value_counts().items()},
        "label_source_counts": df["label_source"].value_counts(dropna=False).to_dict(),
        "rows_without_campaign": int(df["campaign"].isna().sum()),
        "rows_campaign_unmapped": int((df["campaign"].notna() & df["label"].isna()).sum()),
        "rows_with_cross_letter_label_conflict": int(df["label_conflict"].sum()),
    }
    report["quality"] = q

    # ---- filtering (each step logged) ----------------------------------------
    steps = []
    def keep(mask, why):
        nonlocal df
        steps.append({"step": why, "removed": int((~mask).sum()), "remaining": int(mask.sum())})
        df = df[mask].copy()

    keep(df["exists"] & df["readable"], "missing/unreadable audio")
    keep(~df["file_name"].duplicated(), "duplicate metadata row (same file_name)")
    keep(~df["md5"].duplicated(), "identical audio content (MD5) - keep first")
    keep(df["transcript_clean"].str.len() > 0, "empty transcript")
    keep(df["label"].notna(), "no verifiable campaign label")
    keep(~df["label_conflict"], "conflicting labels across FTC letters")
    if english_only:
        keep(df["language"] == "en", "non-English (language filtering; English text encoder)")
    report["filtering"] = steps

    df["label"] = df["label"].astype(int)
    df["ambiguous"] = df["ambiguous"].astype(bool)
    df = df.reset_index(drop=True)
    groups, gstats = build_groups(df, text_threshold)
    df["group"] = groups
    df["split"] = grouped_split(groups, df["label"].to_numpy(), seed=seed)
    gs = pd.Series(groups).value_counts()
    report["grouping"] = {"text_threshold": text_threshold, "n_groups": int(len(gs)),
                          "largest_groups": gs.head(10).tolist(), "edge_stats": gstats}
    report["splits"] = {
        s: {"n": int((df.split == s).sum()), "positives": int(df[df.split == s].label.sum()),
            "groups": int(df[df.split == s].group.nunique())}
        for s in ("train", "val", "test")}
    # sanity: no group crosses splits
    assert (df.groupby("group").split.nunique() == 1).all()

    y = df["label"]
    report["class_distribution"] = {
        LABEL_NAMES[k]: {"count": int((y == k).sum()), "pct": float((y == k).mean() * 100)} for k in (0, 1)}
    report["imbalance_ratio_major_to_minor"] = float(y.value_counts().max() / y.value_counts().min())

    keep_cols = ["file_name", "recording_id", "language", "transcript_clean", "transcript_words",
                 "duration_s", "sr", "channels", "md5", "case_details", "case_pdf", "campaign",
                 "campaign_family", "scheme", "label", "ambiguous", "label_source", "group", "split"]
    df[keep_cols].to_csv(out_dir / "recordings.csv", index=False)
    meta.join(val).join(assign_campaigns(meta, raw_dir / "pdf_files")).to_csv(
        out_dir / "all_rows_with_validation.csv", index=False)
    with open(out_dir / "data_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)
    return df, report
