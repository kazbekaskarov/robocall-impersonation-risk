"""IEEE-style figures (3.5 in single column / 7.16 in double column, 8 pt text).

Colour slots follow a CVD-validated categorical order; every multi-series plot also
uses a secondary encoding (line style / marker / hatch) so it survives greyscale print.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from sklearn.metrics import precision_recall_curve, roc_curve

SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
LINESTYLES = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1, 1, 1)), (0, (1, 1)), (0, (8, 2))]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
COL1, COL2 = 3.5, 7.16

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 8,
    "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "lines.linewidth": 1.4, "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=600)
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
def fig_architecture(out: Path, d_hidden: int, fusion: str, use_meta: bool = False):
    fig, ax = plt.subplots(figsize=(COL2, 2.6))
    ax.set_xlim(-1.5, 101.5); ax.set_ylim(0, 38); ax.axis("off")

    def box(x, y, w, h, text, fc="#ffffff", ec=INK2, bold=False, frozen=False):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8", fc=fc, ec=ec,
                           lw=0.8, ls="--" if frozen else "-")
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=6.6,
                fontweight="bold" if bold else "normal", color=INK, linespacing=1.15)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, lw=0.7, color=INK2))

    A, T, M = "#dbe9fa", "#fde3d6", "#d6f3ec"
    # audio branch
    box(0, 27, 11, 8, "Call audio\n(_left.wav,\n16 kHz mono)")
    box(14, 27, 12, 8, "10 s windows\n5 s hop\n(<=24 / call)", fc=A)
    box(29, 27, 13, 8, "WavLM-Base+\n(frozen)\n13 layers x 768", fc=A, frozen=True)
    box(45, 27, 12, 8, "Learned layer\nmix + proj.\n768 -> %d" % d_hidden, fc=A)
    box(60, 27, 12, 8, "Gated attention\npooling over\nwindows", fc=A)
    # text branch
    box(0, 15, 11, 8, "Transcript\n(cleaned,\nentities kept)")
    box(14, 15, 12, 8, "512-token\nchunks\n(stride 128)", fc=T)
    box(29, 15, 13, 8, "RoBERTa-base\n(frozen)\nlast-4 mean", fc=T, frozen=True)
    box(45, 15, 12, 8, "Projection\n768 -> %d" % d_hidden, fc=T)
    box(60, 15, 12, 8, "Gated attention\npooling over\nchunks", fc=T)
    # meta branch
    box(0, 3, 11, 8, "Call metadata\n(duration, rate,\nacoustics)")
    box(45, 3, 12, 8, "MLP\n10 -> %d" % d_hidden, fc=M)
    box(60, 3, 12, 8, "used (selected\non validation)" if use_meta else "ablation only\n(not selected)", fc=M if use_meta else "#f5f5f5")
    for y in (31, 19):
        arrow(11.5, y, 13.6, y); arrow(26.5, y, 28.6, y); arrow(42.5, y, 44.6, y); arrow(57.5, y, 59.6, y)
    arrow(11.5, 7, 44.6, 7); arrow(57.5, 7, 59.6, 7)
    fusion_txt = {"gated": "Gated fusion\nz = s(W[a;t])\nh = z*a+(1-z)*t\n[h; |a-t|; a*t]",
                  "concat": "Concatenation\n[a; t] -> MLP", "xattn": "Cross-modal\nTransformer\n(window <-> chunk\nattention, [CLS])"}[fusion]
    box(76, 13, 11, 14, fusion_txt, fc="#ece8fb", bold=False)
    arrow(72.5, 31, 75.6, 24); arrow(72.5, 19, 75.6, 19); arrow(72.5, 7, 75.6, 15)
    box(90, 15, 10, 10, "MLP +\nsoftmax\n\nP(imperson.\nscam)", fc="#ffffff", bold=False)
    arrow(87.5, 20, 89.6, 20)
    ax.text(29, 36.6, "dashed = frozen pretrained encoder (features cached once)", fontsize=6, color=INK2)
    save(fig, out, "fig1_architecture")


def fig_dataset(df, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.6), gridspec_kw={"width_ratios": [1, 1.7]})
    ax = axes[0]
    splits = ["train", "val", "test"]
    n0 = [((df.split == s) & (df.label == 0)).sum() for s in splits]
    n1 = [((df.split == s) & (df.label == 1)).sum() for s in splits]
    x = np.arange(3)
    ax.bar(x, n1, 0.6, color=SLOTS[1], label="impersonation scam", edgecolor="white", linewidth=1)
    ax.bar(x, n0, 0.6, bottom=n1, color=SLOTS[0], label="other illegal robocall", hatch="////",
           edgecolor="white", linewidth=1)
    for i in range(3):
        ax.text(x[i], n0[i] + n1[i] + 8, f"n={n0[i] + n1[i]}\n{100 * n1[i] / (n0[i] + n1[i]):.0f}% scam",
                ha="center", va="bottom", fontsize=6.5, color=INK)
    ax.set_xticks(x, ["Train", "Validation", "Test"])
    ax.set_ylabel("Recordings")
    ax.set_ylim(0, max(np.add(n0, n1)) * 1.25)
    ax.legend(loc="upper right", fontsize=6.5)
    ax.set_title("(a) Grouped split and class balance", loc="left")
    ax.grid(axis="x", visible=False)

    ax = axes[1]
    vc = df.groupby(["scheme", "label"]).size().reset_index(name="n").sort_values("n")
    colors = [SLOTS[1] if l == 1 else SLOTS[0] for l in vc.label]
    hatches = ["" if l == 1 else "////" for l in vc.label]
    bars = ax.barh(np.arange(len(vc)), vc.n, color=colors, edgecolor="white", linewidth=0.8, height=0.75)
    for b, h in zip(bars, hatches):
        b.set_hatch(h)
    ax.set_yticks(np.arange(len(vc)), [s.replace("_", " ") for s in vc.scheme], fontsize=6)
    for i, n in enumerate(vc.n):
        ax.text(n + 4, i, str(n), va="center", fontsize=6, color=INK)
    ax.set_xlabel("Recordings")
    ax.set_title("(b) Scheme category (from ITG campaign identifier)", loc="left")
    ax.grid(axis="y", visible=False)
    fig.tight_layout(w_pad=1.5)
    save(fig, out, "fig2_dataset_distribution")


def fig_durations(all_dur: np.ndarray, df, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.3), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    bins = np.logspace(np.log10(max(0.5, all_dur.min())), np.log10(all_dur.max()), 40)
    ax.hist(all_dur, bins=bins, color=SLOTS[2], edgecolor="white", linewidth=0.5)
    ax.set_xscale("log")
    for q, ls in ((np.median(all_dur), "--"), (np.mean(all_dur), ":")):
        ax.axvline(q, color=INK, lw=0.9, ls=ls)
    ax.text(0.98, 0.95, f"- - median {np.median(all_dur):.1f} s\n.... mean {np.mean(all_dur):.1f} s\n"
            f"range {all_dur.min():.1f}-{all_dur.max():.0f} s", transform=ax.transAxes, ha="right", va="top",
            fontsize=6.5, bbox={"fc": "white", "ec": "none", "pad": 1.5})
    ax.set_xlabel("Recording duration (s, log scale)")
    ax.set_ylabel("Recordings")
    ax.set_title(f"(a) All {len(all_dur)} readable recordings", loc="left")
    ax = axes[1]
    data = [df[df.label == 1].duration_s.values, df[df.label == 0].duration_s.values]
    bp = ax.boxplot(data, vert=False, widths=0.55, patch_artist=True, showfliers=True,
                    flierprops={"marker": "o", "markersize": 2, "markerfacecolor": INK2, "markeredgewidth": 0})
    for patch, c, h in zip(bp["boxes"], (SLOTS[1], SLOTS[0]), ("", "////")):
        patch.set(facecolor=c, edgecolor=INK2, linewidth=0.6, hatch=h)
    for k in ("medians",):
        for l in bp[k]:
            l.set(color=INK, linewidth=1)
    ax.set_xscale("log")
    ax.set_yticks([1, 2], ["impersonation\nscam", "other illegal\nrobocall"])
    ax.set_xlabel("Duration (s, log scale)")
    ax.set_title("(b) By class (analysis set)", loc="left")
    fig.tight_layout(w_pad=1.5)
    save(fig, out, "fig3_duration_distribution")


def fig_model_comparison(rows, out: Path, keys=("macro_f1", "roc_auc", "recall_sensitivity")):
    """rows: list of dicts {name, <key>, <key>_lo, <key>_hi}."""
    names = [r["name"] for r in rows]
    fig, axes = plt.subplots(1, len(keys), figsize=(COL2, 0.32 * len(rows) + 0.7), sharey=True)
    labels = {"macro_f1": "Macro-F1", "roc_auc": "ROC-AUC", "recall_sensitivity": "Sensitivity (scam recall)",
              "pr_auc": "PR-AUC", "balanced_accuracy": "Balanced accuracy"}
    y = np.arange(len(rows))[::-1]
    for ax, k in zip(axes, keys):
        v = np.array([r[k] for r in rows]); lo = np.array([r[f"{k}_lo"] for r in rows]); hi = np.array([r[f"{k}_hi"] for r in rows])
        for i in range(len(rows)):
            c = SLOTS[1] if rows[i].get("proposed") else SLOTS[0]
            ax.plot([lo[i], hi[i]], [y[i], y[i]], color=c, lw=1.6, solid_capstyle="round")
            ax.plot(v[i], y[i], marker="D" if rows[i].get("proposed") else "o", color=c, ms=5,
                    markeredgecolor="white", markeredgewidth=0.8)
            ax.text(hi[i] + 0.01, y[i], f"{v[i]:.2f}", va="center", fontsize=6, color=INK)
        ax.set_title(labels.get(k, k))
        ax.set_xlim(max(0, lo.min() - 0.08), 1.08)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, names)
    fig.text(0.99, -0.01, "Points: test-set estimate; bars: 95% bootstrap CI (2,000 resamples).",
             ha="right", fontsize=6, color=INK2)
    fig.tight_layout(w_pad=0.8)
    save(fig, out, "fig4_model_comparison")


def fig_confusion(cm: np.ndarray, out: Path, title: str):
    fig, ax = plt.subplots(figsize=(COL1 * 0.8, COL1 * 0.7))
    pct = cm / cm.sum(1, keepdims=True)
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    names = ["Other illegal\nrobocall", "Impersonation\nscam"]
    tag = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{tag[i][j]} = {cm[i, j]}\n({100 * pct[i, j]:.1f}% of row)", ha="center", va="center",
                    fontsize=7, color="white" if pct[i, j] > 0.55 else INK)
    ax.set_xticks([0, 1], names); ax.set_yticks([0, 1], names)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, fontsize=7)
    save(fig, out, "fig5_confusion_matrix")


def _curves(models, out, name, kind):
    fig, ax = plt.subplots(figsize=(COL1, COL1 * 0.9))
    for k, (label, y, p, val) in enumerate(models):
        if kind == "roc":
            x_, y_, _ = roc_curve(y, p)
            lab = f"{label} (AUC {val:.2f})"
        else:
            y_, x_, _ = precision_recall_curve(y, p)
            lab = f"{label} (AP {val:.2f})"
        ax.plot(x_, y_, color=SLOTS[k % 8], ls=LINESTYLES[k % 8], lw=1.3 if k else 1.8, label=lab,
                drawstyle="steps-post" if kind == "pr" else "default")
    if kind == "roc":
        ax.plot([0, 1], [0, 1], color=INK2, lw=0.6, ls=":")
        ax.set_xlabel("False positive rate (1 - specificity)"); ax.set_ylabel("True positive rate (sensitivity)")
        ax.legend(loc="lower right", fontsize=6)
    else:
        prev = models[0][1].mean()
        ax.axhline(prev, color=INK2, lw=0.6, ls=":")
        ax.text(0.02, prev - 0.04, f"prevalence {prev:.2f}", fontsize=6, color=INK2)
        ax.set_xlabel("Recall (sensitivity)"); ax.set_ylabel("Precision")
        ax.legend(loc="lower left", fontsize=6)
    ax.set_xlim(-0.01, 1.01); ax.set_ylim(-0.01 if kind == "roc" else 0, 1.01)
    save(fig, out, name)


def fig_roc(models, out):
    _curves(models, out, "fig6_roc_curves", "roc")


def fig_pr(models, out):
    _curves(models, out, "fig7_pr_curves", "pr")


def fig_ablation(rows, out: Path, ref_name: str, key="macro_f1", key2="roc_auc"):
    """Dot + 95% CI per variant, grouped; dashed line = full proposed model."""
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 0.2 * len(rows) + 0.75), sharey=True)
    groups = list(dict.fromkeys(r["group"] for r in rows))
    # y positions with a gap between groups
    ys, y, prev = [], 0.0, None
    for r in rows:
        if prev is not None and r["group"] != prev:
            y += 0.6
        ys.append(y); y += 1; prev = r["group"]
    ys = -np.array(ys)
    for ax, k, lab in ((axes[0], key, "Macro-F1 (test, threshold from validation)"), (axes[1], key2, "ROC-AUC (test)")):
        ref = next(r[k] for r in rows if r["name"] == ref_name)
        lo_all = min(r[f"{k}_lo"] for r in rows)
        for i, r in enumerate(rows):
            gi = groups.index(r["group"])
            c = SLOTS[gi % 8]
            is_ref = r["name"] == ref_name
            ax.plot([r[f"{k}_lo"], r[f"{k}_hi"]], [ys[i]] * 2, color=c, lw=1.4, solid_capstyle="round")
            ax.plot(r[k], ys[i], MARKERS[gi % 8], color=c, ms=4.5, markeredgecolor="white", markeredgewidth=0.6)
            ax.text(1.005, ys[i], f"{r[k]:.3f} ({r[k] - ref:+.3f})", transform=ax.get_yaxis_transform(),
                    va="center", fontsize=5.8, color=INK, fontweight="bold" if is_ref else "normal")
        ax.axvline(ref, color=INK, lw=0.6, ls="--")
        ax.set_xlim(max(0.0, lo_all - 0.03), 1.0)
        ax.set_xlabel(lab)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(ys, [r["name"] for r in rows], fontsize=6.3)
    # group labels on the left margin
    for g in groups:
        yy = [ys[i] for i, r in enumerate(rows) if r["group"] == g]
        axes[0].annotate(g, xy=(0, (max(yy) + min(yy)) / 2), xycoords=("figure fraction", "data"),
                         xytext=(2, 0), textcoords="offset points", rotation=90, va="center", ha="left",
                         fontsize=6.5, color=SLOTS[groups.index(g) % 8], fontweight="bold")
    fig.text(0.99, -0.01, "Dashed line / bold: full proposed model; value (difference to it); bars: 95% bootstrap CI; 5-seed ensembles.",
             ha="right", fontsize=6, color=INK2)
    fig.tight_layout(w_pad=4.5, rect=(0.03, 0, 1, 1))
    save(fig, out, "fig8_ablation")


def fig_token_attributions(pos, neg, out: Path):
    """pos/neg: lists of (ngram, mean attribution, count)."""
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.8))
    for ax, items, c, title in ((axes[0], pos, SLOTS[1], "(a) Push toward impersonation scam"),
                                (axes[1], neg, SLOTS[0], "(b) Push toward other illegal robocall")):
        items = items[::-1]
        ax.barh(np.arange(len(items)), [abs(v) for _, v, _ in items], color=c, height=0.7, edgecolor="white",
                hatch="" if c == SLOTS[1] else "////")
        ax.set_yticks(np.arange(len(items)), [f'"{w}" (n={n})' for w, _, n in items], fontsize=6.3)
        ax.set_xlabel("|mean Integrated-Gradients attribution|")
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
    fig.tight_layout(w_pad=1.5)
    save(fig, out, "fig9_text_attributions")


def fig_leakage(rows, out: Path):
    """rows: dicts {split_strategy, model, macro_f1, roc_auc}"""
    strategies = list(dict.fromkeys(r["split_strategy"] for r in rows))
    models = list(dict.fromkeys(r["model"] for r in rows))
    fig, ax = plt.subplots(figsize=(COL1, 2.2))
    w = 0.8 / len(models)
    x = np.arange(len(strategies))
    for k, m in enumerate(models):
        v = [next(r["macro_f1"] for r in rows if r["model"] == m and r["split_strategy"] == s) for s in strategies]
        sd = [next(r.get("macro_f1_sd", 0) for r in rows if r["model"] == m and r["split_strategy"] == s) for s in strategies]
        ax.bar(x + (k - (len(models) - 1) / 2) * w, v, w * 0.92, yerr=sd, color=SLOTS[k], label=m,
               hatch=["", "////", "...."][k % 3], edgecolor="white", error_kw={"lw": 0.7, "capsize": 1.5})
    ax.set_xticks(x, strategies, fontsize=6.5)
    ax.set_ylabel("Macro-F1 (held-out)")
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=6, ncol=len(models), loc="upper center", bbox_to_anchor=(0.5, 1.15))
    ax.grid(axis="x", visible=False)
    save(fig, out, "fig10_leakage_analysis")


def fig_acoustic_corr(corr_rows, out: Path):
    """corr_rows: list of (feature, rho_all, rho_within_scam, rho_within_other)"""
    fig, ax = plt.subplots(figsize=(COL1, 2.4))
    y = np.arange(len(corr_rows))[::-1]
    for k, (lab, idx) in enumerate((("all test calls", 1), ("within scam", 2), ("within other", 3))):
        ax.plot([r[idx] for r in corr_rows], y + (k - 1) * 0.2, MARKERS[k], color=SLOTS[k], ms=4.5, ls="none", label=lab)
    ax.axvline(0, color=INK2, lw=0.6)
    ax.set_yticks(y, [r[0].replace("_", " ") for r in corr_rows], fontsize=6.5)
    ax.set_xlabel("Spearman rho with predicted P(scam)")
    ax.legend(fontsize=6, loc="lower right")
    ax.grid(axis="y", visible=False)
    save(fig, out, "fig11_acoustic_correlations")


def fig_llm_comparison(rows, out: Path, keys=("roc_auc", "macro_f1")):
    """rows: dicts {name, kind ('fine-tuned'|'LLM'), split, <keys>}; split 'main' or 'repeatN'."""
    names = list(dict.fromkeys(r["name"] for r in rows))
    labels = {"roc_auc": "ROC-AUC", "macro_f1": "Macro-F1 (val threshold)"}
    y = np.arange(len(names))[::-1]
    fig, axes = plt.subplots(1, len(keys), figsize=(COL2, 0.3 * len(names) + 0.8), sharey=True)
    for ax, k in zip(axes, keys):
        for i, n in enumerate(names):
            rr = [r for r in rows if r["name"] == n]
            llm = rr[0]["kind"] == "LLM"
            c = SLOTS[1] if llm else SLOTS[0]
            rep = np.array([r[k] for r in rr if r["split"] != "main"])
            ax.scatter(rep, np.full(len(rep), y[i]) + 0.12, s=7, color=c, alpha=0.55, lw=0, zorder=2)
            m, sd = rep.mean(), rep.std(ddof=1)
            ax.plot([m - sd, m + sd], [y[i] + 0.12] * 2, color=c, lw=1.4, solid_capstyle="round", zorder=3)
            ax.plot(m, y[i] + 0.12, marker="s" if llm else "o", ms=5, color=c, markeredgecolor="white",
                    markeredgewidth=0.8, zorder=4)
            main = [r[k] for r in rr if r["split"] == "main"]
            if main:
                ax.plot(main[0], y[i] - 0.2, marker="D", ms=4, mfc="white", mec=c, mew=1.0, zorder=4)
            ax.text(1.005, y[i] + 0.12, f"{m:.2f}", va="center", fontsize=6, color=INK,
                    transform=ax.get_yaxis_transform())
        ax.set_title(labels.get(k, k))
        ax.set_xlim(0.3, 1.0)
        ax.grid(axis="y", visible=False)
        sep = sum(1 for n in names if next(r for r in rows if r["name"] == n)["kind"] != "LLM")
        ax.axhline(y[sep - 1] - 0.5, color=INK2, lw=0.5, ls=":")
    axes[0].set_yticks(y, names)
    fig.text(0.99, -0.02, "Filled: mean ± SD over 5 repeated grouped splits (dots: individual splits); "
             "open diamond: main split. Blue: fine-tuned heads; orange: LLM.", ha="right", fontsize=6, color=INK2)
    fig.tight_layout(w_pad=1.6)
    save(fig, out, "fig12_llm_vs_finetuned")
