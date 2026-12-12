"""Build the stand-alone label release (Zenodo / Hugging Face) from the processed data.

The release holds labels and provenance only, keyed by the upstream ``file_name``; audio and
transcripts stay in the upstream NCSU repository. Every number in the generated dataset card
is computed here from the files that ship with it.

    python -m src.release data/raw data/processed data/release/robocall-impersonation-labels
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from datetime import date
from pathlib import Path

import pandas as pd

from .download import DATASET_COMMIT
from .ftc_labels import parse_all
from .labels import LABEL_NAMES, RULES, map_campaign

VERSION = "1.0.0"
TITLE = "Robocall Impersonation Labels: campaign-derived scam-risk labels for the NCSU Robocall Audio Dataset"
AUTHOR = {"family": "Askarov", "given": "Kazbek"}
REPO = "https://github.com/kazbekaskarov/robocall-impersonation-risk"
UPSTREAM = "https://github.com/wspr-ncsu/robocall-audio-dataset"


def _rule_of(campaign: str) -> str | None:
    for p, _, _, _ in RULES:
        if re.search(p, campaign, re.I):
            return p
    return None


def exclusion_reasons(rows: pd.DataFrame, bench: pd.DataFrame) -> pd.Series:
    """Re-trace the filtering order of ``build_dataset`` for every metadata row."""
    reason = pd.Series(None, index=rows.index, dtype=object)

    def mark(mask, why):
        m = mask & reason.isna()
        reason[m] = why

    ok = rows["exists"] & rows["readable"]
    mark(~ok, "missing_or_unreadable_audio")
    mark(rows["file_name"].duplicated(), "duplicate_metadata_row")
    mark(rows["md5"].duplicated() & rows["md5"].notna(), "identical_audio_md5")
    mark(rows["transcript"].fillna("").str.strip().str.len() == 0, "empty_transcript")
    mark(rows["label"].isna(), "no_verifiable_campaign_label")
    mark(rows["label_conflict"].astype(bool), "conflicting_labels_across_letters")
    mark(rows["language"] != "en", "non_english")
    inb = rows["file_name"].isin(bench["file_name"]) & ~rows["file_name"].duplicated()
    assert (inb == reason.isna()).all(), "exclusion trace disagrees with recordings.csv"
    return reason


def build(raw: Path, proc: Path, out: Path, doi: str | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    rows = pd.read_csv(proc / "all_rows_with_validation.csv")
    bench = pd.read_csv(proc / "recordings.csv")
    rows["exclusion_reason"] = exclusion_reasons(rows, bench)

    first_by_md5 = rows.dropna(subset=["md5"]).drop_duplicates("md5").set_index("md5")["file_name"]
    rows["duplicate_of"] = rows["md5"].map(first_by_md5)
    rows.loc[rows["duplicate_of"] == rows["file_name"], "duplicate_of"] = None

    b = bench.set_index("file_name")
    lab = rows.drop_duplicates("file_name").copy()
    lab["in_benchmark"] = lab["file_name"].isin(b.index)
    lab["group"] = lab["file_name"].map(b["group"]).astype("Int64")
    lab["split"] = lab["file_name"].map(b["split"])
    lab["label"] = lab["label"].astype("Int64")
    lab["recording_id"] = lab["recording_id"].astype("Int64")
    lab["label_name"] = lab["label"].map(lambda v: LABEL_NAMES.get(int(v)) if pd.notna(v) else None)
    lab = lab.rename(columns={"campaign": "itg_campaign_identifier", "sr": "sample_rate_hz",
                              "label_conflict": "cross_letter_label_conflict", "md5": "audio_md5"})
    cols = ["file_name", "recording_id", "language", "case_details", "case_pdf",
            "itg_campaign_identifier", "label_source", "scheme", "label", "label_name", "ambiguous",
            "campaign_family", "cross_letter_label_conflict", "audio_md5", "duplicate_of",
            "duration_s", "sample_rate_hz", "in_benchmark", "exclusion_reason", "group", "split"]
    lab = lab[cols].sort_values("file_name").reset_index(drop=True)
    lab["duration_s"] = lab["duration_s"].round(3)
    lab.to_csv(out / "labels.csv", index=False, lineterminator="\n")

    tax = (lab.dropna(subset=["itg_campaign_identifier"])
              .groupby("itg_campaign_identifier")
              .agg(n_files=("file_name", "size"), n_benchmark=("in_benchmark", "sum"))
              .reset_index())
    m = tax["itg_campaign_identifier"].map(map_campaign)
    tax["scheme"] = [x[0] for x in m]
    tax["label"] = pd.array([x[1] for x in m], dtype="Int64")
    tax["label_name"] = tax["label"].map(lambda v: LABEL_NAMES.get(int(v)) if pd.notna(v) else None)
    tax["ambiguous"] = [x[2] for x in m]
    tax["matched_rule"] = tax["itg_campaign_identifier"].map(_rule_of)
    tax.sort_values(["label", "scheme", "itg_campaign_identifier"]).to_csv(
        out / "campaign_taxonomy.csv", index=False, lineterminator="\n")

    pd.DataFrame(RULES, columns=["pattern", "scheme", "label", "ambiguous"]).rename_axis(
        "priority").reset_index().to_csv(out / "labeling_rules.csv", index=False, lineterminator="\n")

    chart = parse_all(raw / "pdf_files")
    chart = chart.rename(columns={"campaign": "itg_campaign_identifier", "pdf": "letter_pdf"})
    chart.to_csv(out / "ftc_attachment_a_rows.csv", index=False, lineterminator="\n")

    stats = _stats(lab, tax, chart)
    (out / "README.md").write_text(_card(stats, doi), encoding="utf-8", newline="\n")
    (out / "CITATION.cff").write_text(_cff(doi), encoding="utf-8", newline="\n")
    (out / "LICENSE").write_text(_license(), encoding="utf-8", newline="\n")
    (out / ".zenodo.json").write_text(json.dumps(_zenodo(stats), indent=2), encoding="utf-8", newline="\n")
    with open(out / "SHA256SUMS", "w", encoding="utf-8", newline="\n") as f:
        for p in sorted(out.iterdir()):
            if p.is_file() and p.name != "SHA256SUMS" and not p.name.startswith("."):
                f.write(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n")
    return stats


def _stats(lab, tax, chart) -> dict:
    bm = lab[lab.in_benchmark]
    return {
        "files": len(lab), "labelled": int(lab.label.notna().sum()),
        "label_counts": {LABEL_NAMES[k]: int((lab.label == k).sum()) for k in (0, 1)},
        "ambiguous": int((lab.ambiguous == True).sum()),  # noqa: E712
        "source_counts": lab.label_source.value_counts().to_dict(),
        "campaigns": len(tax), "schemes": int(tax.scheme.nunique()),
        "chart_rows": len(chart), "letters": int(chart.letter_pdf.nunique()),
        "benchmark": len(bm),
        "bench_counts": {LABEL_NAMES[k]: int((bm.label == k).sum()) for k in (0, 1)},
        "groups": int(bm.group.nunique()),
        "splits": {s: {"n": int((bm.split == s).sum()), "pos": int(bm[bm.split == s].label.sum()),
                       "groups": int(bm[bm.split == s].group.nunique())}
                   for s in ("train", "val", "test")},
        "exclusions": lab.exclusion_reason.value_counts().to_dict(),
    }


def _card(s: dict, doi: str | None = None) -> str:
    lc, bc, sp = s["label_counts"], s["bench_counts"], s["splits"]
    excl = "\n".join(f"| {k} | {v} |" for k, v in s["exclusions"].items())
    src = "\n".join(f"| {k} | {v} |" for k, v in s["source_counts"].items())
    split_rows = "\n".join(
        f"| {k} | {v['n']} | {v['pos']} ({100 * v['pos'] / v['n']:.1f} %) | {v['groups']} |"
        for k, v in sp.items())
    return f"""---
license: cc-by-4.0
language:
- en
- zh
pretty_name: Robocall Impersonation Labels
task_categories:
- audio-classification
- text-classification
tags:
- robocall
- fraud-detection
- scam-detection
- impersonation
- telephony
- ftc
size_categories:
- 1K<n<10K
configs:
- config_name: labels
  data_files: labels.csv
  default: true
- config_name: campaign_taxonomy
  data_files: campaign_taxonomy.csv
- config_name: ftc_attachment_a_rows
  data_files: ftc_attachment_a_rows.csv
---

# Robocall Impersonation Labels

{f"[![DOI](https://zenodo.org/badge/DOI/{doi}.svg)](https://doi.org/{doi})" + chr(10) + chr(10) if doi else ""}Campaign-derived scam-risk labels for the
[NCSU Robocall Audio Dataset]({UPSTREAM}) (Prasad & Reaves, 2023),
pinned to upstream commit `{DATASET_COMMIT}`.

The upstream dataset holds {s['files']} unique recordings of illegal robocalls that the FTC
cited in *Project Point of No Entry* letters. It contains no legitimate calls, so it cannot
support a "fraud vs. legitimate" task. This release adds a label that the source material
does support: whether the Industry Traceback Group (ITG) campaign identifier attached to a
recording describes **impersonation** (a government agency, a legal body or a named
company) or **another illegal robocall** (telemarketing offers, informational or test calls).

This release contains labels and provenance only. Audio and transcripts stay in the
upstream repository; join on `file_name`.

## How the labels were made

1. **Campaign identifiers.** Each FTC letter lists, in Attachment A, the traceback record
   for every cited call together with an ITG "Robocall Campaign Identifier". The record
   number equals the numeric prefix of the upstream audio file name. The tables were parsed
   at character level with `pdfplumber`, because long identifiers overflow their cells.
   This yields {s['chart_rows']} table rows from {s['letters']} letters (`ftc_attachment_a_rows.csv`).
   Where a recording is not in any table but the FTC-published file name carries the
   campaign, the file name is used (`label_source = ftc_published_filename`).
2. **Rule mapping.** An ordered list of regular expressions (`labeling_rules.csv`) maps
   each identifier to a fine-grained scheme and a binary label. The rules were fixed before
   any model was trained and never revised from model output.
3. **Ambiguity flag.** `ambiguous = True` marks identifiers whose class is an interpretation
   rather than explicit in the identifier (e.g. order alerts without a brand name).
4. **Conflicts.** A recording listed in several letters takes the majority label. If the
   letters disagree, `cross_letter_label_conflict = True` and the recording is excluded
   from the benchmark.

| label | label_name | meaning |
|---|---|---|
| 1 | impersonation_scam | the identifier says the caller poses as a government agency, a law-enforcement or legal body, or a named company or brand (including fake order and account alerts) |
| 0 | other_illegal_robocall | unsolicited offers (warranties, credit-card rates, debt or student-loan relief, solar, discounts, travel, insurance) and informational or test calls; illegal, but not impersonation by identifier |

Label 0 is **not** "legitimate". Every recording in the source dataset is an illegal call.

## Contents

| file | rows | description |
|---|---|---|
| `labels.csv` | {s['files']} | one row per unique upstream `file_name`: identifier, source, scheme, label, ambiguity, MD5 duplicate link, benchmark membership, exclusion reason, leakage group and split |
| `campaign_taxonomy.csv` | {s['campaigns']} | every campaign identifier with its scheme, label, matching rule and file counts |
| `labeling_rules.csv` | {len(RULES)} | the ordered rules (first match wins) |
| `ftc_attachment_a_rows.csv` | {s['chart_rows']} | raw parsed Attachment A rows: record id, identifier, letter, page |
| `SHA256SUMS` | | checksums of the files above |

### Label summary (all {s['files']} files)

- Labelled: {s['labelled']} (impersonation_scam {lc['impersonation_scam']}, other_illegal_robocall {lc['other_illegal_robocall']}); ambiguous: {s['ambiguous']}
- {s['campaigns']} distinct campaign identifiers in {s['schemes']} schemes

| label_source | files |
|---|---|
{src}

### Benchmark subset and leakage-controlled split

`in_benchmark = True` marks the {s['benchmark']} recordings used in the accompanying
experiments ({bc['impersonation_scam']} impersonation_scam, {bc['other_illegal_robocall']} other_illegal_robocall).
The upstream audio contains many re-recordings of the same script, so recordings are
merged into {s['groups']} groups (`group`): connected components over identical audio (MD5),
near-duplicate transcripts (character 3–5-gram TF-IDF cosine ≥ 0.8) and campaign family.
The 70/15/15 split (`split`) is by group: no group crosses splits. A random split
over-states performance severely on this data. Please use the group column for any
other resampling.

| split | recordings | impersonation_scam | groups |
|---|---|---|---|
{split_rows}

Why recordings are excluded from the benchmark (`exclusion_reason`, first reason applies):

| reason | files |
|---|---|
{excl}

## Limitations

- The labels describe the *campaign identifier* assigned by the ITG, not a manual reading
  of each call. A small number of identifiers are clipped inside the source PDFs.
- The boundary between brand-named offers (e.g. discount offers naming a TV provider) and
  brand impersonation is a judgement call; such identifiers are kept in class 0 and
  documented in `campaign_taxonomy.csv`.
- The classes are imbalanced: the largest campaign families (Social Security / legal
  threats and Amazon) are impersonation campaigns.
- The source covers only calls cited in FTC Project Point of No Entry letters. It is not a
  random sample of telephone traffic.

## Licence

Labels, taxonomy and documentation: CC BY 4.0. The upstream audio and metadata are in the
public domain (see the upstream README); the FTC letters are U.S. government works.

## Citation

Please cite this release and the upstream dataset:

```bibtex
@dataset{{askarov_robocall_impersonation_labels_{date.today().year},
  author    = {{Askarov, Kazbek}},
  title     = {{{TITLE}}},
  year      = {{{date.today().year}}},
  version   = {{{VERSION}}},
  publisher = {{Zenodo}},
  {f"doi       = {{{doi}}}," + chr(10) + "  " if doi else ""}url       = {{{f"https://doi.org/{doi}" if doi else REPO}}}
}}

@techreport{{robocallDatasetTechReport,
  author      = {{Sathvik Prasad and Bradley Reaves}},
  title       = {{Robocall Audio from the FTC's Project Point of No Entry}},
  institution = {{North Carolina State University}},
  year        = {{2023}},
  number      = {{TR-2023-1}}
}}
```

Code that builds this release and the experiments that use it: {REPO}
"""


def _cff(doi: str | None = None) -> str:
    return f"""cff-version: 1.2.0
message: "If you use these labels, please cite this dataset and the upstream NCSU Robocall Audio Dataset."
type: dataset
title: "{TITLE}"
version: "{VERSION}"
date-released: "{date.today().isoformat()}"
license: CC-BY-4.0
authors:
  - family-names: "{AUTHOR['family']}"
    given-names: "{AUTHOR['given']}"
{f'doi: "{doi}"' + chr(10) if doi else ""}repository-code: "{REPO}"
keywords: [robocall, fraud detection, scam detection, impersonation, FTC]
references:
  - type: report
    title: "Robocall Audio from the FTC's Project Point of No Entry"
    authors:
      - family-names: Prasad
        given-names: Sathvik
      - family-names: Reaves
        given-names: Bradley
    institution:
      name: North Carolina State University
    number: "TR-2023-1"
    year: 2023
    url: "{UPSTREAM}"
"""


def _license() -> str:
    return f"""Robocall Impersonation Labels v{VERSION}
Copyright (c) {date.today().year} Kazbek Askarov

The labels, campaign taxonomy, labelling rules, parsed table rows and documentation in this
release are licensed under the Creative Commons Attribution 4.0 International licence
(CC BY 4.0): https://creativecommons.org/licenses/by/4.0/legalcode

The upstream NCSU Robocall Audio Dataset ({UPSTREAM}) is in the public domain.
The FTC Project Point of No Entry letters are works of the U.S. government.
"""


def _zenodo(s: dict) -> dict:
    return {
        "title": TITLE,
        "upload_type": "dataset",
        "version": VERSION,
        "publication_date": date.today().isoformat(),
        "creators": [{"name": f"{AUTHOR['family']}, {AUTHOR['given']}"}],
        "license": "cc-by-4.0",
        "access_right": "open",
        "keywords": ["robocall", "fraud detection", "scam detection", "impersonation",
                     "telephony", "FTC", "audio", "speech"],
        "description": (
            f"<p>Campaign-derived scam-risk labels for the {s['files']} unique recordings of the NCSU "
            f"Robocall Audio Dataset (upstream commit {DATASET_COMMIT}). Each recording is linked to "
            "the Industry Traceback Group campaign identifier listed in Attachment A of the FTC "
            "Project Point of No Entry letter that cites it. Fixed rules map that identifier to "
            "<em>impersonation_scam</em> or <em>other_illegal_robocall</em>; the source has no "
            "legitimate calls, and class 0 is not legitimate.</p>"
            f"<p>The release includes {s['labelled']} labelled files, a taxonomy of {s['campaigns']} "
            f"campaign identifiers, the ordered labelling rules, {s['chart_rows']} parsed table rows, and a "
            f"leakage-controlled grouped 70/15/15 split of the {s['benchmark']}-recording English benchmark "
            f"({s['groups']} groups over identical audio, near-duplicate transcripts and campaign family). "
            "Labels and provenance only; audio and transcripts remain upstream.</p>"),
        "related_identifiers": [
            {"identifier": UPSTREAM, "relation": "isDerivedFrom", "resource_type": "dataset"},
            {"identifier": REPO, "relation": "isSupplementedBy", "resource_type": "software"},
        ],
        "notes": "Labels describe the ITG campaign identifier, not a manual review of each call.",
    }


if __name__ == "__main__":
    raw, proc, out = (Path(a) for a in sys.argv[1:4])
    doi = sys.argv[4] if len(sys.argv) > 4 else None
    print(json.dumps(build(raw, proc, out, doi), indent=2, default=str))
