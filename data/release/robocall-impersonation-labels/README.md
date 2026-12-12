---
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

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25136466.svg)](https://doi.org/10.5281/zenodo.25136466)

Campaign-derived scam-risk labels for the
[NCSU Robocall Audio Dataset](https://github.com/wspr-ncsu/robocall-audio-dataset) (Prasad & Reaves, 2023),
pinned to upstream commit `5aa6f3bfa8563ce8c1c75ebf8a2271e6ff6b4272`.

The upstream dataset holds 1406 unique recordings of illegal robocalls that the FTC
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
   This yields 1352 table rows from 31 letters (`ftc_attachment_a_rows.csv`).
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
| `labels.csv` | 1406 | one row per unique upstream `file_name`: identifier, source, scheme, label, ambiguity, MD5 duplicate link, benchmark membership, exclusion reason, leakage group and split |
| `campaign_taxonomy.csv` | 142 | every campaign identifier with its scheme, label, matching rule and file counts |
| `labeling_rules.csv` | 29 | the ordered rules (first match wins) |
| `ftc_attachment_a_rows.csv` | 1352 | raw parsed Attachment A rows: record id, identifier, letter, page |
| `SHA256SUMS` | | checksums of the files above |

### Label summary (all 1406 files)

- Labelled: 1400 (impersonation_scam 1108, other_illegal_robocall 292); ambiguous: 78
- 142 distinct campaign identifiers in 20 schemes

| label_source | files |
|---|---|
| ftc_attachment_a | 1310 |
| ftc_published_filename | 90 |

### Benchmark subset and leakage-controlled split

`in_benchmark = True` marks the 1129 recordings used in the accompanying
experiments (907 impersonation_scam, 222 other_illegal_robocall).
The upstream audio contains many re-recordings of the same script, so recordings are
merged into 66 groups (`group`): connected components over identical audio (MD5),
near-duplicate transcripts (character 3–5-gram TF-IDF cosine ≥ 0.8) and campaign family.
The 70/15/15 split (`split`) is by group: no group crosses splits. A random split
over-states performance severely on this data. Please use the group column for any
other resampling.

| split | recordings | impersonation_scam | groups |
|---|---|---|---|
| train | 789 | 711 (90.1 %) | 18 |
| val | 171 | 99 (57.9 %) | 31 |
| test | 169 | 97 (57.4 %) | 17 |

Why recordings are excluded from the benchmark (`exclusion_reason`, first reason applies):

| reason | files |
|---|---|
| identical_audio_md5 | 236 |
| non_english | 37 |
| no_verifiable_campaign_label | 3 |
| conflicting_labels_across_letters | 1 |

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
@dataset{askarov_robocall_impersonation_labels_2026,
  author    = {Askarov, Kazbek},
  title     = {Robocall Impersonation Labels: campaign-derived scam-risk labels for the NCSU Robocall Audio Dataset},
  year      = {2026},
  version   = {1.0.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25136466},
  url       = {https://doi.org/10.5281/zenodo.25136466}
}

@techreport{robocallDatasetTechReport,
  author      = {Sathvik Prasad and Bradley Reaves},
  title       = {Robocall Audio from the FTC's Project Point of No Entry},
  institution = {North Carolina State University},
  year        = {2023},
  number      = {TR-2023-1}
}
```

Code that builds this release and the experiments that use it: https://github.com/kazbekaskarov/robocall-impersonation-risk
