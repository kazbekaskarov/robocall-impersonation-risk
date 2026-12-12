# Multimodal Impersonation-Scam Risk Classification on the Robocall Audio Dataset — Experimental Report

Every number below was produced by `run_experiment.py` on the hardware listed in §C and can be found in
`results/metrics/` (file names given in brackets). Nothing is estimated, extrapolated or copied from
elsewhere. Test-set numbers come from a single evaluation of models whose hyper-parameters, early
stopping and decision thresholds were fixed on the validation split.

---

## A. Dataset report  [`dataset_report.json`, `data/processed/data_report.json`]

Source: Robocall Audio Dataset (NCSU, Prasad & Reaves, TR-2023-1), GitHub commit `5aa6f3b` (2024-07-25).
Audio used: the files named in `metadata.csv` (remote-party `_left` / normalised channel).

| Quantity | Value |
|---|---|
| Metadata rows | 1,432 (English 1,378; Mandarin/Chinese 54) |
| Unique file names | 1,406 (English 1,353; Mandarin/Chinese 53) |
| Duplicate metadata rows (same file) | 26 |
| Byte-identical audio under different names (MD5), beyond the 26 above | 236 |
| Rows whose transcript exactly duplicates another row | 575 |
| Missing audio files / unreadable files | 0 / 0 |
| Missing or empty transcripts | 0 |
| Channels | all mono |
| Sampling rate | 1,373 rows at 16 kHz, **59 rows at 8 kHz** (contrary to the dataset README; resampled to 16 kHz) |
| Total audio (unique files) | 9.90 h |

**Duration (1,406 unique readable files):** min 4.53 s, max 573.19 s, mean 25.34 s, median 21.65 s,
SD 20.04 s, 5th/95th percentile 9.33 s / 47.80 s.
Distribution: 0–5 s: 1; 5–10 s: 83; 10–20 s: 508; 20–30 s: 394; 30–60 s: 403; 60–120 s: 15; 120–300 s: 1; >300 s: 1 (Fig. 3).

**Transcripts (Whisper-medium, provided):** words min 1, max 1,389, mean 59.2, median 52; characters mean 337.6, median 296.

### A.1 Data-cleaning pipeline (each step logged)

| Step | Removed | Remaining |
|---|---:|---:|
| Missing / unreadable audio | 0 | 1,432 |
| Duplicate metadata row | 26 | 1,406 |
| Identical audio content (MD5), first copy kept | 236 | 1,170 |
| Empty transcript | 0 | 1,170 |
| No verifiable campaign label | 3 | 1,167 |
| Conflicting labels across FTC letters | 1 | 1,166 |
| Non-English (English text encoder) | 37 | **1,129** |

## B. Task definition and labels

**The dataset contains no legitimate calls**: every recording was cited by the FTC as an illegal
robocall. A fraud-vs-legitimate task would require fabricating a negative class, so it was not built.

Each FTC letter ends with *Attachment A*, a table listing, for every recording, the **Robocall Campaign
Identifier assigned by the Industry Traceback Group (ITG)** and a link whose numeric ID equals the
recording's file name. The tables have no ruling lines and long identifiers overflow their cells, so they
were parsed from character coordinates (`src/ftc_labels.py`). A sanity check independent of the labels:
of 337 recordings whose identifier names Amazon, 329 transcripts contain "amazon".

The identifier (from Attachment A for 1,096 analysed recordings, from the FTC-published file name for 33)
is mapped by ordered rules fixed before any training (`src/labels.py`):

* **1 — impersonation scam:** the identifier says the caller poses as a government agency, legal /
  law-enforcement body or named company (e.g. `SSA-Suspended`, `Amazon-AuthorizeOrder`,
  `Utility-30MinDisconnect`, `LegalDept-Action-P1`, `CBP-GovtImpers`).
* **0 — other illegal robocall:** offers and informational calls (e.g. `AutoWarranty`, `CCIRR-Expire`,
  `StudentLoan-ProcessingCenter`, `Discount-DirecTV50`, `TestCall-StaySafeStayHome`). **Not legitimate.**

54 analysed recordings carry identifiers whose class is an interpretation (flagged `ambiguous`).

**Class distribution (analysis set, n = 1,129):** impersonation scam 907 (80.3 %), other 222 (19.7 %);
imbalance ratio 4.09 : 1 (Fig. 2).

## C. Leakage control and split

Connected components were built over three edge types: identical audio (MD5), near-duplicate
transcripts (character 3–5-gram TF-IDF cosine ≥ 0.8) and identical *campaign family* (identifier with
phase suffix removed). This yields **66 groups**; the largest contain 414, 281, 76, 42 and 38 recordings.
The two giant groups are genuine script families: SSA / legal-threat scripts (identifiers such as
`SocialSecurityAdministrationImposter`, `SSA-P1-TexasFraud`, `LegalDept-Action-P1` share near-identical text)
and Amazon order / charge scripts.

Whole groups were assigned to splits (70 / 15 / 15 % of recordings), with validation and test prevalence
matched so that a validation threshold is meaningful on test:

| Split | n | impersonation (%) | groups |
|---|---:|---:|---:|
| Train | 789 | 711 (90.1 %) | 18 |
| Validation | 171 | 99 (57.9 %) | 31 |
| Test | 169 | 97 (57.4 %) | 17 |

Consequences, stated up front: (i) **the test set contains only campaign families absent from training**,
so it measures generalisation to new scam scripts, not recognition of known ones; (ii) the two giant
families must sit in train, which creates a prevalence shift (90 % → 57 %); (iii) the test set holds only
17 independent groups, so group-level uncertainty is large (§E).

## D. Model architecture  (Fig. 1, `src/fusion_model.py`)

* **Audio branch.** Waveform → mono, 16 kHz, zero-mean/unit-variance. 10 s windows with 5 s hop (≤ 24
  windows, spread uniformly over long calls; no silence removal). Frozen **WavLM-Base+** (fp32); for every
  window all 13 hidden layers are mean-pooled over time and cached. Trained: softmax scalar mix over
  layers → LayerNorm/Linear/GELU projection (768 → d) → gated-attention MIL pooling over windows
  (segment → recording, so training and evaluation are per recording).
* **Text branch.** Conservative cleaning (whitespace, ASR tags, repeated punctuation; numbers, money,
  phone numbers, URLs and names kept). Frozen **RoBERTa-base**; 512-token chunks (stride 128), mean of the
  last four layers, mean-pooled over tokens and cached. Trained: projection → gated-attention pooling over chunks.
* **Metadata branch (optional).** 10 standardised features (log duration, log words, words/s, speech ratio,
  SNR proxy, RMS, ZCR, spectral centroid, flatness, clipping) → MLP.
* **Fusion (selected on validation among three).** Concatenation + MLP; gated fusion
  (z = σ(W[a; t]), h = z⊙a + (1−z)⊙t, then [h; |a−t|; a⊙t]); **cross-modal Transformer** in which window
  tokens, chunk tokens (with modality embeddings) and a learned [CLS] token attend to each other.
  Modality dropout optionally zeroes a whole modality during training.
* **Selected model** [`selected_config.json`]: cross-modal attention fusion, audio + text (no metadata),
  1 fusion layer, d = 128, dropout 0.4, modality dropout 0.2.

## E. Training configuration  [`hparam_search.csv`, `hparam_stage2.csv`, `timings.json`, `environment.json`]

| Item | Setting |
|---|---|
| Optimizer | AdamW, weight decay 0.01, gradient clipping 1.0 |
| Schedule | linear warm-up (10 % of steps) + cosine decay |
| Epochs | max 60, early stopping on validation ROC-AUC, patience 10 (best epochs of final seeds: 8–21) |
| Batch size | 32 |
| Loss | class-weighted cross-entropy (weights from training counts); alternatives in §G |
| Search (validation only) | 8 families × lr {3e-4, 1e-3} × d {128, 256} × dropout {0.2, 0.4} × 3 seeds = 192 runs, then fusion depth {1, 2} × modality dropout {0, 0.2} × 3 seeds for the selected family |
| Final models | 5 seeds (0–4); probabilities averaged; threshold = macro-F1-optimal on validation |
| Selected learning rate | 3e-4 (proposed); 1e-3 (text-only, audio-only) |
| Hardware | NVIDIA GeForce GTX 1650 (4 GB), Windows 11, Python 3.13.15, PyTorch 2.14.1+cu126 |
| Time | feature extraction 11.3 min (audio) + 1.5 min (text); search 47 min; final models 18 min; ablations 26 min; robustness 11 min; analysis 2.5 min; one training run 4–23 s |

Validation ROC-AUC of the best configuration per family (mean of 3 seeds) [`hparam_best_per_family.csv`]:
text-only 0.876, audio-only 0.789, concat 0.846, gated 0.845, cross-attention 0.883 (0.895 with modality
dropout 0.2), concat+meta 0.806, gated+meta 0.805, cross-attention+meta 0.867.
Adding metadata lowered validation AUC for every fusion type.

## F. Baseline and proposed-model results (test set, n = 169)  [`test_results_main.csv/json`, `table_main_with_ci.tex`]

95 % percentile bootstrap CIs over recordings (2,000 resamples).

| Model | Macro-F1 | ROC-AUC | PR-AUC | Sensitivity | Specificity | Bal. acc. | Precision | F1 (scam) | Accuracy |
|---|---|---|---|---|---|---|---|---|---|
| TF-IDF + LogReg | 0.550 (0.470–0.631) | 0.680 (0.592–0.764) | 0.739 | 0.979 | 0.208 | 0.594 | 0.625 | 0.763 | 0.651 |
| TF-IDF + LinearSVM | 0.550 (0.470–0.631) | 0.685 (0.597–0.768) | 0.744 | 0.979 | 0.208 | 0.594 | 0.625 | 0.763 | 0.651 |
| Audio-only (WavLM + head) | **0.772** (0.705–0.834) | 0.868 (0.807–0.922) | 0.883 | 0.907 | **0.625** | **0.766** | **0.765** | **0.830** | **0.787** |
| Text-only (RoBERTa + head) | 0.485 (0.417–0.556) | 0.950 (0.915–0.979) | 0.972 | **0.990** | 0.125 | 0.557 | 0.604 | 0.750 | 0.621 |
| **Proposed multimodal** | 0.655 (0.579–0.731) | **0.966** (0.935–0.989) | **0.981** (0.964–0.994) | **0.990** (0.963–1.000) | 0.347 (0.243–0.463) | 0.668 (0.616–0.726) | 0.671 | 0.800 | 0.716 |

Confusion matrix of the proposed model (Fig. 5; threshold 0.17 from validation): **TP 96, TN 25, FP 47, FN 1.**
Others: TF-IDF LogReg TP 95 / TN 15 / FP 57 / FN 2; audio-only 88 / 45 / 27 / 9; text-only 96 / 9 / 63 / 1.

**Paired bootstrap, proposed − baseline (95 % CI)** on identical resamples:

| vs. | Δ Macro-F1 | Δ ROC-AUC | Δ Sensitivity |
|---|---|---|---|
| TF-IDF + LogReg | +0.105 (0.009–0.204) | +0.286 (0.206–0.374) | +0.010 (−0.022–0.046) |
| Audio-only | **−0.118** (−0.194 – −0.041) | +0.098 (0.053–0.151) | +0.082 (0.032–0.139) |
| Text-only | +0.170 (0.101–0.246) | +0.016 (0.000–0.036) | 0.000 |

**Group (cluster) bootstrap.** Resampling the 17 test groups instead of recordings widens the ROC-AUC
intervals to 0.66–1.00 (proposed), 0.63–1.00 (text-only), 0.49–0.98 (audio-only) and 0.32–0.98 (TF-IDF).
At the level of independent campaign families, none of the model differences above can be called significant.

### F.1 Why thresholded metrics disagree with ranking metrics  [`posthoc_threshold_analysis.json`]

The proposed and text-only models rank test calls well (AUC 0.966 / 0.950) but their validation-chosen
thresholds transfer badly. The probabilities assigned to class 0 shift between the two splits: median
P(scam) for *other* calls is 0.000 on validation vs 0.219 on test (proposed) and 0.001 vs 0.112
(text-only); the validation optimum therefore sits on a flat plateau near zero (selected thresholds of
the five proposed seeds: 3×10⁻⁵ to 0.78). Validation and test contain different unseen campaign families,
so calibration does not carry over even though prevalence is matched.

*Post-hoc, for diagnosis only (not results):* at the conventional threshold 0.5 the test macro-F1 would be
0.884 (proposed), 0.916 (text-only), 0.780 (audio-only), 0.550 (TF-IDF LogReg); the test-oracle upper bound
is 0.928 for both proposed and text-only. These figures were obtained after seeing the test set and must
not be reported as performance estimates.

### F.2 Repeated grouped splits  [`robustness.csv`, `table_repeated_splits.csv`]

Five further grouped splits (split seeds 1–5, same hyper-parameters, 3 training seeds each; test n 166–174,
prevalence 51–58 %). Mean ± SD over splits:

| Model | Macro-F1 | ROC-AUC | PR-AUC | Sensitivity | Specificity |
|---|---|---|---|---|---|
| TF-IDF + LogReg | 0.674 ± 0.167 | 0.864 ± 0.096 | 0.885 ± 0.073 | 0.488 ± 0.299 | 0.953 ± 0.062 |
| Audio-only | 0.690 ± 0.107 | 0.771 ± 0.089 | 0.768 ± 0.060 | 0.697 ± 0.239 | 0.703 ± 0.123 |
| Text-only | 0.791 ± 0.070 | 0.883 ± 0.053 | 0.926 ± 0.029 | 0.781 ± 0.119 | 0.823 ± 0.217 |
| Proposed multimodal | **0.802 ± 0.081** | 0.879 ± 0.086 | 0.914 ± 0.047 | **0.794 ± 0.115** | 0.820 ± 0.101 |

Proposed ROC-AUC per split: 0.958, 0.875, 0.887, 0.935, 0.738 (text-only: 0.953, 0.880, 0.853, 0.915, 0.816).
**Variation between splits (which families land in test) is larger than any difference between the
proposed and text-only models.**

### F.3 Leakage analysis (Fig. 10)

Same models, three split strategies, 3 split seeds each (mean ± SD):

| Split strategy | Proposed macro-F1 | Proposed AUC | TF-IDF macro-F1 | TF-IDF AUC |
|---|---|---|---|---|
| Random, row level (stratified) | 0.970 ± 0.018 | 0.998 ± 0.002 | 0.957 ± 0.023 | 0.996 ± 0.002 |
| Near-duplicate groups only | 0.849 ± 0.076 | 0.985 ± 0.017 | 0.945 ± 0.055 | 0.987 ± 0.015 |
| Campaign-family groups (used) | 0.781 ± 0.095 | 0.879 ± 0.061 | 0.633 ± 0.082 | 0.881 ± 0.005 |

A random split makes the task look almost solved (AUC ≈ 1.0) even for TF-IDF because near-identical
scripts appear on both sides. Grouping matters more than the choice of model.

### F.4 LLM baselines: zero-shot and retrieval-augmented (Fig. 12)  [`llm_results.csv/json`, `llm_repeated_splits.csv`, `results/llm/`]

**Setup.** OpenAI `gpt-4.1-mini-2025-04-14` and `gpt-4.1-2025-04-14` (dated snapshots), on transcripts only
(cleaned, cut to 4,000 characters). The system prompt gives the two class definitions from `src/labels.py`
and states that every call is illegal. The model answers with one letter (A = impersonation_scam,
B = other_illegal_robocall); the score is P(A) renormalised over the A/B first-token log-probabilities
(`temperature=0`, `seed=0`, `top_logprobs=20`). *Zero-shot* uses no examples. *RAG 8-shot* adds 4 + 4
class-balanced training transcripts (600 characters each), retrieved by cosine similarity of the same
frozen RoBERTa embeddings; retrieval uses only the training part of each split. The threshold is the
macro-F1 optimum on validation, exactly as for the fine-tuned heads; metrics at 0.5 are also reported.
Same main split and same five repeated grouped splits (seeds 1–5) as Sections F and F.2. Every response
is cached in `results/llm/cache_*.jsonl` (2,629 requests per model, 1.80 M prompt tokens, one completion
token each; median latency 0.64 s / 0.72 s), so the tables rebuild without API access. No answer failed to
parse.

Main test split (n = 169, 95 % bootstrap CI):

| Model | ROC-AUC | Macro-F1 (val thr.) | Macro-F1 @ 0.5 | Sens. / Spec. (val thr.) |
|---|---|---|---|---|
| gpt-4.1-mini, zero-shot | 0.726 [0.648, 0.799] | 0.546 | 0.698 | 0.856 / 0.278 |
| gpt-4.1-mini, RAG 8-shot | 0.686 [0.598, 0.764] | 0.610 | 0.579 | 0.897 / 0.347 |
| gpt-4.1, zero-shot | 0.691 [0.613, 0.766] | 0.526 | 0.497 | 0.948 / 0.194 |
| gpt-4.1, RAG 8-shot | 0.646 [0.560, 0.729] | 0.578 | 0.609 | 0.948 / 0.264 |
| *Text-only head (F)* | *0.950* | *0.485* | | |
| *Proposed multimodal (F)* | *0.966 [0.935, 0.989]* | *0.655* | | *0.990 / 0.347* |

Paired bootstrap on the same test items: ROC-AUC of the proposed model minus LLM is +0.24 to +0.32 and
of the text-only head minus LLM +0.22 to +0.30 (no resample favoured the LLM in either case). For macro-F1
at the validation threshold, the proposed model is ahead by +0.05 to +0.13; the text-only head, whose
threshold failed to transfer (F.1), is behind every LLM variant (−0.04 to −0.13).

Repeated grouped splits (mean ± SD over 5 splits):

| Model | ROC-AUC | Macro-F1 (val thr.) | Macro-F1 @ 0.5 |
|---|---|---|---|
| gpt-4.1-mini, zero-shot | 0.814 ± 0.078 | 0.691 ± 0.075 | 0.705 ± 0.045 |
| gpt-4.1-mini, RAG 8-shot | 0.835 ± 0.069 | 0.735 ± 0.072 | 0.721 ± 0.069 |
| gpt-4.1, zero-shot | 0.829 ± 0.084 | 0.723 ± 0.077 | 0.775 ± 0.093 |
| gpt-4.1, RAG 8-shot | 0.847 ± 0.057 | 0.757 ± 0.077 | 0.776 ± 0.077 |
| *Text-only head* | *0.883 ± 0.053* | *0.791 ± 0.070* | |
| *Proposed multimodal* | *0.879 ± 0.086* | *0.802 ± 0.081* | |

**Observations.**
1. On families never seen in training, the fine-tuned text and multimodal heads rank calls better than
   every LLM variant; the gap is large on the main split (≈ 0.25 AUC) and smaller on average over the
   repeated splits (≈ 0.03–0.07 AUC). The LLMs beat TF-IDF + LogReg on mean macro-F1 (0.674 ± 0.167) but
   not on mean AUC (0.864 ± 0.096).
2. Retrieval helps on average (+0.02 AUC, +0.03–0.04 macro-F1 over five splits) but hurts on the main split.
   There the training pool is 90 % positive and drawn from other families; nearest neighbours of an
   unseen campaign are often misleading (e.g. gpt-4.1-mini RAG misses 32 `Utility-30MinDisconnect` calls).
3. The LLM probabilities are nearly binary: 89–99 % of main-split scores lie outside [0.01, 0.99], and the
   validation thresholds land at the extremes (≈ 10⁻⁹ or 0.9998). Thresholding therefore adds little, and
   AUC is limited by ties among saturated scores.
4. The errors follow the label boundary, as for the fine-tuned models (H): gpt-4.1 calls 26 of the
   `Discount-DirecTV50` and 9–10 `Utility-SupplyCharges` offers impersonation, and gpt-4.1-mini
   zero-shot calls 23 `Utility-30MinDisconnect` threats non-impersonation. The ITG convention (a
   brand-named discount offer is class 0; a utility-disconnection threat is class 1) is learned from
   labelled data by the heads but is not recoverable from the class definitions alone.

**Caveats.** Only two models from one provider and one prompt were tested; the prompt was written once
and not tuned on validation or test. The upstream dataset and FTC letters are public, so pretraining
exposure cannot be ruled out; it would favour the LLMs. The LLMs see transcripts only, while the
proposed model also uses audio; the text-only head is the like-for-like comparison.

## G. Ablation study (test, 5-seed ensembles, hyper-parameters of the proposed model)  [`ablation.csv`, Fig. 8]

| Group | Variant | Val AUC | Test macro-F1 (95 % CI) | Test ROC-AUC (95 % CI) | Spec. |
|---|---|---|---|---|---|
| Modality | Audio only | 0.745 | 0.773 (0.707–0.837) | 0.886 (0.832–0.933) | 0.694 |
| | Text only | 0.873 | 0.485 (0.417–0.556) | 0.952 (0.917–0.980) | 0.125 |
| | Metadata only | 0.480 | 0.610 (0.533–0.686) | 0.665 (0.580–0.747) | 0.431 |
| | **Audio + text (proposed)** | **0.891** | 0.655 (0.579–0.731) | 0.966 (0.935–0.989) | 0.347 |
| | Audio + text + metadata | 0.862 | 0.509 (0.436–0.585) | 0.979 (0.952–0.996) | 0.153 |
| | Text + metadata | 0.837 | 0.532 (0.459–0.612) | 0.949 (0.912–0.978) | 0.181 |
| Fusion | Concat + MLP | 0.830 | 0.792 (0.725–0.857) | 0.959 (0.925–0.984) | 0.597 |
| | Gated fusion | 0.821 | 0.797 (0.733–0.859) | 0.950 (0.911–0.981) | 0.597 |
| | Cross-modal attention | 0.891 | 0.655 (0.579–0.731) | 0.966 (0.935–0.989) | 0.347 |
| Architecture | Mean pooling (no attention pooling) | 0.861 | 0.825 (0.762–0.886) | 0.977 (0.950–0.995) | 0.639 |
| | Last WavLM layer (no layer mix) | 0.862 | 0.673 (0.597–0.745) | 0.972 (0.943–0.993) | 0.375 |
| | Modality dropout 0 | 0.890 | 0.692 (0.617–0.767) | 0.955 (0.917–0.985) | 0.431 |
| Imbalance | Class-weighted CE (proposed) | 0.891 | 0.655 (0.579–0.731) | 0.966 (0.935–0.989) | 0.347 |
| | Weighted sampling | 0.870 | 0.649 (0.569–0.722) | 0.952 (0.912–0.984) | 0.361 |
| | Focal loss (γ = 2) | 0.891 | 0.607 (0.527–0.683) | 0.976 (0.948–0.994) | 0.278 |
| | Unweighted CE | 0.898 | 0.773 (0.705–0.839) | 0.969 (0.939–0.991) | 0.542 |

Readings: (1) **Text provides the largest gain** in ranking (metadata-only 0.665 → text-only 0.952 AUC);
adding audio to text adds +0.014 AUC on this test split, within the CIs. (2) Metadata does not help on
validation and its test effect is inconsistent. (3) The three fusion mechanisms are within each other's
CIs on test (AUC 0.950–0.966); cross-attention was best on validation only. (4) The learned WavLM layer
mix stayed close to uniform (mean weights 0.076–0.078 across the 13 layers), consistent with the
no-layer-mix variant performing on par. (5) Variant rankings on validation do not predict rankings on test
(e.g. mean pooling: worse on validation, better on test), which again reflects split-to-split variance.
Differences in macro-F1 are dominated by the threshold-transfer effect of §F.1.

## H. Error analysis  [`error_cases.csv`, `error_analysis_by_outcome.csv`, `error_analysis_by_scheme.csv`]

**False positives (47).** By ITG identifier: `Discount-DirecTV50` 17, `Discount-Avail50%` 11, `CCIRR-Expire` 8,
`Utility-SupplyCharges` 4, `Hotel-ComplimentaryStay` 2, and one each of `CreditCard-RateReduction`,
`Solar-TheSolarProject`, `DebtRelief-ZeroTax`, `Travel`, `TravelScam`. Representative (numbers masked) excerpts:

* `Discount-DirecTV50` (P = 0.20): "Hi there, I'm calling you from AT&T Direct TV to let you know that your existing account is qualified for 50% off. In order to avail the discount, kindly call us back at [NUMBER]…"
* `CCIRR-Expire` (P = 0.22): "Hello, this is Sarah from Discover. I am calling in regards to rate expiration…"
* `Hotel-ComplimentaryStay` (P = 0.25): "Thank you for choosing Hilton Hotels… your membership is drawn to receive a complimentary stay. For further details, press 1 now."
* `DebtRelief-ZeroTax` (P = 0.18): "…this is a notification call from U.S. Department of Financial…"

**False negative (1).** `HiltonHotelsImposter` (P < 0.001): "…you and your family are previous guests with the Hilton and Marriott. You are eligible to receive our members only free upgrade…"

**Interpretation.** Almost every false positive is an *offer* campaign whose script presents itself as a
named company or a government office, i.e. it is impersonation in content even though the ITG identifier
names it as an offer; the only false negative is the mirror case. The same hotel-stay script appears with
label 0 (`Hotel-ComplimentaryStay`) and label 1 (`HiltonHotelsImposter`). A substantial share of the
errors is therefore **label-boundary disagreement**, not acoustic or transcription failure. Labels were
not changed after seeing this, because doing so would tune the labels to the test set.

Accuracy by scheme on test: credit-card rate offers 0/9, travel offers 0/4, discount offers 9/37, utility
offers 6/10, debt relief 3/4, student-loan relief 6/6, explicit impersonation 10/11, utility disconnection
threats 76/76, order-alert fraud 9/9.

Errors are not explained by recording properties: median FP vs TN — duration 21.3 vs 24.3 s, words 48 vs 50,
SNR proxy 40.8 vs 40.2 dB, speech ratio 0.885 vs 0.887, out-of-training-vocabulary rate 0.229 vs 0.239.
Excluding the 23 test recordings with ambiguous labels does not change the picture (macro-F1 0.650,
ROC-AUC 0.960) [`sensitivity_ambiguous_labels.json`].

## I. Explainability  [`explainability.json`, `ig_ngram_attributions.csv`, `tfidf_lr_top_coefficients.csv`]

**Modality importance (permutation, 20 repeats, test).** Shuffling transcripts across test calls lowers
ROC-AUC by 0.279 ± 0.031; shuffling audio by 0.080 ± 0.015. The model relies mostly on text, with a
smaller but non-zero audio contribution.

**Text, Integrated Gradients** (32 steps, pad-token baseline, gradients through frozen RoBERTa into the
fusion heads with audio fixed; median relative completeness error 13.2 %; Fig. 9). Mean word/bigram
attributions over test calls (≥ 5 documents):
toward *impersonation*: "avail the" (n = 32), "to avail", "till 9", "hi there", "existing account" (32),
"kindly call" (33), "account is", "please return"; toward *other*: phone-number prefixes "at 855", "at 844",
"at 888", "at 833", and provider names "comcast xfinity", "spectrum", "xfinity".
These attributions describe the model on *this* test set, which is dominated by a few families; e.g.
"avail the … existing account" is exactly the DirecTV-discount script behind most false positives. They
are not general scam markers.

**Text, classical baseline.** Largest positive TF-IDF + LogReg coefficients: "order", "amazon", "security",
"authorize", "social", "account", "social security", "authorize this", "officer" — the vocabulary of the
two training-dominant families (SSA, Amazon), which explains the baseline's poor transfer to unseen families.

**Audio.** Spearman correlation of P(scam) with acoustic descriptors on test (all / within scam / within
other): speech ratio −0.46 / −0.61 / +0.14; SNR proxy +0.35 / +0.57 / −0.02; RMS level −0.32 / −0.50 / +0.14;
spectral centroid −0.38 / +0.16 / −0.20; spectral flatness −0.03 / +0.35 / −0.18 (Fig. 11). The within-scam
correlations indicate that channel / recording characteristics (which co-vary with campaign and honeypot
source) influence scores; they are correlations, not evidence of a causal acoustic scam cue.

## J. Figures (`results/figures/`, PNG 600 dpi + PDF)

1 architecture · 2 dataset distribution (split balance, scheme categories) · 3 duration distribution ·
4 model comparison with CIs · 5 confusion matrix · 6 ROC curves · 7 precision–recall curves ·
8 ablation · 9 Integrated-Gradients n-grams · 10 leakage analysis (error bars: SD over 3 split seeds) ·
11 acoustic correlations · 12 LLM baselines vs fine-tuned heads (main and repeated splits).

## K. Tables, predictions and models

CSV and LaTeX tables in `results/metrics/` (`table_main_with_ci.*`, `table_ablation.tex`,
`table_repeated_splits.*`); validation and test predictions per model in `results/predictions/`;
checkpoints `models/proposed_seed{0..4}.pt` (+ text-only and audio-only seeds) with their configurations.

---

## L. Scientific interpretation

**Does audio + transcript outperform audio-only and text-only?** In ranking quality, the multimodal
model is better than audio-only on the main test split (ΔAUC +0.098, CI 0.053–0.151) and marginally better
than text-only (+0.016, CI 0.000–0.036). Over five further grouped splits, proposed and text-only are
indistinguishable (AUC 0.879 ± 0.086 vs 0.883 ± 0.053; macro-F1 0.802 ± 0.081 vs 0.791 ± 0.070). With only
17 independent families in the test set, the data do not support a claim that fusion beats text alone.

**Which modality contributes most?** Text, by every measure: ablation (text-only AUC 0.952 vs audio-only
0.886), permutation importance (0.279 vs 0.080 AUC drop) and repeated splits. Audio alone is clearly
informative (AUC 0.87–0.89 on the main split) and, notably, its validation threshold transferred best.

**Which fusion mechanism performs best?** Cross-modal attention was best on validation (0.895 AUC) and was
selected; on test, concatenation, gated fusion and cross-attention lie within each other's confidence
intervals (0.950–0.966). No fusion mechanism can be declared superior on this dataset.

**Which robocalls are hardest?** Offer campaigns that open with a brand or agency name (DirecTV/AT&T
discounts, "Discover" rate reduction, Hilton/Marriott stays, "Department of Financial…" debt relief).
They are linguistically impersonation, and the ITG identifiers draw the boundary inconsistently (the same
hotel script appears under both classes). Unambiguous impersonation (utility disconnection, order alerts)
was detected without error.

**How does class imbalance affect the results?** The grouped split concentrates the two large scam
families in training (90 % positives) while validation/test are 57–58 % positive. Class-weighted CE,
weighted sampling and focal loss give similar ranking quality (AUC 0.952–0.976); none fixes the
threshold-transfer problem, and unweighted CE happened to give the best test macro-F1 with the largest
seed variance (SD of test AUC 0.080). Sensitivity is very high (0.99) at the cost of specificity, i.e. the
operating points err on the side of flagging calls — acceptable for a scam-alert use case, but the false
alarm rate on offer calls (65 %) is too high for deployment as is.

**Fine-tuned models or an LLM for new fraud campaigns?** On held-out campaign families, small heads on
frozen encoders, trained on 789 labelled calls, rank calls better than zero-shot and retrieval-augmented
GPT-4.1 / GPT-4.1-mini (repeated splits: AUC 0.88 vs 0.81–0.85; main split: 0.95–0.97 vs 0.65–0.73).
Retrieval narrows the gap on average but is unreliable when the nearest training campaigns are
unrepresentative. The LLMs need no training, but their scores are nearly binary, so the
operating point is set by the model rather than by a threshold. Their errors sit on the same label
boundary as the heads' errors: whether a brand-named offer counts as impersonation is a dataset
convention that labelled examples teach, not a property of the text alone. This is a two-model, one-prompt
comparison and should be read as a baseline, not a ceiling for LLMs.

**Main limitations.** (1) No legitimate calls; the task separates impersonation from other *illegal*
robocalls only. (2) Labels are campaign-level ITG identifiers, not per-call annotations, and their
impersonation/offer boundary is inconsistent. (3) Strong redundancy: 236 byte-identical files and script
families of up to 414 recordings leave 66 independent groups, so effective sample size is small and
estimates vary strongly across splits. (4) Transcripts are Whisper output provided with the dataset, not
ground truth; English only (37 Mandarin recordings excluded after de-duplication). (5) Recordings come from
honeypots/voicemails with heterogeneous channels (59 files at 8 kHz), so acoustic cues may reflect the
collection path. (6) Thresholds chosen on one set of families do not transfer to others (§F.1).

**Generalisation to real incoming calls.** Not established. Real traffic is dominated by legitimate calls,
which this dataset lacks, so false-positive rates on real calls are unknown. Within illegal robocalls, the
repeated grouped splits (AUC 0.74–0.96 depending on which families are held out) are the most honest
estimate of performance on a *new* campaign, and they show that performance depends heavily on the
campaign mix. A deployed system would also need streaming ASR and recalibration per deployment.

**Data needed for stronger external validation.** (a) Legitimate automated calls (appointment reminders,
pharmacy, school and utility notifications) and human-to-human calls recorded on the same channels;
(b) per-call, multi-annotator labels of the scam mechanism (impersonation, payment demand, data request)
rather than campaign names; (c) later, independent robocall collections (e.g. newer FTC/ITG releases or
honeypot datasets from other carriers / countries) for temporal and geographic hold-out; (d) non-English
calls in sufficient number; (e) original-channel audio with known codecs to separate scam cues from
recording-path cues.
