# robocall-impersonation-risk

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25136466.svg)](https://doi.org/10.5281/zenodo.25136466)

**Multimodal impersonation-scam risk classification of robocalls**

Audio + transcript model for the **Robocall Audio Dataset** (NCSU, FTC Project Point of No Entry),
with leakage-safe grouped evaluation, baselines, ablations, uncertainty estimates and explainability.
All numbers in [`results/REPORT.md`](results/REPORT.md) are produced by `run_experiment.py`.

## Task definition (read this first)

The dataset contains **only illegal robocalls**: every recording was cited by the FTC. There is no
legitimate-call class, and none is invented here. Labels come from the **campaign identifier assigned by
the Industry Traceback Group (ITG)**, which the FTC lists for every recording in Attachment A of its
letters (`pdf_files/*.pdf`), or, for a few files, in the published file name:

| label | name | rule (on the ITG identifier) |
|---|---|---|
| 1 | `impersonation_scam` | caller poses as a government agency, legal / law-enforcement body or a named company (SSA, IRS, CBP, Amazon, Apple, utility disconnection, legal department, ...) |
| 0 | `other_illegal_robocall` | unsolicited offers (auto warranty, credit-card rates, debt / student-loan relief, solar, discounts, travel, insurance) and informational / test calls |

Class 0 is **not** "legitimate". The rules are in [`src/labels.py`](src/labels.py); identifiers whose
class is an interpretation rather than explicit are flagged `ambiguous` and results are also reported
without them. The ITG identifier of every recording is recovered by parsing the word/character
coordinates of the Attachment A tables ([`src/ftc_labels.py`](src/ftc_labels.py)).

## Label release

The labels are published on their own, for use without this code:
**Robocall Impersonation Labels v1.0.0**, [doi:10.5281/zenodo.25136466](https://doi.org/10.5281/zenodo.25136466),
mirrored at [huggingface.co/datasets/kazbekaskarov/robocall-impersonation-labels](https://huggingface.co/datasets/kazbekaskarov/robocall-impersonation-labels)
(CC BY 4.0). It holds one row per upstream file with the ITG identifier, label source, scheme, label,
ambiguity flag, duplicate links, exclusion reason, leakage group and split, plus the campaign taxonomy,
the ordered rules and the parsed Attachment A rows. A copy is in [`data/release/`](data/release/);
`python -m src.release data/raw data/processed data/release/robocall-impersonation-labels` rebuilds it.

## Leakage control

* 26 duplicated metadata rows and **236 byte-identical audio files** (MD5) under different names are removed.
* Recordings are grouped by connected components of: identical audio, near-duplicate transcripts
  (character 3-5-gram TF-IDF cosine >= 0.8) and identical campaign family. Different ITG identifiers for
  the same script (e.g. `SocialSecurityAdministrationImposter` / `SSA-P1-TexasFraud`) end up in one group.
* Whole groups are assigned to train / validation / test (70 / 15 / 15 % of recordings). The test set
  therefore contains **only campaign families never seen in training**. Validation and test prevalence are
  matched so the threshold chosen on validation transfers.
* Hyper-parameters, early stopping and the decision threshold use validation only; the test split is
  scored once per model.

## Model

Frozen **WavLM-Base+** (all 13 layers, 10 s windows, 5 s hop) and frozen **RoBERTa-base** (512-token chunks)
produce cached embeddings. The trained part is task-specific: a learned softmax mix over WavLM layers,
projections, gated-attention pooling from windows/chunks to the recording, a fusion module
(concatenation, gated fusion, or cross-modal Transformer; chosen on validation), optional call metadata,
and an MLP classifier. See [`src/fusion_model.py`](src/fusion_model.py) and Fig. 1.

## LLM baseline

`python run_experiment.py --stages llm --llm-models gpt-4.1-mini-2025-04-14 gpt-4.1-2025-04-14`
(needs `OPENAI_API_KEY`) scores the same splits zero-shot and with 8 retrieved training examples, using
first-token log-probabilities. All responses are cached in `results/llm/`, so the stage reruns offline.
On held-out campaign families the fine-tuned heads rank calls better (AUC 0.88 vs 0.81–0.85 over five
repeated splits); details and caveats in [`results/REPORT.md`](results/REPORT.md) §F.4 and Fig. 12.

## Reproduce

Requirements: Python 3.11-3.13, an NVIDIA GPU with >= 2 GB (tested on GTX 1650 4 GB; CPU works but slowly).

```bash
python -m venv .venv && .venv/Scripts/activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m src.download data/raw                          # pinned dataset commit, ~620 MB
python run_experiment.py                                 # all stages, ~1.5 h on a GTX 1650
```

Single stages: `python run_experiment.py --stages final ablation analysis` (cached data/features are reused).
Equivalent manual download: `git clone https://github.com/wspr-ncsu/robocall-audio-dataset data/raw`
then `git -C data/raw checkout 5aa6f3b`.

Seeds: split seed 42; search seeds 0-2; final models seeds 0-4 (probability-averaged ensemble).

## Layout

```
src/download.py         dataset download (pinned commit)
src/ftc_labels.py       Attachment A parser -> recording -> ITG campaign identifier
src/labels.py           identifier -> label / scheme rules
src/preprocessing.py    validation, de-duplication, grouping, grouped split, data report
src/audio_features.py   audio loading, normalisation, windowing, WavLM features, acoustic descriptors
src/text_features.py    transcript cleaning, RoBERTa chunk features
src/fusion_model.py     classifier heads and fusion modules
src/train.py            training loop, imbalance strategies, threshold selection
src/evaluate.py         metrics, bootstrap / paired-bootstrap CIs
src/explainability.py   integrated gradients, permutation importance, acoustic correlations
src/figures.py          figures
src/llm_baseline.py     zero-shot and retrieval-augmented LLM classifier (OpenAI API)
src/release.py          builds the stand-alone label release
src/publish_release.py  publishes the release to Zenodo and the Hugging Face Hub
run_experiment.py       orchestration of all stages
data/processed/         recordings.csv (labels, groups, splits), data_report.json
data/release/           the published label release (doi:10.5281/zenodo.25136466)
results/metrics/        all CSV / JSON / LaTeX tables
results/figures/        Fig. 1-11 (PNG 600 dpi + PDF)
results/predictions/    validation and test predictions per model
models/                 final proposed-model checkpoints, seeds 0-4
```

## Data and licence

Audio, transcripts and FTC letters: Robocall Audio Dataset by S. Prasad and B. Reaves (NCSU TR-2023-1),
public domain data; please acknowledge the dataset when using this code. The label release is CC BY 4.0;
if you use the labels, please cite doi:10.5281/zenodo.25136466 and the upstream dataset.
