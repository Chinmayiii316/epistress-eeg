# Stress and Anxiety Detection in Epilepsy Patients Using EEG-Based Emotion Analysis

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Dataset: EPIStress](https://img.shields.io/badge/Dataset-EPIStress%20(Nature%202024)-green.svg)](https://zenodo.org/)
[![Dataset: Mendeley GAD-7](https://img.shields.io/badge/Dataset-Mendeley%20GAD--7%20(v2)-orange.svg)](https://data.mendeley.com/datasets/rh3fy75zdv/2)
[![Tests: 39 Passing](https://img.shields.io/badge/tests-39%20passed-brightgreen.svg)]()

A scientifically rigorous, participant-independent research system implementing two strictly separated EEG pipelines:
1. **EPIStress Cognitive Stress Pipeline**: Participant-independent cognitive stress and mental workload detection in 20 patients with epilepsy using 4-channel wearable Muse S EEG (256 Hz).
2. **Mendeley GAD-7 Anxiety Screening Pipeline**: Participant-independent trait anxiety screening using resting-state 14-channel Emotiv EPOC+ EEG (128 Hz) across 38 young adults grouped by clinical GAD-7 severity scores.
3. **Interactive Inference & Prediction Engine**: Standalone live prediction module and interactive dashboard view executing end-to-end signal quality inspection, zero-phase filtering, 4.0s epoching, multi-domain feature extraction, calibrated scoring, and local feature attribution.

---

## System Architecture

```
epistress-eeg/
├── configs/
│   ├── pipeline_config.toml      # Master TOML configuration (native Python 3.11+)
│   └── logging_config.json      # Structured console & rotating file logging
├── data/
│   ├── raw/
│   │   ├── EPIStress/           # Read-only EPIStress dataset (20 epilepsy patients)
│   │   └── anxiety_gad7/        # Mendeley GAD-7 dataset (38 young adults, 14 channels)
│   ├── sample_recordings/       # Lightweight verified benchmark EEG recordings (.csv, .mat)
│   └── features/
│       ├── epistress_features.parquet      # 20,183 epochs x 123 columns (107 EEG features)
│       └── anxiety_gad7_features.parquet   # 2,850 epochs x 351 columns (345 EEG features)
├── docs/
│   ├── methodology.md           # Signal math, feature formulations, and evaluation protocols
│   ├── results_summary.md       # Verified benchmark metrics, confusion matrices, rankings
│   ├── demo_guide.md            # Viva and interactive presentation guide
│   ├── dataset_card.md          # EPIStress specifications and construct boundaries
│   └── anxiety_dataset_card.md  # Mendeley GAD-7 dataset specifications
├── models/
│   ├── stress_pipeline.joblib   # Trained EPIStress Logistic Regression + StandardScaler + metadata
│   ├── anxiety_pipeline.joblib  # Trained GAD-7 Random Forest + StandardScaler + metadata
│   └── metadata.json            # Model provenance, specs, and clinical safety disclaimers
├── reports/
│   ├── baseline_results.json    # EPIStress 18-Fold LOSO benchmark metrics
│   ├── anxiety_results.json     # GAD-7 5-Fold GroupKFold benchmark metrics
│   ├── baseline_evaluation_report.md
│   ├── anxiety_evaluation_report.md
│   ├── final_project_audit.md
│   └── tables/
│       ├── baseline_per_participant_metrics.csv
│       ├── anxiety_per_participant_metrics.csv
│       └── permutation_feature_importance.csv
├── scripts/
│   ├── extract_features.py           # EPIStress 4.0s epoching and feature extraction
│   ├── train_baseline.py             # EPIStress 18-Fold LOSO baseline runner
│   ├── compute_feature_importance.py # 18-Fold out-of-fold permutation importance
│   ├── download_anxiety_dataset.py   # Mendeley GAD-7 dataset downloader
│   ├── extract_anxiety_features.py   # GAD-7 4.0s epoching and 14-ch feature extraction
│   ├── train_anxiety_models.py       # GAD-7 participant-grouped model evaluation
│   └── export_trained_models.py      # Production inference model export pipeline
├── src/
│   ├── anxiety/                      # GAD-7 anxiety loader and feature extractors
│   ├── dashboard/app.py              # Streamlit interactive research dashboard (7 views)
│   ├── explainability/               # Permutation importance and attribution
│   ├── features/                     # Multi-domain EEG feature extractors
│   ├── ingestion/                    # Dataset scanner and pickle compatibility patcher
│   ├── models/                       # Scikit-learn model factory & standalone inference engine
│   │   ├── baselines.py              # Model factory
│   │   └── inference.py              # End-to-end predict_stress & predict_anxiety engines
│   ├── preprocessing/                # Zero-phase SOS Butterworth, notch, SQI
│   ├── segmentation/                 # Participant-isolated epoching
│   ├── utils/                        # Config, logging, seed, types
│   └── validation/                   # Participant-independent CV and leakage guards
└── tests/                            # 39 passing unit and integration tests
```

---

## Key Experimental Results

### 1. EPIStress Cognitive Stress Detection (18-Fold LOSO Cross-Validation)
* **Evaluated Data**: 11,154 epochs (Class 0: 2,686 relaxation rest vs. Class 1: 8,468 high cognitive stress) across 18 laboratory epilepsy participants.
* **Logistic Regression**: **57.32% ± 12.03% Mean Balanced Accuracy** (Pooled: **58.25%**, Sensitivity: 61.50%, Specificity: 54.99%), outperforming empirical chance (50.00%).
* **Top Features by Permutation Importance**: `RAW_TP10_rms` (+5.87%), `asymmetry_FBA_AF8_AF7` (+5.34%), `RAW_TP9_hjorth_mobility` (+3.70%), `RAW_TP10_spectral_entropy` (+3.68%), `RAW_AF7_rel_power_theta` (+2.18%).

### 2. Mendeley GAD-7 Anxiety Screening (5-Fold GroupKFold Cross-Validation)
* **Evaluated Data**: 2,850 epochs (Class 0: 1,125 control epochs [15 subjects, GAD-7 ≤ 4] vs. Class 1: 1,725 anxiety epochs [23 subjects, GAD-7 ≥ 15]).
* **Random Forest**: **52.52% ± 8.31% Mean Balanced Accuracy** (Pooled: 52.31%, Sensitivity: 76.17%, Specificity: 28.44%).
* **RBF SVM**: **51.94% ± 13.10% Mean Balanced Accuracy** (Pooled: 51.95%, Sensitivity: 63.54%, Specificity: 40.36%).

---

## Dataset Separation & Clinical Governance

> [!IMPORTANT]
> **Strict Scientific Independence**:
> - The **EPIStress** dataset and **Mendeley GAD-7** dataset are kept **strictly separated**. They are never joined, merged, or claimed to form a unified clinical diagnostic tool.
> - The anxiety model was trained on a young adult university population (non-epilepsy) and serves as an **exploratory research prototype**.
> - In individuals with epilepsy, cognitive stress and anxiety interact complexly with seizure triggers, anti-seizure medication (ASMs), and epileptogenic topography. Clinical translation requires prospective dual-modality validation.

---

## Quickstart & Reproduction Commands

### 1. Launch the Streamlit Research Dashboard
```powershell
python -m streamlit run src/dashboard/app.py --server.headless true
```
Open in browser: [http://localhost:8501](http://localhost:8501)

### 2. Run the Full Test Suite (39 Tests)
```powershell
python -m unittest discover tests -v
```

### 3. Export Trained Production Inference Models
```powershell
python scripts/export_trained_models.py
```
* Generates `models/stress_pipeline.joblib`, `models/anxiety_pipeline.joblib`, and `models/metadata.json`.

### 4. Run Standalone Python Prediction
```python
from src.models.inference import predict_stress, predict_anxiety

# Run stress detection on Muse S EEG (256 Hz)
stress_result = predict_stress("data/sample_recordings/epistress_stress_sample.csv")
print(stress_result["summary"])

# Run anxiety screening on Emotiv EPOC+ EEG (128 Hz)
anxiety_result = predict_anxiety("data/sample_recordings/gad7_control_sample.mat")
print(anxiety_result["summary"])
```

### 5. Reproduce EPIStress Baseline Models & Feature Importance
```powershell
python scripts/train_baseline.py --models dummy_stratified,dummy_most_frequent,logistic_regression,random_forest --cv-strategy LOSO
python scripts/compute_feature_importance.py
```

### 6. Reproduce Mendeley GAD-7 Anxiety Screening Pipeline
```powershell
python scripts/download_anxiety_dataset.py
python scripts/extract_anxiety_features.py
python scripts/train_anxiety_models.py --cv-strategy GroupKFold
```

---

## Unified Stress–Anxiety EEG Intelligence Framework (View 8)

A modular analytical, explainability, reliability, and cross-domain fusion layer built cleanly *above* the preserved EPIStress stress and Mendeley GAD-7 anxiety pipelines (`src/unified/` and `src/dashboard/unified_view.py`):

- **Side-by-Side Dual-Model Execution (`src/unified/framework.py`)**: Independently runs compatible Muse S stress pipelines (`task_only`, `baseline_calibrated`, `spectral_calibrated`) and the Emotiv EPOC+ anxiety screening pipeline without ever mixing incompatible hardware or fabricating a blended clinical diagnosis.
- **Exact Signed Local Explainable AI (`src/unified/explainability.py`)**:
  - **Random Forest Tree-Path (Saabas) Decomposition** (`base_value + Σ φ_j = predicted probability`) for all RF models (Stress 107, Stress 55, Anxiety 345).
  - **Linear Log-Odds Attribution** (`w_j · z_j`) for Task-Only Logistic Regression.
  - **Separate Uncertainty & Reliability Profiles**: Epistemic ensemble tree disagreement, predictive Shannon entropy, decision margin, temporal volatility, SQI channel status, and reliability tiers anchored to verified CV benchmarks.
- **Cross-Domain Feature Harmonization & Multidimensional Mapping (`src/unified/schema.py`, `src/unified/feature_analysis.py`)**:
  - Anatomically homologous regional mapping (`Frontal_L`, `Frontal_R`, `Temporal_L`, `Temporal_R`) with scale-consistent log powers, relative powers, ratios, entropy, PFD, and asymmetries (79 canonical features; 47 scale-invariant features).
  - Participant-level effect sizes (Cohen's *d*, Wilcoxon signed-rank, Mann–Whitney *U*, Benjamini–Hochberg FDR), 4×5 frequency-band × region heatmaps, within-cohort Spearman coupling, and real EPIStress EEG × NASA-TLX / Likert / Affect correlations.
  - 2D Multidimensional Stress–Anxiety Analytical Map (contrast-axis & shared PCA projections).
- **Multi-Task Learning, Fusion & Ablation Research (`scripts/experiment_unified_mtl_ablation.py`)**:
  - Evaluates a legitimate **PyTorch Masked-Loss Shared-Encoder MTL** architecture (`47 → 64 → 32`, separate `stress` and `anxiety` heads, zero fabricated cross-labels) against Single-Task MLP, feature-domain ablations, feature-level fusion, within-domain decision-level fusion, and cross-domain zero-shot transfer under strict 5-fold `StratifiedGroupKFold`.
  - Reports saved to `reports/unified_mtl_ablation_report.md`, `reports/unified_mtl_ablation_results.json`, and `reports/tables/unified_cross_domain_features.csv`.
- **Combined Research Report Export (`src/unified/report_generator.py`)**: One-click export of integrated Markdown (`.md`), structured JSON (`.json`), and cross-domain CSV (`.csv`) reports from View 8.

```powershell
# Reproduce Unified MTL & Ablation Research
python scripts/experiment_unified_mtl_ablation.py

# Run Full Test Suite (including Unified Framework & Security tests)
python -m unittest discover tests -v
```

---

## Privacy, Cybersecurity & Patient Data Protection

See [docs/SECURITY_AND_PRIVACY.md](docs/SECURITY_AND_PRIVACY.md) for the complete architecture, retention policy, and HTTPS/TLS deployment guidance.

```powershell
# One-time setup: external AES-256 key, SHA-256 model manifest & initial Admin account
python scripts/security_init.py
```

Key protections (`src/security/` and View **9. Privacy, Consent & Security Administration**):
- **Authentication & RBAC:** Memory-hard `scrypt` password hashing, lockout, session expiry, logout, and backend-enforced `administrator` / `researcher` permissions (no default passwords).
- **Encryption at Rest:** **AES-256-GCM** with AAD binding for uploaded EEG recordings and consent/identity metadata; keys stored outside the repo (`EPISTRESS_ENCRYPTION_KEY` or `~/.epistress_eeg/master.key`). Local Streamlit HTTP is **not** production HTTPS/TLS.
- **Hardened File Uploads:** Server-side UUID filenames, per-user isolated vault, content/signature & PII validation, 50 MB cap, in-memory decryption, automatic 24-hour retention cleanup.
- **Safe Deserialization:** SHA-256 manifest verification (`models/artifact_manifest.json`, fail-closed) before loading any `.joblib` model; `allow_pickle=False` for NumPy; header-checked `.mat` loading.
- **Consent & Pseudonymization:** Random UUIDv4 participant records, PII firewall blocking names/phones/emails/MRNs/SSNs/DOBs from ML pipelines, consent grant/withdrawal/deletion lifecycle (synthetic demo records only).
