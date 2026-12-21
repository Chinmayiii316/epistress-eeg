# Implementation Roadmap & Scientific Milestones

**Project Title**: Stress and Anxiety Detection in Epilepsy Patients Using EEG-Based Emotion Analysis  
**System Architecture**: Multi-Domain Feature Pipeline with Strict Participant-Independent Cross-Validation  
**Dataset**: EPIStress (Zenodo / Scientific Data 2024, 20 Epilepsy Patients, Muse S 4-Channel EEG)

---

## Roadmap Overview

```
Phase 1: Architecture, Configuration, Environment Diagnostics & Initial Tests  <-- [COMPLETED]
Phase 2: Ingestion & Verification of Real EPIStress Dataset                     <-- [READY UPON DOWNLOAD]
Phase 3: Validated Signal Preprocessing & Artifact Rejection
Phase 4: Multi-Domain Feature Extraction & Participant-Boundary Windowing
Phase 5: Machine Learning Baselines & Deep Learning Feasibility Study
Phase 6: Model Explainability (SHAP & Permutation) & Scientific Validation
Phase 7: Interactive Research Dashboard & Documentation Finalization
```

---

## Detailed Phase Breakdown & Acceptance Criteria

### Phase 1: Architecture, Configuration & Initial Tests (Status: COMPLETED)
- [x] Create modular, production-grade directory layout.
- [x] Author comprehensive TOML pipeline configuration (`configs/pipeline_config.toml`).
- [x] Author logging configuration (`configs/logging_config.json`).
- [x] Implement core configuration loader and path resolvers with fallback support.
- [x] Implement deterministic random seed manager across Python, NumPy, Scikit-Learn, and TensorFlow.
- [x] Implement mathematical zero-phase filtering (SOS Butterworth + notch) and signal quality checks.
- [x] Implement multi-domain feature extraction (Time domain, Hjorth parameters, Welch PSD, Frontal Alpha Asymmetry).
- [x] Implement participant-independent validation engine with zero-leakage assertions.
- [x] Develop comprehensive diagnostic script (`scripts/check_environment.py`).
- [x] Develop dataset scanner and inspection CLI (`scripts/inspect_dataset.py`).
- [x] Author unit tests for environment, configs, signal math, and leakage guards.
- [x] Verify all unit tests pass with zero errors.

### Phase 2: Ingestion & Verification of Real EPIStress Dataset (Status: PENDING DOWNLOAD)
- **Objective**: As soon as `EPIStress.zip` finishes downloading, inspect and document the genuine structure.
- **Milestones**:
  - Unpack `EPIStress.zip` into `data/raw/`.
  - Execute `python scripts/inspect_dataset.py` to index all 20 participants.
  - Document actual file formats (`.csv`, `.pickle`, or `.edf`).
  - Extract and verify exact channel columns: confirm presence of `AF7`, `AF8`, `TP9`, `TP10`, and reference `Fpz`.
  - Parse session markers, cognitive task tags (Stroop, N-Back, Sudoku, Arithmetic), and task difficulty indicators.
  - Inspect NASA-TLX workload questionnaires and 5-point Likert stress self-reports.
  - Generate an automated `dataset_inspection_report.json` cataloging sample counts, timestamps, and missing values.
- **Acceptance Criteria**:
  - All 20 participant recordings identified and cataloged.
  - Sampling frequency confirmed at 256 Hz.
  - Ground-truth label dictionary mapped to discrete cognitive stress classes without inventing unsupported anxiety diagnoses.

### Phase 3: Validated Signal Preprocessing & Artifact Rejection
- **Objective**: Clean and standardize multi-channel continuous EEG signals.
- **Milestones**:
  - Apply zero-phase Butterworth bandpass filter (0.5 – 45.0 Hz, 4th order SOS) to remove DC drift and high-frequency noise.
  - Apply 50 Hz and 60 Hz IIR notch filter to suppress power line interference.
  - Implement automated Signal Quality Index (SQI) to flag flatline electrodes (< 0.2 uV std) and extreme saturation (> 150 uV).
  - Verify zero temporal phase shift to preserve event and rhythm latencies.
  - Generate before/after filter PSD verification plots and save to `reports/figures/`.
- **Acceptance Criteria**:
  - Power line noise attenuated by > 20 dB.
  - No signal phase distortion introduced.
  - Artifact rejection logs record exact percentage of clean vs corrupted epochs per participant.

### Phase 4: Multi-Domain Feature Extraction & Boundary-Protected Windowing
- **Objective**: Transform continuous time-series into windowed feature vectors without participant contamination.
- **Milestones**:
  - Segment signals using 4.0-second sliding windows with 2.0-second step (50% overlap).
  - Guarantee 100% participant boundary isolation: windows never span across two participants.
  - Compute Time-Domain statistics: Mean, standard deviation, variance, skewness, kurtosis, RMS, peak-to-peak amplitude.
  - Compute Hjorth parameters: Activity, Mobility, Complexity.
  - Compute Welch PSD band powers: Delta (0.5-4 Hz), Theta (4-8 Hz), Alpha (8-13 Hz), Beta (13-30 Hz), Gamma (30-45 Hz), and relative powers.
  - Compute Frontal Alpha Asymmetry: FAA = ln(AF8_alpha) - ln(AF7_alpha).
  - Compute Temporoparietal Alpha Asymmetry: TAA = ln(TP10_alpha) - ln(TP9_alpha).
  - Compute Nonlinear metrics: Spectral Entropy and Petrosian Fractal Dimension.
  - Save extracted feature matrix to `data/features/epistress_features.parquet` (or CSV).
- **Acceptance Criteria**:
  - Feature matrix has zero NaN/Inf values.
  - Feature columns explicitly documented with physical units and mathematical formulation.
  - Provenance tracked for each epoch (participant ID, session, task, class label).

### Phase 5: Machine Learning Baselines & Deep Learning Feasibility Study
- **Objective**: Establish statistical baselines and evaluate classical and deep learning models.
- **Milestones**:
  - Establish `DummyClassifier` baselines (stratified and most_frequent) to determine empirical chance level.
  - Evaluate classical ML models: Logistic Regression, Linear SVM, RBF SVM, Random Forest Classifier.
  - Execute Leave-One-Subject-Out (LOSO) cross-validation across all 20 participants.
  - Fit feature scaling (StandardScaler) strictly inside each training fold to eliminate leakage.
  - Conduct deep learning feasibility assessment: evaluate 1D CNN and CNN-LSTM architectures on raw epochs *only if* data volume and validation design support them.
  - Run 100-iteration label permutation test to calculate statistical p-value against null hypothesis.
- **Acceptance Criteria**:
  - Model outperforms DummyClassifier with statistical significance (p < 0.05).
  - Macro-F1, balanced accuracy, sensitivity, and specificity reported per participant fold.
  - Zero cross-subject data leakage verified by automated assertions.

### Phase 6: Model Explainability (SHAP & Permutation) & Scientific Validation
- **Objective**: Unpack model decision mechanisms and assess neurophysiological validity.
- **Milestones**:
  - Compute global and fold-wise permutation feature importance.
  - Integrate SHAP (SHapley Additive exPlanations) for tree and linear models.
  - Correlate top explanatory features (e.g. FAA, frontal beta power) with neurophysiological literature on cognitive stress in epilepsy.
  - Document scientific limitations of attribution methods in low-channel (4-channel) wearable montages.
- **Acceptance Criteria**:
  - SHAP summary plots and importance rankings exported to `reports/figures/`.
  - Neurophysiological alignment explicitly analyzed in `reports/explainability_report.md`.

### Phase 7: Interactive Research Dashboard & Documentation Finalization
- **Objective**: Deliver a polished, scientifically honest Streamlit research application.
- **Milestones**:
  - Implement 5 functional dashboard views: Executive Summary, Signal Visualizer, Feature Space, LOSO Benchmarks, and Explainability.
  - Render actual experimental results loaded from completed runs (no fabricated data).
  - Prominently feature the Scientific Validity & Anxiety Scope statement.
  - Finalize all project documentation, dataset cards, and reproducibility runbooks.
- **Acceptance Criteria**:
  - Streamlit application launches cleanly via `streamlit run src/dashboard/app.py`.
  - All metrics match published experiment logs exactly.
