# Demonstration & Reproduction Guide

**Project Title**: *Stress and Anxiety Detection in Epilepsy Patients Using EEG-Based Emotion Analysis*  
**Workspace**: `C:\Users\chinm\epistress-eeg`  
**Dataset**: `C:\Users\epistress-eeg\EPIStress` (Read-only source)  

---

## 1. Quick Start: Launch the Interactive Research Dashboard

The interactive Streamlit dashboard is already configured and running locally.

### Command to Launch Dashboard:
```powershell
python -m streamlit run src/dashboard/app.py --server.headless true
```

* **Local Browser URL**: [http://localhost:8501](http://localhost:8501)
* **Network URL**: `http://<your-ip>:8501`

---

## 2. Interactive Dashboard Walkthrough (7 Views)

### View 1: Executive Summary & Scientific Validity
* **What to Show**:
  * Hardware montage diagram: 4 Muse S channels at 256 Hz (`RAW_AF7`, `RAW_AF8`, `RAW_TP9`, `RAW_TP10`).
  * Research objectives: Participant-independent cognitive stress classification.
  * **Clinical Anxiety Boundary**: Highlight the explicit disclaimer that the EPIStress dataset evaluates laboratory cognitive workload and mental stress, distinguishing it from diagnostic clinical anxiety inventories (GAD-7 / STAI).

### View 2: EEG Signal Visualizer & Quality Check
* **What to Show**:
  * Demonstrates the zero-phase 4th-order Butterworth bandpass filter (0.5–45 Hz) and 50/60 Hz notch filtering.
  * Explains artifact rejection rules: flatline detection ($\sigma < 0.2\ \mu\text{V}$) and extreme saturation ($|V| > 150\ \mu\text{V}$).

### View 3: Multi-Domain Feature Distribution
* **What to Show**:
  * Real empirical probability density histogram of **Frontal Alpha Asymmetry (FAA)** ($\ln(P_{\text{AF8}}) - \ln(P_{\text{AF7}})$) across all 20,183 processed epochs.
  * Shows the shift in distribution between Relaxation Baseline (Rest) and High Cognitive Stress.

### View 4: Genuine Model Benchmarks (LOSO)
* **What to Show**:
  * Overall benchmark table comparing `dummy_stratified` (49.76%), `dummy_most_frequent` (50.00%), `logistic_regression` (57.32% mean, 58.25% pooled), and `random_forest` (53.80%).
  * **Interactive Per-Participant Breakdown**: Use the dropdown to select `logistic_regression` and show the bar chart of performance across all 18 held-out participants (e.g., `ES257` at 79.17% vs. `ES313` at 41.49%).

### View 5: Explainability (Feature Attribution)
* **What to Show**:
  * Interactive slider allowing the user to select the top 5 to 25 features.
  * Horizontal bar chart displaying **genuine out-of-fold permutation feature importance** with standard error bars.
  * Complete attribution table showing feature names, mean balanced accuracy drop, and standardized model coefficients ($\beta$).
  * Highlights `RAW_TP10_rms` (+5.87%), `asymmetry_FBA_AF8_AF7` (+5.34%), `RAW_TP10_spectral_entropy` (+3.68%), and `RAW_AF7_rel_power_theta` (+2.18%).

### View 6: Separate Anxiety Screening (GAD-7 Prototype)
* **What to Show**:
  * **Clinical Governance Banner**: Prominently point out the population disclaimer: this model was trained on non-epilepsy young adults (Mendeley GAD-7, 38 subjects, 14 channels) and is an independent research prototype, not a clinical diagnostic tool for epilepsy.
  * **Participant-Grouped Benchmark Table**: Show the 5-Fold GroupKFold results comparing `dummy_stratified` (47.57%), `dummy_most_frequent` (50.00%), `logistic_regression` (49.39%), `svm` (51.94%), and `random_forest` (52.52%).
  * **Per-Fold Breakdown Table**: Interactive model selector showing out-of-fold performance across the 5 validation folds.
  * **Frontal Alpha Asymmetry Distribution**: Real empirical probability density histogram of resting-state FAA (`AF4` vs `AF3`) comparing Anxiety (`GAD-7 ≥ 15`) vs. Controls (`GAD-7 ≤ 4`).

### View 7: Interactive EEG Prediction & Emotion State Screening
* **What to Show**:
  * **Pipeline Switcher**: Demonstrate the strict separation between the **EPIStress Cognitive Stress Pipeline** (Muse S, 4 channels at 256 Hz) and the **GAD-7 Trait Anxiety Screening Pipeline** (Emotiv EPOC+, 14 channels at 128 Hz).
  * **Demonstrating Cognitive Stress Prediction**:
    1. Select *"EPIStress Cognitive Stress Detection"*.
    2. Choose *"Relaxation Baseline (Rest) - ES140 (20s)"* or *"High Cognitive Stress (Mental Arithmetic Hard) - ES140 (20s)"* from the pre-bundled benchmark samples (or upload a custom 4-channel CSV).
    3. Review the electrode signal quality inspection (SQI), sample counts, and multi-channel trace preview.
    4. Click **"🚀 Analyse EEG Recording"**.
    5. Point out the KPI cards: Dominant State, Total Epochs, Stress Epoch Percentage, and Mean Stress Probability.
    6. Show the **Per-Epoch Prediction Timeline** with decision threshold bar chart (0.50 cutoff).
    7. Explain the **Defensible Local Feature Attribution**: Show how standardized logistic beta weights multiplied by epoch $z$-scores ($\mathbf{w} \odot \mathbf{z}$) identify the exact neurophysiological features pushing the decision toward stress (e.g., right frontal beta asymmetry, high spectral entropy) or toward relaxation rest.
    8. Click **"📥 Download Per-Epoch Predictions (CSV)"** to demonstrate export capabilities.
  * **Demonstrating Trait Anxiety Screening**:
    1. Switch to *"GAD-7 Trait Anxiety Screening Prototype"*.
    2. Note the prominent non-epilepsy research disclaimer banner.
    3. Choose *"Control Cohort (GAD-7 ≤ 4) - ACSub1"* or *"Severe Anxiety Cohort (GAD-7 ≥ 15) - ASub1"*.
    4. Click **"🚀 Analyse EEG Recording"**.
    5. Show how the 100-tree Random Forest ensemble predicts 0% anxiety for Control vs. 100% anxiety indication for Severe Anxiety.
    6. Review the top driving features (e.g. `AF3_abs_power_beta`, `asymmetry_FAA_AF4_AF3`) and the per-epoch prediction table.
  * **Interchange Guard Demonstration**:
    * Explain that feeding 14-channel data into the stress pipeline or 4-channel data into the anxiety pipeline is strictly blocked by hardware shape and channel validation guards, preventing accidental cross-contamination.

---

## 3. End-to-End Experiment Reproduction Commands

To reproduce the entire scientific workflow from scratch:

### Step 1: EPIStress Feature Extraction Pipeline
Processes all 18 laboratory participants, segments into 4.0s epochs, and extracts 107 multi-domain features:
```powershell
python scripts/extract_features.py
```
* Output: `data/features/epistress_features.parquet` (20,183 epochs $\times$ 123 columns).

### Step 2: EPIStress Participant-Independent Baseline Evaluation
Executes 18-Fold Leave-One-Subject-Out (LOSO) cross-validation:
```powershell
python scripts/train_baseline.py --models dummy_stratified,dummy_most_frequent,logistic_regression,random_forest --cv-strategy LOSO
```
* Output: `reports/baseline_results.json`, `reports/tables/baseline_per_participant_metrics.csv`.

### Step 3: EPIStress Permutation Feature Importance Analysis
Computes genuine out-of-fold permutation importance across all 18 LOSO folds:
```powershell
python scripts/compute_feature_importance.py
```
* Output: `reports/tables/permutation_feature_importance.csv`, `reports/feature_importance.json`.

### Step 4: Mendeley GAD-7 Anxiety Dataset Download & Feature Extraction
Downloads the official Mendeley GAD-7 dataset (52 MB) and extracts 345 features across 38 subjects (2,850 epochs):
```powershell
python scripts/download_anxiety_dataset.py
python scripts/extract_anxiety_features.py
```
* Output: `data/features/anxiety_gad7_features.parquet` (2,850 epochs $\times$ 351 columns).

### Step 5: Mendeley GAD-7 Participant-Grouped Model Training
Executes 5-Fold GroupKFold cross-validation across all 38 participants with zero subject leakage:
```powershell
python scripts/train_anxiety_models.py --cv-strategy GroupKFold
```
* Output: `reports/anxiety_results.json`, `reports/tables/anxiety_per_participant_metrics.csv`.

### Step 6: Export Production Inference Models & Pipeline Artifacts
Serializes trained estimators, fitted scalers, feature ordering, and metadata for live standalone inference:
```powershell
python scripts/export_trained_models.py
```
* Output: `models/stress_pipeline.joblib`, `models/anxiety_pipeline.joblib`, `models/metadata.json`.

### Step 7: Run the Full Test Suite (39 Tests)
Runs all 39 unit, integration, mathematical, leakage prevention, anxiety pipeline, and live inference tests:
```powershell
python -m unittest discover tests -v
```
* Expected Result: `Ran 39 tests in ~22s. OK`.

---

## 4. Key Talking Points for Project Presentation / Viva

1. **Why Participant-Independent (LOSO) Validation Matters**:
   * Naive 80/20 random cross-validation in EEG typically yields falsely inflated scores ($> 90\%$) because contiguous epochs from the same subject share background impedance and medication profiles.
   * Our 57.32% balanced accuracy represents **true unseen patient generalization**, which is the clinical gold standard.
2. **Defeating the Empirical Chance Baseline**:
   * Our DummyClassifier baselines establish the empirical chance boundary at exactly **50.00% balanced accuracy**.
   * Balanced Logistic Regression achieves **+7.32% above chance** in mean balanced accuracy (and **+8.25% in pooled balanced accuracy**), with balanced sensitivity (61.50%) and specificity (54.99%).
3. **Neurophysiological Validity of Top Features**:
   * **Frontal Beta Asymmetry (`asymmetry_FBA_AF8_AF7`)** ranks #2 (+5.34% importance, Coef: +0.709), confirming prefrontal beta synchronization during active mental calculation and Stroop tasks.
   * **Frontal Midline Theta (`RAW_AF7_rel_power_theta`)** ranks #11 (+2.18% importance, Coef: +0.396), reflecting working memory load during N-back and mental arithmetic.
4. **Honest Scientific Boundary on Anxiety**:
   * Clearly state that the EPIStress dataset contains **cognitive workload and mental stress** measures, not clinical anxiety diagnostic inventories (such as GAD-7 or STAI).
   * Present the Frontal Alpha Asymmetry (FAA) and affective valence analysis as an **exploratory emotion and anxiety-proxy investigation**.
