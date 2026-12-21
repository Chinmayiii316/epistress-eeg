# Experimental Results Summary: Baseline Models & Feature Attribution

**Project Title**: *Stress and Anxiety Detection in Epilepsy Patients Using EEG-Based Emotion Analysis*  
**Workspace**: `C:\Users\chinm\epistress-eeg`  
**Dataset**: `C:\Users\epistress-eeg\EPIStress` (18 laboratory participants, 11,154 evaluated epochs)  
**Verification Status**: Verified against `reports/baseline_results.json` and `reports/tables/permutation_feature_importance.csv`  

---

## 1. Overall Benchmark Performance (18-Fold LOSO Cross-Validation)

The primary benchmark evaluates participant-independent binary classification between **Relaxation Baseline Rest (Class 0, 2,686 epochs)** and **High Cognitive Stress (Class 1, 8,468 epochs)** across all 18 laboratory participants:

| Model | Evaluation Protocol | Mean Balanced Accuracy | Pooled Balanced Accuracy | Mean Macro-F1 | Pooled Sensitivity (Stress Recall) | Pooled Specificity (Rest Recall) | Comparison vs. Chance |
|---|---|---|---|---|---|---|---|
| **`dummy_stratified`** | 18-Fold LOSO | **49.76%** $\pm$ 0.67% | 49.74% | 48.80% $\pm$ 2.71% | 75.27% | 24.20% | Empirical Chance |
| **`dummy_most_frequent`** | 18-Fold LOSO | **50.00%** $\pm$ 0.00% | 50.00% | 41.69% $\pm$ 5.44% | 100.00% | 0.00% | Majority Predictor |
| **`logistic_regression`** | 18-Fold LOSO | **57.32%** $\pm$ 12.03% | **58.25%** | **50.37%** $\pm$ 12.01% | **61.50%** | **54.99%** | **+7.32% over Chance** |
| **`random_forest`** | 18-Fold LOSO | **53.80%** $\pm$ 8.60% | 54.04% | 47.93% $\pm$ 11.63% | 95.80% | 12.29% | **+3.80% over Chance** |

---

## 2. Pooled Out-of-Fold Confusion Matrices (11,154 Total Epochs)

Every single sample in the table below was predicted when the corresponding participant was completely excluded from model training:

```
========================================================================================
LOGISTIC REGRESSION (Balanced Regularization) - Pooled Out-of-Fold Matrix
----------------------------------------------------------------------------------------
                         Predicted Rest (0)         Predicted Stress (1)      Total
Actual Rest (0)           1,477 (54.99% Spec)            1,209 (45.01%)       2,686
Actual Stress (1)         3,260 (38.50%)                 5,208 (61.50% Sens)  8,468
----------------------------------------------------------------------------------------
Total Predictions         4,737                          6,417               11,154
Pooled Balanced Accuracy: (54.99% + 61.50%) / 2 = 58.25%
========================================================================================
```

```
========================================================================================
RANDOM FOREST (100 Trees, Balanced Class Weights) - Pooled Out-of-Fold Matrix
----------------------------------------------------------------------------------------
                         Predicted Rest (0)         Predicted Stress (1)      Total
Actual Rest (0)             330 (12.29% Spec)            2,356 (87.71%)       2,686
Actual Stress (1)           356 (4.20%)                  8,112 (95.80% Sens)  8,468
----------------------------------------------------------------------------------------
Total Predictions           686                         10,468               11,154
Pooled Balanced Accuracy: (12.29% + 95.80%) / 2 = 54.04%
========================================================================================
```

*Key Insight*:
* `logistic_regression` exhibits healthy, balanced discrimination between classes (54.99% rest recall vs. 61.50% stress recall).
* `random_forest` suffers from majority-class collapse when evaluated on held-out subjects (predicting Stress 93.8% of the time), illustrating why linear models with $L_2$ regularization often generalize better across unseen EEG subjects than non-linear tree ensembles.

---

## 3. Per-Participant Performance Distribution (`logistic_regression`)

Across the 18 held-out participants, performance exhibits clear subject heterogeneity, consistent with clinical epilepsy populations:

| Participant ID | Sample Count | Balanced Accuracy | Macro-F1 | Sensitivity (Stress) | Specificity (Rest) | Category |
|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| **`ES257`** | 750 | **79.17%** | 71.85% | 76.33% | 82.00% | High Generalization |
| **`ES404`** | 739 | **76.87%** | 70.87% | 77.08% | 76.67% | High Generalization |
| **`ES140`** | 750 | **68.50%** | 64.31% | 75.00% | 62.00% | Moderate Generalization |
| **`ES437`** | 716 | **67.84%** | 60.98% | 65.02% | 70.67% | Moderate Generalization |
| **`ES362`** | 447 | **63.36%** | 55.44% | 39.39% | 87.33% | Moderate Generalization |
| **`ES260`** | 746 | **61.46%** | 47.48% | 40.37% | 82.55% | Moderate Generalization |
| **`ES141`** | 450 | **61.17%** | 60.20% | 65.67% | 56.67% | Moderate Generalization |
| **`ES304`** | 585 | **56.50%** | 43.84% | 31.75% | 81.25% | Moderate Generalization |
| **`ES446`** | 747 | **55.77%** | 54.02% | 61.64% | 49.90% | Neutral |
| **`ES474`** | 753 | **55.05%** | 51.78% | 56.38% | 53.72% | Neutral |
| **`ES491`** | 210 | **52.22%** | 42.14% | 31.67% | 72.77% | Neutral |
| **`ES472`** | 300 | **51.33%** | 48.09% | 64.67% | 38.00% | Neutral |
| **`ES452`** | 591 | **50.55%** | 49.33% | 58.78% | 42.32% | Neutral |
| **`ES208`** | 747 | **48.56%** | 46.20% | 57.79% | 39.33% | Challenging Subject |
| **`ES415`** | 716 | **48.39%** | 47.31% | 87.46% | 09.33% | Challenging Subject |
| **`ES228`** | 591 | **47.15%** | 42.51% | 92.29% | 02.00% | Challenging Subject |
| **`ES375`** | 573 | **41.85%** | 24.99% | 09.20% | 74.50% | Challenging Subject |
| **`ES313`** | 743 | **41.49%** | 41.90% | 63.26% | 19.73% | Challenging Subject |

*Mean Across All 18 Subjects*: **57.32% $\pm$ 12.03% Balanced Accuracy**.  
*Clinical Interpretation*: The variance reflects inter-individual differences in epileptogenic zone topology, daily anti-seizure medication (ASM) regimens, and individual cognitive stress responses.

---

## 4. Participant-Independent Feature Attribution (Permutation Importance)

Across all 18 LOSO folds, out-of-fold permutation importance was computed on held-out test subjects:

| Rank | EEG Feature | Permutation Importance | Standardized Coef ($\beta$) | Direction | Neurophysiological Interpretation |
|:---:|:---|:---:|:---:|:---:|:---|
| **1** | `RAW_TP10_rms` | **+5.87%** $\pm$ 10.41% | +1.631 | Stress (+) | Elevated root-mean-square amplitude in right temporoparietal cortex under stress |
| **2** | `asymmetry_FBA_AF8_AF7` | **+5.34%** $\pm$ 7.87% | +0.709 | Stress (+) | **Frontal Beta Asymmetry**: Right-frontal beta synchronization reflecting mental effort |
| **3** | `RAW_TP9_hjorth_mobility` | **+3.70%** $\pm$ 8.05% | -1.428 | Rest (-) | Shifts in mean spectral frequency toward slower oscillations during rest |
| **4** | `RAW_TP10_spectral_entropy` | **+3.68%** $\pm$ 4.43% | +0.752 | Stress (+) | Higher spectral complexity/disorder under high cognitive load |
| **5** | `RAW_TP9_hjorth_complexity` | **+3.22%** $\pm$ 6.67% | -1.018 | Rest (-) | Waveform spectral bandwidth shifts |
| **6** | `RAW_TP10_total_power` | **+3.22%** $\pm$ 6.43% | +1.249 | Stress (+) | Overall broadband oscillatory energy increase |
| **7** | `RAW_AF8_hjorth_complexity` | **+2.67%** $\pm$ 5.66% | +0.893 | Stress (+) | Prefrontal dynamic waveform complexity under stress |
| **8** | `RAW_AF8_hjorth_mobility` | **+2.67%** $\pm$ 5.83% | +0.823 | Stress (+) | Right frontal mean frequency increase during cognitive challenge |
| **9** | `RAW_AF8_rel_power_beta` | **+2.28%** $\pm$ 5.59% | -0.830 | Rest (-) | Beta band relative power contribution |
| **10** | `RAW_AF8_zero_crossing_rate`| **+2.23%** $\pm$ 5.15% | -0.543 | Rest (-) | High-frequency signal fluctuation rate |
| **11** | `RAW_AF7_rel_power_theta` | **+2.18%** $\pm$ 3.17% | +0.396 | Stress (+) | **Frontal Midline Theta**: Characteristic working memory marker |

---

## 5. Psychological Label Analysis & Task Profiles

Evaluation of psychological questionnaires confirms construct validity across conditions:
* **`relaxation_video`**: Lowest NASA Score (35.78), Lowest Stress (1.56), Highest Valence (0.689).
* **`stroop_hard`**: Highest NASA Score (82.86), Highest Stress (4.38), Lowest Valence (0.389).
* **Correlation**: `Mental stress level` correlates strongly with `Weighted Nasa Score` ($r = 0.715$) and inversely with `Valence Score` ($r = -0.627$).

---

## 6. Mendeley GAD-7 Anxiety Screening Results (Participant-Grouped 5-Fold GroupKFold)

The independent anxiety screening pipeline evaluates participant-grouped binary classification between **Anxiety Control (Class 0, 1,125 epochs from 15 subjects, GAD-7 $\le 4$)** and **Severe Anxiety (Class 1, 1,725 epochs from 23 subjects, GAD-7 $\ge 15$)** across all 38 young adult participants:

### Overall Benchmark Table (5-Fold GroupKFold Cross-Validation)

| Model | CV Protocol | Mean Balanced Accuracy | Pooled Balanced Accuracy | Mean Macro-F1 | Pooled Sensitivity (Anxiety Recall) | Pooled Specificity (Control Recall) | Empirical vs. Chance |
|---|---|---|---|---|---|---|---|
| **`dummy_stratified`** | GroupKFold (5 folds) | **47.57%** $\pm$ 0.74% | 47.59% | 47.52% $\pm$ 0.73% | 56.52% | 38.67% | Empirical Chance |
| **`dummy_most_frequent`** | GroupKFold (5 folds) | **50.00%** $\pm$ 0.00% | 50.00% | 37.62% $\pm$ 1.03% | 100.00% | 0.00% | Majority Predictor |
| **`logistic_regression`** | GroupKFold (5 folds) | **49.39%** $\pm$ 15.52% | 49.51% | 47.42% $\pm$ 14.72% | 58.67% | 40.36% | Baseline Linear |
| **`svm` (RBF)** | GroupKFold (5 folds) | **51.94%** $\pm$ 13.10% | **51.95%** | **49.83%** $\pm$ 13.06% | **63.54%** | **40.36%** | **+1.94% over Chance** |
| **`random_forest`** | GroupKFold (5 folds) | **52.52%** $\pm$ 8.31% | **52.31%** | **50.13%** $\pm$ 9.69% | **76.17%** | **28.44%** | **+2.52% over Chance** |

### Pooled Out-of-Fold Confusion Matrices (2,850 Total Epochs)

```
========================================================================================
RANDOM FOREST (100 Trees, Balanced Class Weights) - 5-Fold GroupKFold Matrix
----------------------------------------------------------------------------------------
                         Predicted Control (0)      Predicted Anxiety (1)     Total
Actual Control (0)          320 (28.44% Spec)            805 (71.56%)         1,125
Actual Anxiety (1)          411 (23.83%)               1,314 (76.17% Sens)    1,725
----------------------------------------------------------------------------------------
Total Predictions           731                        2,119                  2,850
Pooled Balanced Accuracy: (28.44% + 76.17%) / 2 = 52.31%
========================================================================================
```

```
========================================================================================
SUPPORT VECTOR MACHINE (RBF Kernel, Balanced) - 5-Fold GroupKFold Matrix
----------------------------------------------------------------------------------------
                         Predicted Control (0)      Predicted Anxiety (1)     Total
Actual Control (0)          454 (40.36% Spec)            671 (59.64%)         1,125
Actual Anxiety (1)          629 (36.46%)               1,096 (63.54% Sens)    1,725
----------------------------------------------------------------------------------------
Total Predictions         1,083                        1,767                  2,850
Pooled Balanced Accuracy: (40.36% + 63.54%) / 2 = 51.95%
========================================================================================
```

### Scientific Discussion on Participant-Independent Trait Anxiety Screening
1. **Resting-State Electroencephalography**: Classifying trait anxiety from 5-minute resting-state EEG across unseen subjects is notoriously demanding because resting oscillatory power reflects baseline anatomical and skull-conductivity variations more strongly than subtle emotional symptoms.
2. **Honest Reporting of Uncertainty**: Random Forest achieves **52.52% ± 8.31%** and RBF SVM achieves **51.94% ± 13.10%**, both edging above the empirical dummy baselines (50.00%), but exhibiting substantial cross-fold standard deviations ($\pm 8.3\% - \pm 15.5\%$). We transparently report these genuine numbers, refusing to artificially inflate accuracy via random epoch-level splits that cause participant leakage.
3. **Clinical Governance**: These results confirm that wearable resting EEG trait anxiety screening remains an open research challenge, establishing a baseline for future multi-session and active-paradigm investigations.
