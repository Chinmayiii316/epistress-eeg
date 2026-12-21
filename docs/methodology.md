# Research Methodology: EEG Signal Processing, Feature Engineering & Evaluation

**Project Title**: *Stress and Anxiety Detection in Epilepsy Patients Using EEG-Based Emotion Analysis*  
**Workspace**: `C:\Users\chinm\epistress-eeg`  
**Dataset**: `C:\Users\epistress-eeg\EPIStress` (20 participants, Muse S 4-channel EEG, 256 Hz)  

---

## 1. Scientific Context & Neurophysiological Foundations

In clinical neurology, patients with epilepsy consistently report acute emotional distress and cognitive overload as primary precipitants for epileptic seizures. Acute cognitive stress activates the Sympathetic Nervous System (SNS) and Hypothalamic-Pituitary-Adrenal (HPA) axis, altering oscillatory dynamics across prefrontal and temporoparietal cortices.

### Hardware Montage (Muse S 4-Channel Configuration at 256 Hz):
* **`RAW_AF7`**: Left Anterior Prefrontal Cortex (10–20 electrode system)
* **`RAW_AF8`**: Right Anterior Prefrontal Cortex
* **`RAW_TP9`**: Left Temporoparietal Junction
* **`RAW_TP10`**: Right Temporoparietal Junction

### Neurophysiological Mechanisms:
1. **Frontal Alpha Attenuation (Desynchronization)**: Cognitive challenge suppresses prefrontal alpha band power (8–13 Hz), reflecting active cortical recruitment.
2. **Frontal Alpha Asymmetry (FAA)**:
   $$\text{FAA} = \ln(P_{\text{alpha, AF8}}) - \ln(P_{\text{alpha, AF7}})$$
   *Rooted in Davidson’s Approach-Withdrawal Model of Hemispheric Specialization*:
   * Lower right-frontal alpha power relative to left (negative FAA) reflects right-hemispheric hyperactivity, associated with withdrawal motivation, negative affect, and acute stress.
   * Lower left-frontal alpha power relative to right (positive FAA) reflects approach motivation and positive valence.
3. **Frontal Beta Asymmetry (FBA) & Beta Synchronization (13–30 Hz)**:
   $$\text{FBA} = \ln(P_{\text{beta, AF8}}) - \ln(P_{\text{beta, AF7}})$$
   Reflects active cortical vigilance, selective attention, and executive mental effort during mathematical and cognitive problem solving.
4. **Frontal Midline Theta (4–8 Hz)**:
   Increases during working memory retrieval, mental arithmetic, and focused executive control.

---

## 2. Digital Signal Processing Pipeline

```
Raw EEG (256 Hz)
  │
  ├──> Zero-Phase Butterworth Bandpass Filter (0.5 – 45.0 Hz, 4th Order SOS)
  │      y[n] = filtfilt(H_SOS, x[n]) — Guaranteed zero phase delay
  │
  ├──> IIR Notch Filters (50 Hz & 60 Hz, Q=30)
  │      Suppresses AC powerline interference
  │
  ├──> Automated Signal Quality Assessment (SQI)
  │      - Flatline Check: Flags channels with std < 0.2 µV
  │      - Saturation Check: Flags epochs where |V| > 150 µV for > 5% duration
  │
  ├──> Non-Overlapping Epoch Segmentation (4.0 seconds = 1024 samples)
  │      Preserves participant ID, session, task, and timestamps
  │
  └──> Multi-Domain Feature Extraction (107 Electrophysiological Features)
```

---

## 3. Multi-Domain Feature Engineering (107 Dimensions)

For each 4.0-second epoch $x[n]$ ($N = 1024$ samples at $f_s = 256\text{ Hz}$):

### 3.1 Time-Domain Statistics (4 channels $\times$ 5 features = 20 features)
* Mean, Standard Deviation ($\sigma$), Root Mean Square ($\text{RMS} = \sqrt{\frac{1}{N}\sum x[n]^2}$), Peak-to-Peak Amplitude ($\max - \min$), and Zero-Crossing Rate.

### 3.2 Hjorth Parameters (4 channels $\times$ 3 features = 12 features)
1. **Activity** (Signal Variance):
   $$\text{Activity} = \sigma_x^2 = \frac{1}{N}\sum_{n=1}^N (x[n] - \mu_x)^2$$
2. **Mobility** (Mean Frequency):
   $$\text{Mobility} = \sqrt{\frac{\text{Var}(x'[n])}{\text{Var}(x[n])}}$$
3. **Complexity** (Spectral Bandwidth / Frequency Spread):
   $$\text{Complexity} = \frac{\text{Mobility}(x'[n])}{\text{Mobility}(x[n])}$$

### 3.3 Frequency-Domain Welch Power Spectral Density (4 channels $\times$ 16 features = 64 features)
Computed using a 2.0-second Hanning window with 50% overlap ($K$ segments):
$$P(f) = \frac{1}{K}\sum_{k=1}^K |X_k(f)|^2$$
Five classical EEG frequency bands:
* **Delta ($\delta$)**: 0.5 – 4.0 Hz
* **Theta ($\theta$)**: 4.0 – 8.0 Hz
* **Alpha ($\alpha$)**: 8.0 – 13.0 Hz
* **Beta ($\beta$)**: 13.0 – 30.0 Hz
* **Gamma ($\gamma$)**: 30.0 – 45.0 Hz

Band powers are extracted via numerical integration ($P_{\text{band}} = \int_{f_1}^{f_2} P(f) df$):
* **Absolute Band Power**: $\ln(P_{\text{band}} + 10^{-12})$
* **Relative Band Power**: $\text{RBP}_{\text{band}} = \frac{P_{\text{band}}}{\sum_{b} P_b}$
* **Ratios**: $\frac{\theta}{\beta}$ (slow/fast ratio), $\frac{\theta}{\alpha}$, $\frac{\beta}{\alpha + \theta}$ (engagement index)
* **Total Power**: $\int_{0.5}^{45.0} P(f) df$

### 3.4 Hemispheric Asymmetry Indices (3 features)
* **Frontal Alpha Asymmetry (FAA)**: $\ln(P_{\alpha, \text{AF8}}) - \ln(P_{\alpha, \text{AF7}})$
* **Frontal Beta Asymmetry (FBA)**: $\ln(P_{\beta, \text{AF8}}) - \ln(P_{\beta, \text{AF7}})$
* **Temporoparietal Alpha Asymmetry (TAA)**: $\ln(P_{\alpha, \text{TP10}}) - \ln(P_{\alpha, \text{TP9}})$

### 3.5 Nonlinear Complexity & Entropy (4 channels $\times$ 2 features = 8 features)
* **Spectral Entropy**: Normalized Shannon entropy over the discrete power spectrum:
  $$H_{\text{spec}} = -\frac{1}{\log_2(M)}\sum_{i=1}^M p_i \log_2(p_i), \quad p_i = \frac{P(f_i)}{\sum P(f)}$$
* **Petrosian Fractal Dimension (PFD)**: Rapid measure of signal dimensional complexity based on sign changes in the first derivative:
  $$\text{PFD} = \frac{\log_{10}(N)}{\log_{10}(N) + \log_{10}\left(\frac{N}{N + 0.4 N_\Delta}\right)}$$

Total feature dimension: $20 + 12 + 64 + 3 + 8 = \mathbf{107}\text{ features}$.

---

## 4. Participant-Independent Evaluation Protocol

### 4.1 Strict Participant-Independent Leave-One-Subject-Out (LOSO)
Standard random cross-validation in physiological machine learning yields artificially inflated performance (frequently $> 90\%$) because contiguous epochs from the same subject share background impedance, skull thickness, and medication profiles.

Our framework enforces **18-Fold Leave-One-Subject-Out (LOSO)**:
1. In each fold $k \in \{1, \dots, 18\}$, participant $k$ is held out as the unseen test subject.
2. The remaining 17 participants form the training set.
3. Feature normalization (`StandardScaler`) is fitted **strictly on the 17 training subjects**:
   $$\mu_{\text{train}}, \sigma_{\text{train}} = \text{fit}(X_{\text{train}})$$
4. The test participant is transformed using the training scaler:
   $$X_{\text{test, scaled}} = \frac{X_{\text{test}} - \mu_{\text{train}}}{\sigma_{\text{train}}}$$
5. An automated assertion confirms zero leakage: $\text{Subjects}_{\text{train}} \cap \text{Subjects}_{\text{test}} \equiv \emptyset$.

### 4.2 Out-of-Fold Permutation Feature Importance
Feature attribution is evaluated across all 18 folds:
* For each fold, each feature in the test fold is randomly shuffled 5 times.
* The degradation in **Balanced Accuracy** on the held-out subject is measured:
  $$\Delta \text{BalAcc}_j = \text{BalAcc}_{\text{baseline}} - \text{BalAcc}_{\text{permuted}, j}$$
* Averaging across all 18 folds yields true participant-independent feature importance.

---

## 5. Psychological Constructs & Scientific Boundaries

```
+----------------------------------------------------------------------------------------------------+
| CONSTRUCT BOUNDARIES & OPERATIONAL MEASURES IN EPISTRESS                                          |
+----------------------+---------------------------------------+-------------------------------------+
| Construct            | Conceptual Definition                 | EPIStress Operational Measure       |
+----------------------+---------------------------------------+-------------------------------------+
| Cognitive Workload   | Demand placed on working memory and   | NASA-TLX Dimensions                 |
|                      | executive resources by task demands.  | (Mental/Temporal Demand)            |
+----------------------+---------------------------------------+-------------------------------------+
| Mental Effort        | Voluntary cognitive mobilization      | Likert Effort Rating (1–5),         |
|                      | invested to meet task goals.          | Mid-frontal Theta Power             |
+----------------------+---------------------------------------+-------------------------------------+
| Cognitive Stress     | Psychophysiological strain when task  | Binary Target (Rest vs. Stress),    |
|                      | demands strain coping mechanisms.     | Likert Stress Rating (1–5)          |
+----------------------+---------------------------------------+-------------------------------------+
| Affect (Valence)     | Hedonic tone (pleasant vs unpleasant) | SAM Valence Score (0.0 to 1.0)      |
|                      | along Russell's circumplex model.     |                                     |
+----------------------+---------------------------------------+-------------------------------------+
| Arousal              | General activation level of central   | SAM Arousal Score (0.0 to 1.0)      |
|                      | and autonomic nervous systems.        |                                     |
+----------------------+---------------------------------------+-------------------------------------+
| Clinical Anxiety     | Prospective threat anticipation with  | NOT PRESENT IN EPISTRESS            |
|                      | autonomic tension and chronic worry.  | (Requires GAD-7, STAI, or DSM-5)    |
+----------------------+---------------------------------------+-------------------------------------+
```

*Scientific Policy*:
Our project title is preserved as *"Stress and Anxiety Detection in Epilepsy Patients Using EEG-Based Emotion Analysis"*. We report our supervised results as validated **cognitive stress detection** and our Frontal Alpha Asymmetry and affective analyses as **exploratory emotion and anxiety-proxy investigations**.

---

## 6. Independent Anxiety Screening Pipeline (Mendeley GAD-7 Cohort)

To address the anxiety-screening dimension of our project title with genuine ground truth, an independent pipeline was developed using the publicly available dataset: *Multi-channel Wireless EEG Recordings of Young Adults for Anxiety Screening based on GAD-7* (Mendeley Data v2).

### 6.1 Cohort & Acquisition Parameters
* **Participants**: 38 young adults (23 Anxiety with GAD-7 $\ge 15$, 15 Controls with GAD-7 $\le 4$).
* **Hardware**: 14-channel Emotiv EPOC+ at 128 Hz (`AF3`, `F7`, `F3`, `FC5`, `T7`, `P7`, `O1`, `O2`, `P8`, `T8`, `FC6`, `F4`, `F8`, `AF4`).
* **Duration**: 5 minutes resting state (38,400 samples per channel).

### 6.2 Preprocessing at 128 Hz
1. **DC Offset Removal**: Subtract channel mean (re-centering signals from 4,000 µV ADC bias to 0 µV).
2. **Zero-Phase Bandpass**: 4th-order SOS Butterworth filter (0.5 – 45.0 Hz).
3. **Notch Filter**: 50 Hz IIR notch filter ($Q=30$).

### 6.3 Segmentation & Feature Space (345 Features)
* **Epoch Length**: 4.0 seconds (512 samples at 128 Hz), non-overlapping ($75\text{ epochs/subject} \times 38\text{ subjects} = 2,850\text{ epochs}$).
* **Features per Channel (14 channels $\times$ 24 features = 336 features)**:
  * Time-domain: mean, std, RMS, peak-to-peak, zero-crossing rate.
  * Hjorth: activity, mobility, complexity.
  * Welch PSD (2.0s window, 50% overlap): absolute and relative band powers for Delta, Theta, Alpha, Beta, Gamma; $\frac{\theta}{\beta}$, $\frac{\theta}{\alpha}$, $\frac{\beta}{\alpha+\theta}$ ratios; total power.
  * Nonlinear: normalized Spectral Entropy and Petrosian Fractal Dimension.
* **Hemispheric Asymmetries (9 features)**:
  * Frontal Alpha: `FAA_AF4_AF3`, `FAA_F4_F3`, `FAA_F8_F7`.
  * Frontal Beta: `FBA_AF4_AF3`, `FBA_F4_F3`, `FBA_F8_F7`.
  * Temporal (`TAA_T8_T7`), Parietal (`PAA_P8_P7`), and Occipital (`OAA_O2_O1`) Alpha Asymmetries.

### 6.4 Participant-Grouped Cross-Validation (GroupKFold)
* 5-Fold GroupKFold partitioning 38 participants into disjoint folds (7–8 held-out participants per fold).
* All 75 epochs for a given participant reside exclusively in either the training set or test set.
* `StandardScaler` fitted strictly on training folds.

### 6.5 Population Separation Disclaimer
The anxiety model is an **exploratory research prototype** trained on young adults without epilepsy. It is maintained strictly separate from the EPIStress pipeline and is not claimed as a validated diagnostic tool for clinical epilepsy.
