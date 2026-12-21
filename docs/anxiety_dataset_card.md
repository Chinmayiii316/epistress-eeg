# Dataset Card: Mendeley GAD-7 Anxiety EEG Dataset

**Official Title**: *Multi-channel Wireless EEG Recordings of Young Adults for Anxiety Screening based on GAD-7*  
**Hosting Repository**: Mendeley Data  
**Version**: Version 2  
**Dataset Page**: [https://data.mendeley.com/datasets/rh3fy75zdv/2](https://data.mendeley.com/datasets/rh3fy75zdv/2)  
**Permanent DOI**: [10.17632/rh3fy75zdv.2](http://doi.org/10.17632/rh3fy75zdv.2)  
**Originating Institution**: Biomedical Instrumentation and Signal Processing Lab (BISPL), Department of Electrical and Electronic Engineering (EEE), Independent University, Bangladesh (IUB)  
**Ethical Approval**: Institutional Review Board (IRB), Independent University, Bangladesh  

---

## 1. Study Population & Cohort Profile

* **Participants**: 38 young adult university students aged 18–25 years.
* **Recording Paradigm**: Eyes-closed resting state for 5 minutes (300 seconds) in an acoustically and electrically attenuated room.
* **Clinical Population**: General university student population (**Non-Epilepsy**).
* **Clinical Boundary**: This dataset represents trait anxiety screening in young adults, **not** an epilepsy cohort. It is evaluated strictly as an independent research prototype.

---

## 2. Clinical Instrument & Ground-Truth Grouping (GAD-7)

Prior to EEG acquisition, participants completed the validated **Generalized Anxiety Disorder 7-item (GAD-7)** scale:
* **GAD-7 Scoring**: 7 items rated from 0 ("Not at all") to 3 ("Nearly every day"), total score range: 0 to 21.
* **Severe Anxiety Group (Class 1, `ASub1` – `ASub23`)**:
  * Inclusion criteria: $\text{GAD-7} \ge 15$ (indicative of severe generalized anxiety).
  * Cohort count: **23 participants**.
* **Anxiety Control Group (Class 0, `ACSub1` – `ACSub15`)**:
  * Inclusion criteria: $\text{GAD-7} \le 4$ (indicative of minimal or absent anxiety).
  * Cohort count: **15 participants**.
* **Contrast Design**: Clean extreme-groups contrast isolating clear symptomatic differentiation while excluding ambiguous intermediate scores (5–14).

---

## 3. EEG Acquisition Hardware & Montage

* **Hardware Device**: Wireless Emotiv EPOC+ 14-channel research headset.
* **Electrode Montage (International 10–20 System)**:
  * **Frontal (8 channels)**: `AF3`, `F7`, `F3`, `FC5`, `AF4`, `F4`, `F8`, `FC6`
  * **Temporal (2 channels)**: `T7`, `T8`
  * **Parietal (2 channels)**: `P7`, `P8` (Reference electrodes at `P3` and `P4`)
  * **Occipital (2 channels)**: `O1`, `O2`
* **Sampling Frequency ($f_s$)**: **128 Hz**.
* **ADC Resolution**: 14-bit with 16-bit digital resolution.
* **Recording Duration**: 300 seconds (5 minutes) per participant.
* **Sample Count**: $300\text{ s} \times 128\text{ Hz} = \mathbf{38,400\text{ samples}}$ per channel.

---

## 4. File Structure & Local Storage

* **Local Landing Path**: `C:\Users\chinm\epistress-eeg\data\raw\anxiety_gad7\extracted\Multi-channel Wireless EEG Recordings of Young Adu\`
* **Format**: MATLAB `.mat` files containing variable `'EEGData'` of shape `(38400, 14)`.
* **File Inventory**:
  * 23 Anxiety files: `ASub1.mat` through `ASub23.mat`
  * 15 Control files: `ACSub1.mat` through `ACSub15.mat`
* **Total Raw Data Size**: ~52.3 MB.

---

## 5. Segmentation & Feature Table Specifications

* **Segmentation**: Non-overlapping 4.0-second epochs ($4.0\text{ s} \times 128\text{ Hz} = 512\text{ samples}$).
* **Yield**: Exactly 75 epochs per participant $\times$ 38 participants = **2,850 epochs**:
  * Anxiety (Class 1): 1,725 epochs (23 subjects)
  * Control (Class 0): 1,125 epochs (15 subjects)
* **Feature Dimension**: **345 electrophysiological features** (Time-domain statistics, Hjorth parameters, Welch PSD band powers, Frontal/Temporal/Parietal/Occipital Alpha and Beta Asymmetries, Spectral Entropy, Petrosian Fractal Dimension).
* **Parquet File**: `data/features/anxiety_gad7_features.parquet` (2,850 rows $\times$ 351 columns).
