# Dataset Card: EPIStress

## 1. Dataset Summary
- **Dataset Name**: EPIStress: A Multimodal Dataset of Physiological Signals to Measure Cognitive Stress in Epilepsy Patients
- **Publication**: *Scientific Data* (Nature Portfolio), 2024
- **Repository**: Zenodo (`EPIStress.zip`, ~7.3 GB)
- **Primary Investigators**: Digital Health & Connected Care Research Groups
- **Participants**: 20 adult individuals with clinically confirmed epilepsy
- **Recording Environment**: Controlled laboratory protocol and situational in-situ monitoring

---

## 2. Sensor Hardware Specifications

### Electroencephalography (EEG)
- **Device**: Muse S Headband (Interaxon Inc.)
- **Channels**: 4 active dry/semi-dry electrodes
  - `AF7`: Left frontal cortex
  - `AF8`: Right frontal cortex
  - `TP9`: Left temporoparietal cortex
  - `TP10`: Right temporoparietal cortex
- **Reference Electrode**: `Fpz` (forehead center)
- **Sampling Frequency**: 256.0 Hz
- **ADC Resolution**: 12-bit (0.4 uV/bit)
- **Signal Dynamic Range**: Microvolts (uV)

### Auxiliary Wearable Modalities (Empatica E4)
- Photoplethysmography (PPG) -> Heart Rate & Blood Volume Pulse (64 Hz)
- Electrodermal Activity (EDA) -> Galvanic Skin Response (4 Hz)
- Skin Temperature (TEMP) (4 Hz)
- 3-Axis Accelerometer (ACC) (32 Hz)

---

## 3. Cognitive Stress Protocols & Experimental Tasks

Participants completed cognitive stressors with discrete difficulty tiers:
1. **Mental Arithmetic**: Serial subtraction tasks under time pressure.
2. **Stroop Color-Word Task**: Congruent vs. Incongruent stimuli eliciting cognitive interference.
3. **N-Back Task**: Working memory load (e.g. 1-back vs. 3-back).
4. **Sudoku**: Complex problem-solving at varying difficulty levels.

### Subjective Self-Reports
- **NASA-TLX (Task Load Index)**: 6 subscales (Mental Demand, Physical Demand, Temporal Demand, Performance, Effort, Frustration).
- **5-Point Likert Scales**: Per-task subjective stress and workload ratings.
- **Seizure Trigger Inventory**: Self-reported seizure-provoking and seizure-inhibiting factors.

---

## 4. Ground-Truth Labels & Target Formulations

| Target Formulation | Description | Feasibility in EPIStress |
|---|---|---|
| **Binary Cognitive Stress** | High Cognitive Workload vs. Low Cognitive Workload / Baseline | **Fully Supported** |
| **Multi-class Task Workload** | Stroop vs. N-Back vs. Arithmetic vs. Sudoku | **Fully Supported** |
| **Subjective Stress Concordance** | Binary split of post-task NASA-TLX or Likert score | **Supported** |
| **Clinical Anxiety Classification** | GAD-7 / STAI validated anxiety severity | **NOT SUPPORTED** (See boundary below) |
| **Seizure Prediction** | Pre-ictal vs. Inter-ictal prediction | **NOT SUPPORTED** (See boundary below) |

---

## 5. Critical Scientific Boundaries & Governance

> [!CAUTION]
> **ANXIETY CLASSIFICATION BOUNDARY**:
> The project title references *"Stress and Anxiety Detection in Epilepsy Patients Using EEG-Based Emotion Analysis"*.
> However, **EPIStress does NOT provide a dedicated, clinically validated anxiety ground-truth label** (such as the State-Trait Anxiety Inventory [STAI] or Generalized Anxiety Disorder 7-item scale [GAD-7]).
> 
> **Under strict scientific standards**:
> 1. We **do not invent** synthetic anxiety classes or relabel cognitive workload as clinical anxiety.
> 2. We investigate **cognitive stress and emotional workload** as objectively elicited by the experimental tasks.
> 3. We formally specify that validating true anxiety detection would require co-collecting psychometric anxiety inventories (e.g., STAI, GAD-7, HAM-A) administered by clinical neuropsychologists during ambulatory monitoring.
> 4. We do not claim medical device clearance, diagnostic validity, or seizure anticipation.
