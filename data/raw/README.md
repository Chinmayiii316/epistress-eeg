# Raw EPIStress Dataset Directory

This directory is the landing location for the **EPIStress** dataset.

## Dataset Specifications
- **Source Paper**: "EPIStress: A multimodal dataset of physiological signals to measure cognitive stress in epilepsy patients" (Scientific Data, 2024).
- **Public Archive**: Zenodo (`EPIStress.zip`, ~7.3 GB).
- **Participants**: 20 individuals with confirmed epilepsy.
- **EEG Hardware**: Muse S headband (4 channels: AF7, AF8, TP9, TP10; reference at Fpz; sampling rate 256 Hz).
- **Other Modalities**: Empatica E4 wristband (PPG, EDA, Temp, Acc).
- **Cognitive Stress Tasks**: Mental Arithmetic, Stroop Task, N-Back, Sudoku (with discrete difficulty levels: e.g. low vs high stress / cognitive workload).

## Instructions for Extraction
Once your download of `EPIStress.zip` is complete:
1. Extract the contents directly into this directory (`data/raw/`).
2. Run the automated inspection tool to verify integrity and structure:
   ```bash
   python scripts/inspect_dataset.py
   ```
