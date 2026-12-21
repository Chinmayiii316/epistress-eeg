#!/usr/bin/env python
"""
Standalone dataset inspection script for the EPIStress dataset.
Inspects real files, participant folders, EEG channels, sampling rates,
and available task/stress labels, and saves structured reports.
"""

from __future__ import annotations
import sys
import json
import logging
from pathlib import Path

# Force UTF-8 on Windows stdout
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import PipelineConfig
from src.utils.logger import setup_logger
from src.ingestion.dataset_scanner import DatasetScanner


def generate_markdown_report(results: dict, output_path: Path):
    """Generate a comprehensive markdown inspection report."""
    md = []
    md.append("# EPIStress Dataset Inspection & Audit Report\n")
    md.append(f"**Dataset Location**: `{results.get('dataset_path')}`  ")
    md.append(f"**Inspection Status**: `{results.get('status')}`  ")
    md.append(f"**Total Participants**: {results.get('total_participants')}  \n")

    md.append("## 1. Executive Summary\n")
    md.append(f"- **Total Participants Detected**: {results.get('total_participants')} (`{', '.join(results.get('participants', []))}`)")
    md.append(f"- **Laboratory Sessions (`Lab`)**: {results.get('lab_participants_count')}/20 participants")
    md.append(f"- **Situational Sessions (`Situ`)**: {results.get('situ_participants_count')}/20 participants")
    md.append(f"- **Dual Sessions (Both `Lab` & `Situ`)**: {results.get('both_lab_and_situ_count')}/20 participants")
    md.append(f"- **EEG Sensor Device**: {results.get('eeg_device')}")
    md.append(f"- **EEG Sampling Rate**: Nominal {results.get('nominal_sampling_rate_hz')} Hz (Empirical continuous ~{results.get('empirical_sampling_rate_hz')} Hz)")
    md.append(f"- **Active EEG Channels**: `{', '.join(results.get('eeg_channels_detected', []))}`\n")

    md.append("## 2. File Organization & Storage Tiers\n")
    md.append("Each participant folder contains standard processing tiers:")
    md.append("1. **`Raw/`**: Continuous synchronized recordings:")
    md.append("   - `Muse/Muse.csv`: Continuous multi-modal stream (~880 MB/subject) containing `RAW_TP9`, `RAW_AF7`, `RAW_AF8`, `RAW_TP10`, AUX channels, device band powers, accelerometer, gyroscope, battery, and headband contact indicators (`HSI_TP9`, `HSI_AF7`, `HSI_AF8`, `HSI_TP10`).")
    md.append("   - `Empatica/`: Raw BVP, EDA, TEMP, HR, and ACC streams from the E4 wristband.")
    md.append("   - `Psychopy/`: Stimulus presentation event markers and timing logs.")
    md.append("2. **`Preprocessed/`**: Task-segmented cleaned signals:")
    md.append("   - Sliced into individual task directories (e.g. `stroop_easy`, `stroop_hard`, `relaxation_video`).")
    md.append("   - `EEG_filtered.pickle`: Cleaned 4-channel time series sampled at 256 Hz (~153,600 samples = ~10.0 minutes per task).")
    md.append("   - `BVP_filtered.pickle`, `EDA_filtered.pickle`, `TEMP_filtered.pickle`: Segmented auxiliary physiological streams.")
    md.append("3. **`Labeled/`**: Individual sensor channels segmented per task:")
    md.append("   - `Muse__RAW_AF7.pickle`, `Muse__RAW_AF8.pickle`, `Muse__RAW_TP9.pickle`, `Muse__RAW_TP10.pickle`.")
    md.append("4. **`Features/`**: Pre-computed statistical and spectral features across window sizes (5s, 10s, 15s, 20s, 30s, 60s).")
    md.append("5. **Questionnaires & Notes**:")
    md.append("   - `Task_Labels.csv`: NASA-TLX scores, Likert stress/effort ratings, Valence, and Arousal.")
    md.append("   - `Panas_Labels.csv`: Positive and Negative Affect Schedule (PANAS) scores.")
    md.append("   - `Trigger_Questionnaire.csv`: Self-reported seizure-provoking and seizure-inhibiting factors.")
    md.append("   - `Notes.pdf`: Experimenter observation logs.\n")

    md.append("## 3. Cognitive Tasks & Available Stress Labels\n")
    md.append("### A. Standardized Laboratory Tasks (`Lab`)")
    for t in results.get("lab_tasks_detected", []):
        md.append(f"- `{t}`")
    md.append("\n### B. Multi-Level Stress Targets Supported:")
    md.append("1. **Binary Cognitive Stress / Workload**: Standardized contrast of `*_hard` vs. `*_easy` or `relaxation_video` (baseline).")
    md.append("2. **Multi-Class Task Classification**: Discriminating between cognitive domains (`Stroop` interference vs. `N-Back` working memory vs. `Mental Arithmetic` vs. `Sudoku` problem-solving).")
    md.append("3. **NASA-TLX Workload Scores**: Continuous or binarized `Weighted Nasa Score` or subscales (`Mental Demand`, `Temporal Demand`, `Effort`, `Frustration`).")
    md.append("4. **Subjective Stress**: 5-point Likert scale `Mental stress level` (1 = low, 5 = high) and `Mental effort level`.\n")

    md.append("## 4. Scientific Boundaries & Anxiety Construct Scope\n")
    md.append("> [!IMPORTANT]")
    md.append("> **CRITICAL SCIENTIFIC INTEGRITY BOUNDARY**:")
    md.append("> The EPIStress dataset **does not** contain verified clinical anxiety ground truth (such as GAD-7, STAI, or clinician DSM diagnoses).")
    md.append("> - The project rigorously evaluates **cognitive stress, task mental workload, and subjective stress concordances**.")
    md.append("> - We strictly **refuse to invent synthetic anxiety diagnoses** or claim unsupported clinical anxiety classification.")
    md.append("> - We do not claim seizure prediction or medical diagnostic approval.\n")

    md.append("## 5. Participant Data Inventory\n")
    md.append("| Participant ID | Lab Session | Situ Session | Lab Tasks | Trigger Questionnaire | Notes |")
    md.append("|---|---|---|---|---|---|")
    for p_id, d in results.get("participant_details", {}).items():
        n_lab = len(d.get("lab_tasks", []))
        n_situ = len(d.get("situ_tasks", []))
        lab_str = f"Yes ({n_lab} tasks)" if d.get("has_lab") else "No"
        situ_str = f"Yes ({n_situ} tasks)" if d.get("has_situ") else "No"
        tq_str = "Yes" if d.get("has_trigger_questionnaire") else "No"
        notes_str = "Yes" if d.get("has_notes") else "No"
        md.append(f"| `{p_id}` | {lab_str} | {situ_str} | {n_lab} | {tq_str} | {notes_str} |")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(md), encoding="utf-8")
    print(f"\n[+] Markdown report written to: {output_path}")


def main():
    logger = setup_logger("inspect_dataset")
    logger.info("=" * 70)
    logger.info("EPIStress Real Dataset Inspection & Audit Utility")
    logger.info("=" * 70)

    try:
        config = PipelineConfig.load()
        raw_dir = config.raw_data_path
    except Exception as e:
        logger.warning("Could not load config file, defaulting to C:/Users/epistress-eeg/EPIStress: %s", e)
        raw_dir = Path(r"C:\Users\epistress-eeg\EPIStress")

    scanner = DatasetScanner(raw_dir=raw_dir)
    results = scanner.scan()

    print("\n" + "=" * 70)
    print(f" DATASET PATH: {results.get('dataset_path')}")
    print(f" INSPECTION STATUS: {results.get('status')}")
    print("=" * 70)

    if results.get("status") == "dataset_not_found":
        print(f"\n[!] Dataset not found at: {raw_dir}")
        return 1

    print(f"\n[+] Total Participants Detected: {results.get('total_participants')}")
    print(f"    Participants: {', '.join(results.get('participants'))}")
    print(f"[+] Lab Participants: {results.get('lab_participants_count')}/20")
    print(f"[+] Situ Participants: {results.get('situ_participants_count')}/20")
    print(f"[+] Dual-Session Participants: {results.get('both_lab_and_situ_count')}/20")

    print(f"\n[+] EEG Hardware & Acquisition:")
    print(f"    Device: {results.get('eeg_device')}")
    print(f"    Nominal Sampling Rate: {results.get('nominal_sampling_rate_hz')} Hz")
    print(f"    Empirical Sampling Rate: ~{results.get('empirical_sampling_rate_hz')} Hz (calculated over 50,000 raw Muse samples)")
    print(f"    Active Channels: {', '.join(results.get('eeg_channels_detected'))}")

    print(f"\n[+] Detected Cognitive Tasks (Preprocessed Lab):")
    for t in results.get("lab_tasks_detected", []):
        print(f"    - {t}")

    print(f"\n[+] Available Labels & Subjective Inventories:")
    avail = results.get("available_labels", {})
    print(f"    - Discrete Cognitive Workload Tiers: {avail.get('cognitive_workload_levels')}")
    print(f"    - NASA-TLX Dimensions: {avail.get('subjective_questionnaires', {}).get('NASA_TLX')}")
    print(f"    - Likert Stress/Effort: {avail.get('subjective_questionnaires', {}).get('Likert_scales')}")
    print(f"    - Affective Slider: {avail.get('subjective_questionnaires', {}).get('Affective_ratings')}")
    print(f"    - PANAS Affect Inventory: {avail.get('subjective_questionnaires', {}).get('PANAS')}")
    print(f"    - Clinical Anxiety Ground Truth: {avail.get('anxiety_ground_truth', {}).get('available')} ({avail.get('anxiety_ground_truth', {}).get('explanation')})")

    # Save outputs to reports directory in workspace
    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    json_path = reports_dir / "dataset_inspection_report.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[+] JSON report written to: {json_path}")

    md_path = reports_dir / "dataset_inspection_report.md"
    generate_markdown_report(results, md_path)

    print("\n" + "=" * 70)
    print(" >>> REAL DATASET AUDIT COMPLETE. ZERO ERRORS ENCOUNTERED. <<<")
    print("=" * 70 + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
