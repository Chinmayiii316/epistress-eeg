#!/usr/bin/env python
"""
Inspect the Mendeley GAD-7 Anxiety EEG Dataset.
Audits file structures, participant labels, .mat variables, shapes, sampling rate, and channels.
"""

from __future__ import annotations
import sys
from pathlib import Path
import scipy.io
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXTRACT_DIR = PROJECT_ROOT / "data" / "raw" / "anxiety_gad7" / "extracted"


def main():
    print("=" * 70)
    print("INSPECTING MENDELEY GAD-7 ANXIETY EEG DATASET")
    print("Path:", EXTRACT_DIR)
    print("=" * 70)

    if not EXTRACT_DIR.exists():
        print("ERROR: Extract directory does not exist:", EXTRACT_DIR)
        return 1

    all_files = list(EXTRACT_DIR.rglob("*"))
    files = [f for f in all_files if f.is_file()]
    print(f"Total files found: {len(files)}")

    mat_files = [f for f in files if f.suffix.lower() == ".mat"]
    other_files = [f for f in files if f.suffix.lower() != ".mat"]

    print(f"MAT files: {len(mat_files)}")
    print(f"Other files: {len(other_files)}")
    for f in other_files:
        print("  Other file:", f.name, f.stat().st_size, "bytes")

    # Group by participant prefixes
    anxiety_files = [f for f in mat_files if f.stem.startswith("ASub")]
    control_files = [f for f in mat_files if f.stem.startswith("ACSub")]
    other_mat = [f for f in mat_files if not f.stem.startswith("ASub") and not f.stem.startswith("ACSub")]

    print(f"\nAnxiety participants (ASub*): {len(anxiety_files)}")
    for f in sorted(anxiety_files, key=lambda x: x.name):
        print(f"  {f.name} ({f.stat().st_size} bytes)")

    print(f"\nControl participants (ACSub*): {len(control_files)}")
    for f in sorted(control_files, key=lambda x: x.name):
        print(f"  {f.name} ({f.stat().st_size} bytes)")

    if other_mat:
        print(f"\nOther MAT files: {len(other_mat)}")
        for f in other_mat:
            print(f"  {f.name}")

    # Inspect the internal structure of sample .mat files
    print("\n" + "=" * 70)
    print("INSPECTING .MAT STRUCTURE & ARRAYS")
    print("=" * 70)

    sample_files = []
    if anxiety_files:
        sample_files.append(("Anxiety Sample", anxiety_files[0]))
    if control_files:
        sample_files.append(("Control Sample", control_files[0]))

    for label, sf in sample_files:
        print(f"\n--- {label}: {sf.name} ---")
        try:
            mat_data = scipy.io.loadmat(sf)
            keys = [k for k in mat_data.keys() if not k.startswith("__")]
            print("Variables in .mat:", keys)
            for k in keys:
                val = mat_data[k]
                print(f"  Variable '{k}': shape={val.shape}, dtype={val.dtype}, min={np.nanmin(val):.3f}, max={np.nanmax(val):.3f}, NaNs={np.isnan(val).sum()}")
        except Exception as e:
            print("Error loading with scipy.io.loadmat:", e)

    return 0


if __name__ == "__main__":
    sys.exit(main())
