#!/usr/bin/env python
"""
Download and extract the Mendeley GAD-7 Anxiety EEG Dataset.
URL: https://data.mendeley.com/public-api/zip/rh3fy75zdv/download/2
"""

from __future__ import annotations
import sys
import zipfile
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TARGET_DIR = PROJECT_ROOT / "data" / "raw" / "anxiety_gad7"
ZIP_PATH = TARGET_DIR / "mendeley_gad7_eeg.zip"
EXTRACT_DIR = TARGET_DIR / "extracted"

DOWNLOAD_URL = "https://data.mendeley.com/public-api/zip/rh3fy75zdv/download/2"


def download_progress(count, block_size, total_size):
    percent = int(count * block_size * 100 / total_size) if total_size > 0 else 0
    downloaded_mb = (count * block_size) / (1024 * 1024)
    total_mb = total_size / (1024 * 1024) if total_size > 0 else 0
    if count % 200 == 0 or percent >= 100:
        print(f"\rDownloading: {percent}% [{downloaded_mb:.1f} MB / {total_mb:.1f} MB]", end="", flush=True)


def main():
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 70)
    print("Downloading Mendeley GAD-7 Anxiety EEG Dataset (v2)")
    print("Source URL:", DOWNLOAD_URL)
    print("Target file:", ZIP_PATH)
    print("=" * 70)

    if not ZIP_PATH.exists() or ZIP_PATH.stat().st_size < 50_000_000:
        print("Starting download...")
        headers = {"User-Agent": "Mozilla/5.0"}
        req = urllib.request.Request(DOWNLOAD_URL, headers=headers)
        with urllib.request.urlopen(req) as response, open(ZIP_PATH, "wb") as out_file:
            total_size = int(response.headers.get("Content-Length", 0))
            downloaded = 0
            block_size = 64 * 1024
            while True:
                buffer = response.read(block_size)
                if not buffer:
                    break
                out_file.write(buffer)
                downloaded += len(buffer)
                download_progress(downloaded // block_size, block_size, total_size)
        print("\nDownload complete! File size:", ZIP_PATH.stat().st_size, "bytes")
    else:
        print(f"Zip file already exists ({ZIP_PATH.stat().st_size} bytes). Skipping re-download.")

    print("\nExtracting dataset to:", EXTRACT_DIR)
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP_PATH, "r") as z:
        z.extractall(EXTRACT_DIR)
    print("Extraction complete!")

    extracted_files = list(EXTRACT_DIR.rglob("*"))
    print(f"Extracted {len(extracted_files)} files/folders.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
