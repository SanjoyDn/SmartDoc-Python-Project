#!/usr/bin/env python3
"""
Prepare Kaggle Medical Transcriptions dataset for specialty classification.

- Optionally downloads the dataset via Kaggle CLI (requires kaggle.json configured)
- Locates the CSV (commonly mtsamples.csv) under python-project/data
- Cleans rows and standardizes columns
- Splits into train/val/test (70/15/15)
- Saves to python-project/data/processed/{train,val,test}.csv with columns: text,label

Usage:
  python scripts/prepare_dataset.py
  python scripts/prepare_dataset.py --download
  python scripts/prepare_dataset.py --data-dir python-project/data

Notes:
- Kaggle dataset: https://www.kaggle.com/datasets/tboyle10/medicaltranscriptions
- Expected columns: "transcription" (text), "medical_specialty" (label)
"""

import argparse
import csv
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Tuple

from dataclasses import dataclass
import random

# Constants
DEFAULT_DATA_DIR = Path("python-project/data")
PROCESSED_DIR = DEFAULT_DATA_DIR / "processed"
KAGGLE_DATASET = "tboyle10/medicaltranscriptions"


@dataclass
class Sample:
    text: str
    label: str


def log(msg: str):
    print(f"[prepare] {msg}", flush=True)


def try_kaggle_download(dest_dir: Path) -> bool:
    try:
        cmd = ["kaggle", "datasets", "download", "-d", KAGGLE_DATASET, "-p", str(dest_dir), "-o"]
        log(f"Running Kaggle CLI: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)
        # Unzip any zip files downloaded
        for z in dest_dir.glob("*.zip"):
            log(f"Unzipping {z.name}")
            shutil.unpack_archive(str(z), str(dest_dir))
        return True
    except FileNotFoundError:
        log("Kaggle CLI not found. Install with: pip install kaggle, and configure ~/.kaggle/kaggle.json")
        return False
    except subprocess.CalledProcessError as e:
        log(f"Kaggle download failed: {e}")
        return False


def find_csv_candidates(data_dir: Path) -> List[Path]:
    # Common filenames in the dataset
    candidates = [
        data_dir / "mtsamples.csv",
        data_dir / "medicaltranscriptions.csv",
        data_dir / "medical_transcriptions.csv",
    ]
    # Also search recursively for any CSVs
    for p in data_dir.rglob("*.csv"):
        if p not in candidates:
            candidates.append(p)
    return [p for p in candidates if p.exists()]


def read_csv(path: Path) -> Tuple[List[str], List[List[str]]]:
    with path.open("r", encoding="utf-8", errors="ignore", newline="") as f:
        reader = csv.reader(f)
        rows = list(reader)
    if not rows:
        return [], []
    header, body = rows[0], rows[1:]
    return header, body


def normalize_header(h: str) -> str:
    return re.sub(r"\s+", "_", h.strip().lower())


def extract_columns(header: List[str]) -> Tuple[Optional[int], Optional[int]]:
    # Return indices for transcription and medical_specialty
    norm = [normalize_header(h) for h in header]
    text_idx = None
    label_idx = None
    for i, h in enumerate(norm):
        if h in ("transcription", "text", "note", "notes"):
            if text_idx is None:
                text_idx = i
        if h in ("medical_specialty", "specialty", "category"):
            if label_idx is None:
                label_idx = i
    return text_idx, label_idx


def clean_text(s: str) -> str:
    s = s.strip()
    # Normalize whitespace
    s = re.sub(r"\s+", " ", s)
    return s


def load_samples(csv_path: Path) -> List[Sample]:
    header, rows = read_csv(csv_path)
    if not header:
        log(f"Empty CSV: {csv_path}")
        return []
    text_idx, label_idx = extract_columns(header)
    if text_idx is None or label_idx is None:
        log(f"CSV missing expected columns (found: {header}). Need 'transcription' and 'medical_specialty'.")
        return []
    samples: List[Sample] = []
    for r in rows:
        if text_idx >= len(r) or label_idx >= len(r):
            continue
        text = clean_text(r[text_idx])
        label = clean_text(r[label_idx])
        if not text or not label:
            continue
        samples.append(Sample(text=text, label=label))
    return samples


def filter_min_samples(samples: List[Sample], min_per_label: int = 20) -> List[Sample]:
    from collections import Counter
    counts = Counter(s.label for s in samples)
    keep = set(lbl for lbl, c in counts.items() if c >= min_per_label)
    filtered = [s for s in samples if s.label in keep]
    log(f"Filtered labels with < {min_per_label} samples. Kept {len(keep)} labels, {len(filtered)} rows.")
    return filtered


def map_specialty_to_department(lbl: str) -> str:
    s = lbl.strip().lower()
    # Order matters to avoid misclassification
    if "neuro" in s:  # neurology, neurosurgery
        return "Neurology"
    if "orthop" in s:
        return "Orthopedics"
    if "cardio" in s or "cardiovascular" in s or "pulmon" in s:
        return "Cardiology"
    if "gastro" in s or "gi" in s:
        return "Gastroenterology"
    if "pediatric" in s or "neonat" in s:
        return "Pediatrics"
    if "surg" in s:
        return "Surgery"
    if "consult" in s or "history and phy" in s or "internal" in s or "family" in s or "general" in s:
        return "General Medicine"
    return "General Medicine"


def map_samples_to_department(samples: List[Sample]) -> List[Sample]:
    mapped = []
    for s in samples:
        mapped.append(Sample(text=s.text, label=map_specialty_to_department(s.label)))
    return mapped


def train_val_test_split(samples: List[Sample], train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed: int = 42):
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6
    random.Random(seed).shuffle(samples)
    n = len(samples)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    train = samples[:n_train]
    val = samples[n_train:n_train + n_val]
    test = samples[n_train + n_val:]
    return train, val, test


def write_csv(path: Path, rows: List[Sample]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["text", "label"])
        for s in rows:
            w.writerow([s.text, s.label])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default=str(DEFAULT_DATA_DIR), help="Directory containing dataset CSV")
    ap.add_argument("--download", action="store_true", help="Attempt to download via Kaggle CLI")
    ap.add_argument("--min-per-label", type=int, default=20, help="Minimum samples per label to keep")
    ap.add_argument("--map-to-department", action="store_true", help="Map dataset medical_specialty into coarse departments")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    if args.download:
        ok = try_kaggle_download(data_dir)
        if not ok:
            log("Proceeding without download. Place the CSV into python-project/data/ manually.")

    candidates = find_csv_candidates(data_dir)
    if not candidates:
        log(f"No CSV files found under {data_dir}. If you used Kaggle UI, place mtsamples.csv here.")
        sys.exit(1)

    # Prefer mtsamples.csv if present
    csv_path = None
    for c in candidates:
        if c.name.lower().startswith("mtsamples") and c.suffix.lower() == ".csv":
            csv_path = c
            break
    if csv_path is None:
        csv_path = candidates[0]

    log(f"Using CSV: {csv_path}")
    samples = load_samples(csv_path)
    log(f"Loaded {len(samples)} raw samples")

    if args.map_to_department:
        samples = map_samples_to_department(samples)
        log("Applied department mapping to labels")

    if not samples:
        log("No samples loaded. Exiting.")
        sys.exit(1)

    samples = filter_min_samples(samples, min_per_label=args.min_per_label)

    train, val, test = train_val_test_split(samples)
    log(f"Split sizes -> train: {len(train)}, val: {len(val)}, test: {len(test)}")

    write_csv(PROCESSED_DIR / "train.csv", train)
    write_csv(PROCESSED_DIR / "val.csv", val)
    write_csv(PROCESSED_DIR / "test.csv", test)
    log(f"Wrote processed splits to {PROCESSED_DIR}")

    # Print label distribution
    from collections import Counter
    cnt = Counter(s.label for s in samples)
    log("Label distribution (kept):")
    for lbl, c in cnt.most_common():
        log(f"  {lbl}: {c}")


if __name__ == "__main__":
    main()
