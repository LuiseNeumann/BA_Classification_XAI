"""Paths shared by the local analysis scripts."""

import sys
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
CLASSIFICATION = PROJECT.parent / "Ship_Classification_EfficientNet"
RAW = CLASSIFICATION / "data" / "raw"
SEGMENTATION = PROJECT.parent / "segmentation"
OUTPUT = PROJECT / "auswertung"
SPLITS = OUTPUT / "splits"

# Reuse the sibling project's model, preprocessing and split input reader.
sys.path.insert(0, str(CLASSIFICATION))
