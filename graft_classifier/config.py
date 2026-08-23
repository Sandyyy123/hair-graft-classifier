"""Central configuration for the hair-graft classifier.

The task: classify a single follicular graft image into the number of hairs it
contains -> 1, 2, 3, or 4+. The imaging environment is standardized (fixed
camera position, magnification, lighting, background), so each image contains
exactly one centered graft.
"""
from pathlib import Path

# Class order is fixed everywhere (label index == list position).
CLASSES = ["1", "2", "3", "4plus"]
NUM_CLASSES = len(CLASSES)

IMG_SIZE = 128          # square input to the network
CHANNELS = 3

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"           # synthetic dataset lives here in demo mode
OUTPUT_DIR = ROOT / "outputs"      # history, weights, confusion matrix
RETRAIN_DIR = ROOT / "retrain"     # manual corrections saved from the live loop

# Persisted artefacts (see train.py) -- every one of these is written to disk so
# the run is fully reproducible without re-training.
HISTORY_JSON = OUTPUT_DIR / "history.json"        # per-epoch train/val loss + macro-F1
BEST_WEIGHTS = OUTPUT_DIR / "best.pt"             # best-val-F1 checkpoint (state_dict)
LABEL_MAP_JSON = OUTPUT_DIR / "label_map.json"    # index <-> class-name map
SPLIT_JSON = OUTPUT_DIR / "split.json"            # exact train/val/test session ids + seed
CONFUSION_PNG = OUTPUT_DIR / "confusion_matrix.png"
REPORT_CSV = OUTPUT_DIR / "per_class_report.csv"

SEED = 42
