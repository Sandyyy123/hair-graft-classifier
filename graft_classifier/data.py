"""Dataset + a leakage-safe train/val/test split.

The single most important methodological point on this project: grafts imaged in
the SAME session/patient are correlated (same lighting, same optics, same skin).
If frames from one session land in both train and test, accuracy looks perfect
and collapses on a new patient. We therefore split by `session_id` (GroupShuffle)
so no session appears in more than one split. The exact split (session ids + seed)
is written to disk for reproducibility.
"""
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .config import CLASSES, DATA_DIR, IMG_SIZE, SEED, SPLIT_JSON


def _read_manifest(data_dir: Path):
    rows = []
    with open(data_dir / "manifest.csv") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def make_split(data_dir: Path = DATA_DIR, seed: int = SEED,
               val_frac: float = 0.15, test_frac: float = 0.15):
    """Group-wise split on session_id. Returns dict of split -> list[file]."""
    rows = _read_manifest(data_dir)
    sessions = sorted({r["session_id"] for r in rows})
    rng = np.random.default_rng(seed)
    rng.shuffle(sessions)

    n = len(sessions)
    n_test = max(1, int(round(n * test_frac)))
    n_val = max(1, int(round(n * val_frac)))
    test_s = set(sessions[:n_test])
    val_s = set(sessions[n_test:n_test + n_val])
    train_s = set(sessions[n_test + n_val:])

    split = {"train": [], "val": [], "test": []}
    for r in rows:
        s = r["session_id"]
        which = "test" if s in test_s else "val" if s in val_s else "train"
        split[which].append(r["file"])

    meta = {
        "seed": seed,
        "sessions": {"train": sorted(train_s), "val": sorted(val_s), "test": sorted(test_s)},
        "counts": {k: len(v) for k, v in split.items()},
    }
    SPLIT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(SPLIT_JSON, "w") as f:
        json.dump(meta, f, indent=2)
    return split


def _load_image(path: Path) -> np.ndarray:
    try:
        from PIL import Image
        return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    except Exception:
        import cv2
        bgr = cv2.imread(str(path))
        return bgr[:, :, ::-1].copy()


class GraftDataset(Dataset):
    def __init__(self, files, data_dir: Path = DATA_DIR, train: bool = False):
        self.files = list(files)
        self.data_dir = data_dir
        self.train = train
        self.cls_to_idx = {c: i for i, c in enumerate(CLASSES)}
        # label is encoded in the filename suffix: <session>_<g>_<label>.png
        self.labels = [self.cls_to_idx[Path(f).stem.split("_")[-1]] for f in self.files]

    def __len__(self):
        return len(self.files)

    def _augment(self, img: np.ndarray) -> np.ndarray:
        # light, label-preserving augmentation only (a horizontal flip does not
        # change the hair count; heavy crops that could cut off a shaft are avoided)
        if np.random.rand() < 0.5:
            img = img[:, ::-1]
        if np.random.rand() < 0.5:
            img = (img.astype(np.float32) * np.random.uniform(0.85, 1.15)).clip(0, 255).astype(np.uint8)
        return np.ascontiguousarray(img)

    def __getitem__(self, i):
        img = _load_image(self.data_dir / self.files[i])
        if img.shape[0] != IMG_SIZE or img.shape[1] != IMG_SIZE:
            try:
                import cv2
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            except Exception:
                pass
        if self.train:
            img = self._augment(img)
        x = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1)
        # ImageNet-ish normalization
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        x = (x - mean) / std
        return x, self.labels[i]
