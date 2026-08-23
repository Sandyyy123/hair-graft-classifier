"""Generate a synthetic graft dataset so the whole pipeline runs end-to-end
WITHOUT the clinic's real data.

Each image is one graft: a small follicle blob near the bottom with N thin
hair shafts emanating upward. N in {1,2,3,4,5,6}; the label collapses to
1 / 2 / 3 / 4plus. Every image carries a `session_id` (a simulated recording
session / patient) so the split can be made leakage-safe by grouping on it --
the same trap that inflates AUC to 1.0 when frames from one session leak across
train and test.

This is ONLY a stand-in. On the real project the identical loaders/trainer run
on the clinic's labelled images; nothing about the model is synthetic-specific.
"""
import csv
import math
import random

import numpy as np

from .config import CLASSES, DATA_DIR, IMG_SIZE


def _label_for(n_hairs: int) -> str:
    return CLASSES[min(n_hairs, 4) - 1]  # 1,2,3 -> "1","2","3"; >=4 -> "4plus"


def _draw_graft(n_hairs: int, rng: random.Random) -> np.ndarray:
    """Return an HxWx3 uint8 image of one graft with n_hairs shafts."""
    h = w = IMG_SIZE
    # skin-ish background with mild noise + vignette
    base = np.array([200, 175, 160], dtype=np.float32)
    img = np.tile(base, (h, w, 1))
    img += rng.uniform(-8, 8) + np.random.normal(0, 6, (h, w, 1))

    cx = w // 2 + rng.randint(-6, 6)
    root_y = int(h * 0.78) + rng.randint(-4, 4)

    # follicle bulb
    for yy in range(h):
        for xx in range(max(0, cx - 9), min(w, cx + 9)):
            if (xx - cx) ** 2 + (yy - root_y) ** 2 <= 7 ** 2:
                img[yy, xx] = [120, 80, 70]

    # hair shafts: thin dark lines fanning upward from the bulb
    spread = rng.uniform(0.15, 0.5)
    for i in range(n_hairs):
        ang = -math.pi / 2 + (i - (n_hairs - 1) / 2) * spread + rng.uniform(-0.05, 0.05)
        length = rng.uniform(0.45, 0.62) * h
        thick = rng.choice([1, 1, 2])
        shade = rng.randint(20, 60)
        x, y = float(cx), float(root_y)
        dx, dy = math.cos(ang), math.sin(ang)
        for step in range(int(length)):
            xi, yi = int(round(x)), int(round(y))
            for tx in range(-thick, thick + 1):
                xj = xi + tx
                if 0 <= xj < w and 0 <= yi < h:
                    img[yi, xj] = [shade, shade, shade]
            x += dx
            y += dy
            ang += rng.uniform(-0.03, 0.03)  # slight natural curl

    return np.clip(img, 0, 255).astype(np.uint8)


def generate(n_sessions: int = 40, grafts_per_session: int = 24, seed: int = 0) -> int:
    """Write a synthetic dataset + manifest.csv. Returns number of images."""
    try:
        from PIL import Image  # noqa
        use_pil = True
    except Exception:
        import cv2
        use_pil = False

    rng = random.Random(seed)
    np.random.seed(seed)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    manifest = DATA_DIR / "manifest.csv"

    rows = []
    for s in range(n_sessions):
        session_id = f"S{s:03d}"
        # each session has a slightly different lighting offset (domain shift)
        light = rng.uniform(-15, 15)
        for g in range(grafts_per_session):
            n_hairs = rng.choice([1, 1, 2, 2, 2, 3, 3, 4, 5, 6])  # realistic-ish skew
            img = _draw_graft(n_hairs, rng).astype(np.float32) + light
            img = np.clip(img, 0, 255).astype(np.uint8)
            label = _label_for(n_hairs)
            fname = f"{session_id}_{g:03d}_{label}.png"
            fpath = DATA_DIR / fname
            if use_pil:
                Image.fromarray(img).save(fpath)
            else:
                cv2.imwrite(str(fpath), img[:, :, ::-1])  # RGB->BGR for cv2
            rows.append({"file": fname, "session_id": session_id,
                         "n_hairs": n_hairs, "label": label})

    with open(manifest, "w", newline="") as f:
        wtr = csv.DictWriter(f, fieldnames=["file", "session_id", "n_hairs", "label"])
        wtr.writeheader()
        wtr.writerows(rows)
    return len(rows)
