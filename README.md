> **⚠️ Proprietary — All Rights Reserved.** © 2026 Sandeep Grover. This repository is licensed to Sandeep Grover and may **not** be used, run, copied, modified, distributed, or used to train models without prior written permission. Public visibility does not grant a license. See [LICENSE](LICENSE).

---

# Hair-Graft Classifier — 1 / 2 / 3 / 4+ hairs

A working scaffold for automatically classifying follicular grafts by hair count
during FUE hair transplantation, and keeping a live running count of each class.

This repo **runs end-to-end on synthetic data** so the approach is inspectable
without any real clinic images. On the real project the identical loaders,
trainer, and live loop point at the clinic's labelled images — nothing about the
model is synthetic-specific.

```bash
pip install -r requirements.txt
python main.py demo     # synth data -> train -> evaluate (confusion matrix + per-class F1)
python main.py live     # real-time webcam loop with per-class counters + manual correction
```

## Why this design

**Phase 1 (PoC) = image classification.** The imaging environment is
standardized (fixed camera, magnification, lighting, background) and grafts are
presented one at a time, so each frame is a single centered graft. That makes a
4-class CNN (`1 / 2 / 3 / 4+`) the fastest reliable baseline — and it needs only
the image-level labels the clinic already produces.

**The hard boundary is 3 vs 4+.** Where a pure classifier saturates, the
recommended upgrade is **count-by-detection**: detect/segment the individual hair
shafts, count them, and derive the class. It extrapolates naturally to "4+", and
it is *interpretable* — you can show the assistant *why* the system said 3. The
repo is structured so this second head slots in behind the same data and live
loop.

**No data leakage.** Grafts from one session/patient share lighting, optics, and
skin, so they are correlated. The split is **grouped by `session_id`** — no
session appears in more than one split — which is what keeps test accuracy honest
(session leakage is exactly what inflates accuracy to ~100% and then collapses on
a new patient). The exact split (session ids + seed) is saved to `outputs/split.json`.

## Pipeline

```mermaid
flowchart LR
    A[Camera / labelled images] --> B[Center-crop single graft]
    B --> C[EfficientNet/ResNet or CNN]
    C --> D{1 / 2 / 3 / 4+}
    D --> E[Running per-class counter]
    D -. hard 3-vs-4+ .-> F[Count-by-detection<br/>segment shafts -> count]
    E --> G[Manual correction 1-4]
    G --> H[Save crop to retrain/&lt;class&gt;]
    H -. periodic retrain .-> C
```

## What gets written to disk (reproducible by design)

| File | Contents |
|------|----------|
| `outputs/history.json` | per-epoch train **and** val loss / accuracy / macro-F1 (written every epoch) |
| `outputs/best.pt` | best-val-macro-F1 checkpoint (`state_dict`) — re-inference on any new test set |
| `outputs/label_map.json` | class index ↔ name |
| `outputs/split.json` | exact train/val/test session ids + seed |
| `outputs/confusion_matrix.png` | test-set confusion matrix |
| `outputs/per_class_report.csv` | per-class precision / recall / F1 / support |

## Files

```
main.py                       CLI: synth | train | evaluate | live | demo
graft_classifier/config.py    classes, paths, hyperparameters
graft_classifier/synthetic.py synthetic graft image generator (demo data)
graft_classifier/data.py      dataset + leakage-safe grouped split
graft_classifier/model.py     pure-torch CNN + optional EfficientNet/ResNet backbone
graft_classifier/train.py     training loop; persists history + weights + label map
graft_classifier/evaluate.py  confusion matrix, per-class report, difficult cases
graft_classifier/live.py      real-time webcam loop, counters, manual correction + retrain save
```

## Running on the real data

1. Drop the clinic's labelled crops into `data/` named `<session>_<id>_<label>.png`
   (`label` ∈ `1,2,3,4plus`) and add a `manifest.csv` with a `session_id` column.
2. `python main.py train --backbone efficientnet_b0 --epochs 15`
3. `python main.py evaluate` → confusion matrix + per-class F1 on unseen sessions.

Local inference target: NVIDIA RTX 3070, no cloud.
