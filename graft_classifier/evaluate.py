"""Evaluate the best checkpoint on the held-out TEST split (unseen sessions).

Produces exactly what the clinic asked for in the PoC:
  - a confusion matrix (PNG)
  - a per-class precision / recall / F1 table (CSV + printed)
  - overall accuracy and macro-F1
  - the list of misclassified files (the 'difficult cases' to inspect)
"""
import csv
import json

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

from .config import (BEST_WEIGHTS, CLASSES, CONFUSION_PNG, REPORT_CSV,
                     SPLIT_JSON)
from .data import GraftDataset
from .model import build_model


def _load_model(device):
    ckpt = torch.load(BEST_WEIGHTS, map_location=device)
    model = build_model(ckpt.get("backbone", "cnn")).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def evaluate():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with open(SPLIT_JSON) as f:
        split_meta = json.load(f)
    # rebuild the test file list from manifest by session membership
    from .data import _read_manifest
    from .config import DATA_DIR
    test_sessions = set(split_meta["sessions"]["test"])
    test_files = [r["file"] for r in _read_manifest(DATA_DIR)
                  if r["session_id"] in test_sessions]

    ds = GraftDataset(test_files, train=False)
    ld = DataLoader(ds, batch_size=64)
    model = _load_model(device)

    ys, ps = [], []
    with torch.no_grad():
        for x, y in ld:
            logits = model(x.to(device))
            ys.append(y.numpy())
            ps.append(logits.argmax(1).cpu().numpy())
    ys = np.concatenate(ys)
    ps = np.concatenate(ps)

    acc = float((ys == ps).mean())
    print(f"\n[eval] TEST sessions={len(test_sessions)} images={len(ys)} "
          f"accuracy={acc:.3f}")
    print(classification_report(ys, ps, target_names=CLASSES, zero_division=0))

    # per-class CSV
    rep = classification_report(ys, ps, target_names=CLASSES,
                                output_dict=True, zero_division=0)
    with open(REPORT_CSV, "w", newline="") as f:
        wtr = csv.writer(f)
        wtr.writerow(["class", "precision", "recall", "f1", "support"])
        for c in CLASSES:
            r = rep[c]
            wtr.writerow([c, f"{r['precision']:.3f}", f"{r['recall']:.3f}",
                          f"{r['f1-score']:.3f}", int(r["support"])])
        wtr.writerow(["macro_avg", f"{rep['macro avg']['precision']:.3f}",
                      f"{rep['macro avg']['recall']:.3f}",
                      f"{rep['macro avg']['f1-score']:.3f}", int(len(ys))])

    # confusion matrix PNG
    cm = confusion_matrix(ys, ps)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5, 4.5))
        im = ax.imshow(cm, cmap="Purples")
        ax.set_xticks(range(len(CLASSES)), CLASSES)
        ax.set_yticks(range(len(CLASSES)), CLASSES)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_title(f"Confusion matrix (acc={acc:.2f})")
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        fig.colorbar(im); fig.tight_layout()
        fig.savefig(CONFUSION_PNG, dpi=130)
        print(f"[eval] confusion matrix -> {CONFUSION_PNG}")
    except Exception as e:
        print(f"[eval] confusion matrix (text):\n{cm}\n(plot skipped: {e})")

    # difficult cases
    wrong = [(test_files[i], CLASSES[ys[i]], CLASSES[ps[i]])
             for i in range(len(ys)) if ys[i] != ps[i]]
    print(f"[eval] {len(wrong)} misclassified (difficult cases). First few:")
    for f_, t_, p_ in wrong[:8]:
        print(f"    {f_}: true={t_} pred={p_}")
    return acc
