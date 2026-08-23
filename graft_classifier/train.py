"""Training loop.

Persists EVERYTHING needed to reproduce the run from disk alone:
  - history.json  : per-epoch train loss/acc/macro-F1 AND val loss/acc/macro-F1
  - best.pt       : best-val-macro-F1 checkpoint (state_dict)
  - label_map.json: class index <-> name
  - split.json    : exact session ids per split + seed (written by data.make_split)
So learning curves, confusion matrices, and inference on a NEW test set are all
possible later without re-training.
"""
import json

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from .config import (BEST_WEIGHTS, CLASSES, HISTORY_JSON, LABEL_MAP_JSON,
                     OUTPUT_DIR, SEED)
from .data import GraftDataset, make_split
from .model import build_model


def _run_epoch(model, loader, device, criterion, optimizer=None):
    train = optimizer is not None
    model.train() if train else model.eval()
    total_loss, ys, ps = 0.0, [], []
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * x.size(0)
            ys.append(y.cpu().numpy())
            ps.append(logits.argmax(1).cpu().numpy())
    ys = np.concatenate(ys)
    ps = np.concatenate(ps)
    acc = float((ys == ps).mean())
    macro_f1 = float(f1_score(ys, ps, average="macro", zero_division=0))
    return total_loss / len(loader.dataset), acc, macro_f1


def train(backbone: str = "cnn", epochs: int = 12, batch_size: int = 32,
          lr: float = 1e-3, seed: int = SEED):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    split = make_split(seed=seed)
    train_ds = GraftDataset(split["train"], train=True)
    val_ds = GraftDataset(split["val"], train=False)
    train_ld = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_ld = DataLoader(val_ds, batch_size=batch_size)

    model = build_model(backbone).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    with open(LABEL_MAP_JSON, "w") as f:
        json.dump({i: c for i, c in enumerate(CLASSES)}, f, indent=2)

    history, best_f1 = [], -1.0
    print(f"[train] device={device} backbone={backbone} "
          f"train={len(train_ds)} val={len(val_ds)}")
    for ep in range(1, epochs + 1):
        tr_loss, tr_acc, tr_f1 = _run_epoch(model, train_ld, device, criterion, optimizer)
        va_loss, va_acc, va_f1 = _run_epoch(model, val_ld, device, criterion)
        history.append({"epoch": ep,
                        "train_loss": tr_loss, "train_acc": tr_acc, "train_f1": tr_f1,
                        "val_loss": va_loss, "val_acc": va_acc, "val_f1": va_f1,
                        "best_val_f1": max(best_f1, va_f1)})
        # write history EVERY epoch so an interrupted run still has it
        with open(HISTORY_JSON, "w") as f:
            json.dump(history, f, indent=2)
        if va_f1 > best_f1:
            best_f1 = va_f1
            torch.save({"state_dict": model.state_dict(), "backbone": backbone,
                        "classes": CLASSES, "val_f1": va_f1, "epoch": ep}, BEST_WEIGHTS)
        print(f"  ep{ep:02d} train_f1={tr_f1:.3f} val_f1={va_f1:.3f} "
              f"(best {best_f1:.3f})")
    print(f"[train] done. best val macro-F1={best_f1:.3f}  weights -> {BEST_WEIGHTS}")
    return best_f1
