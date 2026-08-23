"""Real-time webcam loop (Phase 2 preview).

Camera -> center-crop the graft -> classify 1/2/3/4+ -> overlay the live class
and a running per-class counter. Manual correction is built in: press 1-4 to
override the last classification, which (a) fixes the counter and (b) SAVES the
crop into retrain/<class>/ so it becomes a future training example -- exactly the
'manual correction + save for retraining' loop the client described.

Keys:
  SPACE : commit the current prediction to the running counters
  1 2 3 4 : correct the last committed graft to that class (also saves for retrain)
  r : reset counters
  q : quit

Runs locally on the RTX 3070; no cloud inference. If no camera is present the
function reports it and exits cleanly (so CI / headless machines don't hang).
"""
import time
from pathlib import Path

import numpy as np
import torch

from .config import BEST_WEIGHTS, CLASSES, IMG_SIZE, RETRAIN_DIR
from .model import build_model


def _preprocess(crop_rgb: np.ndarray) -> torch.Tensor:
    import cv2
    img = cv2.resize(crop_rgb, (IMG_SIZE, IMG_SIZE)).astype(np.float32) / 255.0
    x = torch.from_numpy(img).permute(2, 0, 1)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return ((x - mean) / std).unsqueeze(0)


def live(camera: int = 0):
    try:
        import cv2
    except Exception:
        print("[live] opencv-python not installed."); return
    if not Path(BEST_WEIGHTS).exists():
        print(f"[live] no weights at {BEST_WEIGHTS} -- run `python main.py train` first."); return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(BEST_WEIGHTS, map_location=device)
    model = build_model(ckpt.get("backbone", "cnn")).to(device)
    model.load_state_dict(ckpt["state_dict"]); model.eval()

    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        print(f"[live] no camera at index {camera}."); return

    counts = {c: 0 for c in CLASSES}
    last_crop, last_pred = None, None
    print("[live] running. SPACE=count  1-4=correct  r=reset  q=quit")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        s = min(h, w) // 2
        cx, cy = w // 2, h // 2
        crop_bgr = frame[cy - s:cy + s, cx - s:cx + s]
        crop_rgb = crop_bgr[:, :, ::-1]

        with torch.no_grad():
            logits = model(_preprocess(crop_rgb).to(device))
            prob = torch.softmax(logits, 1)[0]
            idx = int(prob.argmax())
        last_crop, last_pred = crop_rgb.copy(), idx
        pred, conf = CLASSES[idx], float(prob[idx])

        cv2.rectangle(frame, (cx - s, cy - s), (cx + s, cy + s), (108, 92, 231), 2)
        cv2.putText(frame, f"{pred}  {conf:.2f}", (cx - s, cy - s - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (108, 92, 231), 2)
        for i, c in enumerate(CLASSES):
            cv2.putText(frame, f"{c}: {counts[c]}", (12, 30 + i * 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imshow("Graft classifier (SPACE=count 1-4=correct q=quit)", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("r"):
            counts = {c: 0 for c in CLASSES}
        if key == ord(" ") and last_pred is not None:
            counts[CLASSES[last_pred]] += 1
        if key in [ord("1"), ord("2"), ord("3"), ord("4")] and last_crop is not None:
            corrected = CLASSES[key - ord("1")]
            # fix counter if it was already committed to the predicted class
            if last_pred is not None and counts[CLASSES[last_pred]] > 0:
                counts[CLASSES[last_pred]] -= 1
            counts[corrected] += 1
            out = RETRAIN_DIR / corrected
            out.mkdir(parents=True, exist_ok=True)
            fn = out / f"correction_{int(time.time()*1000)}.png"
            cv2.imwrite(str(fn), last_crop[:, :, ::-1])
            print(f"[live] correction saved -> {fn}")

    cap.release()
    cv2.destroyAllWindows()
    print(f"[live] final counts: {counts}")
