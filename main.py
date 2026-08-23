#!/usr/bin/env python3
"""Hair-graft classifier CLI (1 / 2 / 3 / 4+ hairs).

Quickstart (runs end-to-end on synthetic data, no clinic images needed):

    pip install -r requirements.txt
    python main.py demo            # generate synthetic data -> train -> evaluate
    python main.py live            # real-time webcam loop with counters

Individual steps:

    python main.py synth --sessions 40 --per-session 24
    python main.py train --backbone efficientnet_b0 --epochs 15
    python main.py evaluate
    python main.py live --camera 0

On the real project you skip `synth` and point `data/` at the clinic's labelled
images (filename convention: <session>_<id>_<label>.png, label in 1/2/3/4plus,
plus a manifest.csv with a session_id column); every other command is identical.
"""
import argparse


def main():
    p = argparse.ArgumentParser(description="Hair-graft 1/2/3/4+ classifier")
    sub = p.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("synth", help="generate synthetic dataset")
    ps.add_argument("--sessions", type=int, default=40)
    ps.add_argument("--per-session", type=int, default=24)
    ps.add_argument("--seed", type=int, default=0)

    pt = sub.add_parser("train", help="train the classifier")
    pt.add_argument("--backbone", default="cnn",
                    choices=["cnn", "efficientnet_b0", "resnet18"])
    pt.add_argument("--epochs", type=int, default=12)
    pt.add_argument("--batch-size", type=int, default=32)
    pt.add_argument("--lr", type=float, default=1e-3)

    sub.add_parser("evaluate", help="evaluate best checkpoint on the test split")

    pl = sub.add_parser("live", help="real-time webcam loop")
    pl.add_argument("--camera", type=int, default=0)

    pd = sub.add_parser("demo", help="synth -> train -> evaluate, one shot")
    pd.add_argument("--backbone", default="cnn",
                    choices=["cnn", "efficientnet_b0", "resnet18"])
    pd.add_argument("--epochs", type=int, default=10)

    a = p.parse_args()
    if a.cmd == "synth":
        from graft_classifier.synthetic import generate
        n = generate(a.sessions, a.per_session, a.seed)
        print(f"[synth] wrote {n} images to data/")
    elif a.cmd == "train":
        from graft_classifier.train import train
        train(a.backbone, a.epochs, a.batch_size, a.lr)
    elif a.cmd == "evaluate":
        from graft_classifier.evaluate import evaluate
        evaluate()
    elif a.cmd == "live":
        from graft_classifier.live import live
        live(a.camera)
    elif a.cmd == "demo":
        from graft_classifier.synthetic import generate
        from graft_classifier.train import train
        from graft_classifier.evaluate import evaluate
        print("[demo] generating synthetic data ...")
        generate(40, 24, 0)
        print("[demo] training ...")
        train(a.backbone, a.epochs)
        print("[demo] evaluating on unseen sessions ...")
        evaluate()


if __name__ == "__main__":
    main()
