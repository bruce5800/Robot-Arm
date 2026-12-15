#!/usr/bin/env python3
"""Fine-tune YOLO11n on the reviewed 7-class tabletop dataset (6 blocks + movable tray)."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description="Fine-tune YOLO11n 7-class detector on MPS.")
    parser.add_argument("--data", type=Path, default=ROOT / "datasets/yolo_tabletop/data.yaml")
    parser.add_argument("--model", type=str, default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--project", type=Path, default=ROOT / "runs")
    parser.add_argument("--name", type=str, default="yolo_tabletop")
    args = parser.parse_args()

    import torch
    from ultralytics import YOLO

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training {args.model} on {args.data} (device={device}, epochs={args.epochs}, imgsz={args.imgsz})", flush=True)

    out_dir = args.project / args.name
    if out_dir.exists():
        shutil.rmtree(out_dir)

    model = YOLO(args.model)
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        project=str(args.project),
        name=args.name,
        exist_ok=True,
        # Keep hue jitter mild (color separates red/yellow/blue/brown), strong brightness/geometry aug
        hsv_h=0.012,
        hsv_s=0.45,
        hsv_v=0.35,
        degrees=15.0,
        translate=0.12,
        scale=0.35,
        fliplr=0.5,
        mosaic=0.8,
        patience=20,
        workers=0,
        verbose=True,
    )

    best_pt = out_dir / "weights" / "best.pt"
    if best_pt.exists():
        metrics = YOLO(str(best_pt)).val(data=str(args.data), imgsz=args.imgsz, device=device, workers=0)
        print(
            f"BEST YOLO VAL -> mAP50={metrics.box.map50:.4f}, mAP50-95={metrics.box.map:.4f}, "
            f"P={metrics.box.mp:.4f}, R={metrics.box.mr:.4f} | weights={best_pt}",
            flush=True,
        )


if __name__ == "__main__":
    main()
