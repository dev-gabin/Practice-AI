"""CPU integration test with generated shapes. No external dataset required."""
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

from compare import compare
from onnx_lab import split_check
from prepare import calibration, label
from train import export, train


def smoke(base):
    torch.set_num_threads(2)
    for split, tone in [("train", 0), ("val", 35)]:
        for kind in ("images", "labels"):
            (base / kind / split).mkdir(parents=True)
        for i in range(4):
            pixel = np.full((96, 96, 3), tone + 5 * i, np.uint8)
            cv2.rectangle(pixel, (24, 24), (72, 72), (210, 190, 160), -1)
            if not cv2.imwrite(str(base / "images" / split / f"{i}.png"), pixel):
                raise OSError("Unable to write sample image")
            annotation = base / "labels" / split / f"{i}.txt"
            annotation.write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")
    data = base / "data.yaml"
    config = {"path": str(base), "train": "images/train", "val": "images/val",
              "names": ["box"]}
    data.write_text(yaml.safe_dump(config), encoding="utf-8")
    train("yolov8n.yaml", data, base / "run", "cpu", 1, 96, 2, False)
    pt = base / "run/fit/weights/best.pt"
    export(pt, base / "export", 96)
    model = base / "export/detector.onnx"
    val = base / "images/val"
    print(json.dumps(compare(pt, model, val), indent=2))
    print(json.dumps(split_check(model, val / "0.png", base / "parts"), indent=2))
    if calibration(val, base / "calib", 96, 4) != 4:
        raise RuntimeError("Missing calibration images")
    if label(val, base / "predictions", pt, 0.5) != 4:
        raise RuntimeError("Missing previews")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        smoke(Path(tmp).resolve())
    print("CPU smoke test passed")
