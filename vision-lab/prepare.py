"""Prepare fresh image folders without editing source images or labels."""
import argparse
import random
from pathlib import Path

import cv2

from onnx_lab import letterbox


def save(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(path)


def frames(video, output, step, limit):
    if min(step, limit) < 1:
        raise ValueError("Positive step and limit required")
    reader = cv2.VideoCapture(str(video))
    try:
        if not reader.isOpened():
            raise ValueError("Video cannot be opened")
        output.mkdir(parents=True, exist_ok=False)
        count = 0
        for i in range(step * limit):
            ok, frame = reader.read()
            if not ok:
                break
            if i % step == 0:
                save(output / f"frame_{i:08d}.png", frame)
                count += 1
        if not count:
            raise ValueError("No readable frames")
        return count
    finally:
        reader.release()


def images(folder):
    files = sorted(p for p in folder.iterdir() if p.is_file()
                   and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    if not files:
        raise ValueError("No images in the selected directory")
    return files


def calibration(folder, output, size, limit):
    if min(size, limit) < 1:
        raise ValueError("Positive size and limit required")
    files = images(folder)
    chosen = random.Random(7).sample(files, min(limit, len(files)))
    output.mkdir(parents=True, exist_ok=False)
    for i, path in enumerate(chosen):
        save(output / f"{i:05d}.png", letterbox(cv2.imread(str(path)), size))
    return len(chosen)


def label(folder, output, weights, confidence):
    from ultralytics import YOLO

    if not weights.is_file() or not 0 <= confidence <= 1:
        raise ValueError("Check weights and confidence")
    files = images(folder)
    if len({p.stem.casefold() for p in files}) != len(files):
        raise ValueError("Duplicate image stems would overwrite labels")
    detector = YOLO(str(weights), task="detect")
    output.mkdir(parents=True, exist_ok=False)
    for name in ("labels", "preview"):
        (output / name).mkdir()
    for p in files:
        result, = detector.predict(str(p), conf=confidence, device="cpu",
                                   save=False, verbose=False)
        rows = []
        for box in result.boxes:
            coords = " ".join(f"{v:.7f}" for v in box.xywhn[0].tolist())
            rows.append(f"{int(box.cls.item())} {coords}\n")
        (output / "labels" / (p.stem + ".txt")).write_text("".join(rows), encoding="utf-8")
        save(output / "preview" / (p.stem + ".png"), result.plot())
    return len(files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    for name, func, src in [("frames", frames, "video"), ("calib", calibration, "folder"),
                            ("label", label, "folder")]:
        sub = commands.add_parser(name)
        sub.add_argument(src, type=Path)
        sub.add_argument("output", type=Path)
        sub.set_defaults(run=func)
        if name != "label":
            sub.add_argument("--limit", type=int, default=100)
        if name == "frames":
            sub.add_argument("--step", type=int, default=30)
        elif name == "calib":
            sub.add_argument("--size", type=int, default=640)
        else:
            sub.add_argument("weights", type=Path)
            sub.add_argument("--confidence", type=float, default=0.5)
    options = vars(parser.parse_args())
    run = options.pop("run")
    print(run(**options), "images")
