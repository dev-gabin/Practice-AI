"""Local YOLO training, export and synchronized matrix timing."""
import argparse
import json
import statistics
import time
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil

import torch
import yaml
from ultralytics import YOLO


def matmul(device, size, repeats):
    target = torch.device(device)
    if size < 1 or repeats < 1:
        raise ValueError("Use positive size and repeats")
    torch.manual_seed(7)
    a, b = [torch.randn(size, size).to(target) for _ in range(2)]
    out = torch.empty_like(a)
    times = []
    for i in range(repeats + 2):
        if target.type == "cuda":
            torch.cuda.synchronize(target)
        start = time.perf_counter()
        torch.mm(a, b, out=out)
        if target.type == "cuda":
            torch.cuda.synchronize(target)
        if i >= 2:
            times.append(1000 * (time.perf_counter() - start))
    return {"device": device, "size": size, "median_ms": statistics.median(times)}


def train(model, data, output, device, epochs, size, batch, single):
    config = yaml.safe_load(data.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or "download" in config:
        raise ValueError("Use a local dataset YAML without download commands")
    if not all(config.get(k) for k in ["train", "val"]):
        raise ValueError("Missing train or val split")
    if min(epochs, size, batch) < 1 or size % 32:
        raise ValueError("Use positive values and an image size divisible by 32")
    detector = YOLO(str(model), task="detect")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    gpu = torch.device(device)
    if gpu.type == "cuda":
        torch.cuda.reset_peak_memory_stats(gpu)
    start = time.perf_counter()
    detector.train(data=str(data.resolve()), epochs=epochs, imgsz=size,
                   batch=batch, device=device, project=str(output), name="fit",
                   single_cls=single, workers=0, seed=7, plots=False, amp=False,
                   pretrained=False, exist_ok=False)
    report = {"seconds": time.perf_counter() - start, "device": device,
              "peak_allocated_mib": (torch.cuda.max_memory_allocated(gpu) / 2**20
                                     if gpu.type == "cuda" else None),
              "map50_95": float(detector.metrics.box.map)}
    (output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def export(weights, output, size):
    if weights.suffix != ".pt" or not weights.is_file():
        raise ValueError("Provide a trusted local .pt file")
    output.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory() as tmp:
        local = Path(tmp) / "detector.pt"
        shutil.copyfile(weights, local)
        saved = YOLO(str(local)).export(format="onnx", imgsz=size, device="cpu",
                                       dynamic=False, simplify=False, opset=17)
        shutil.copyfile(saved, output / "detector.onnx")
    return {"bytes": (output / "detector.onnx").stat().st_size}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    speed = commands.add_parser("matmul")
    speed.add_argument("--size", type=int, default=1024)
    speed.add_argument("--repeats", type=int, default=10)
    speed.add_argument("--device", default="cpu")
    speed.set_defaults(run=matmul)
    fit = commands.add_parser("fit")
    fit.add_argument("model", help="Trusted local checkpoint or model YAML")
    fit.add_argument("data", type=Path)
    fit.add_argument("output", type=Path)
    fit.add_argument("--device", default="cpu")
    fit.add_argument("--epochs", type=int, default=3)
    fit.add_argument("--batch", type=int, default=4)
    fit.add_argument("--size", type=int, default=640)
    fit.add_argument("--single", action="store_true")
    fit.set_defaults(run=train)
    convert = commands.add_parser("export")
    convert.add_argument("weights", type=Path)
    convert.add_argument("output", type=Path)
    convert.add_argument("--size", type=int, default=640)
    convert.set_defaults(run=export)
    opts = vars(parser.parse_args())
    run = opts.pop("run")
    print(json.dumps(run(**opts), indent=2))
