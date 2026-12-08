"""Check raw PyTorch/ONNX predictions and time CPU inference only."""
import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO

from onnx_lab import session, tensor
from prepare import images


def timed(call, samples):
    start = time.perf_counter()
    value = call()
    samples.append(1000 * (time.perf_counter() - start))
    return value


@torch.inference_mode()
def compare(weights, model, folder, limit=10):
    if limit < 1 or not weights.is_file() or weights.suffix != ".pt":
        raise ValueError("Expected local .pt weights and positive limit")
    network = YOLO(str(weights)).model.float().cpu().eval()
    engine = session(model)
    source, = engine.get_inputs()
    size = source.shape[-1]
    if not isinstance(size, int) or source.shape != [1, 3, size, size]:
        raise ValueError("Expected a static square image")
    paths = images(folder)[:limit]
    pt_times, ort_times = [], []
    errors = []
    for i, p in enumerate(paths):
        data = tensor(p, size)
        batch = torch.from_numpy(data)
        feed = {source.name: data}
        if i == 0:
            network(batch)
            engine.run(None, feed)
        prediction = timed(lambda: network(batch), pt_times)
        if isinstance(prediction, (tuple, list)):
            prediction = prediction[0]
        exported, = timed(lambda: engine.run(None, feed), ort_times)
        reference = prediction.numpy()
        if not (np.isfinite(reference).all() and np.isfinite(exported).all()):
            raise ValueError("Non-finite scores")
        np.testing.assert_allclose(exported, reference, atol=1e-3, rtol=1e-5)
        errors.append(float(np.max(np.abs(reference - exported))))
    return {"images": len(paths), "max_abs_error": max(errors),
            "torch_median_ms": statistics.median(pt_times),
            "ort_median_ms": statistics.median(ort_times)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("weights", "model", "folder"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--limit", type=int, default=10)
    torch.set_num_threads(2)
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2))
