"""Split a static YOLO detector and check the composed ONNX outputs on CPU."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort


def session(path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def letterbox(image, size):
    if image is None:
        raise ValueError("Cannot decode input image")
    h, w = image.shape[:2]
    ratio = size / max(h, w)
    nw, nh = max(1, round(w * ratio)), max(1, round(h * ratio))
    x, y = (size - nw) // 2, (size - nh) // 2
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[y:y+nh, x:x+nw] = cv2.resize(image, (nw, nh))
    return canvas


def tensor(path, size):
    image = letterbox(cv2.imread(str(path)), size)
    return cv2.dnn.blobFromImage(image, 1 / 255, swapRB=True)


def boundary(graph):
    """Find two three-scale branches before YOLO's DFL and class decoding."""
    producer = {out: node for node in graph.node for out in node.output}
    cuts = []
    for node in graph.node:
        if node.op_type != "Concat" or len(node.input) != 3:
            continue
        parents = [producer.get(name) for name in node.input]
        if all(p is not None and p.op_type == "Reshape" for p in parents):
            cuts.extend(p.input[0] for p in parents)
    if len(cuts) != 6 or len(set(cuts)) != 6:
        raise ValueError("Expected six distinct detector tensors before reshape")
    return cuts


def split_check(model, image, output):
    graph = onnx.load(str(model), load_external_data=False).graph
    onnx.checker.check_model(str(model))
    full = session(model)
    source, = full.get_inputs()
    result, = full.get_outputs()
    size = source.shape[-1]
    if not isinstance(size, int) or source.shape != [1, 3, size, size]:
        raise ValueError("Expected static [1, 3, S, S] input")
    cuts = boundary(graph)
    feed = {source.name: tensor(image, size)}
    expected, = full.run(None, feed)
    output.mkdir(parents=True, exist_ok=False)
    first, last = output / "features.onnx", output / "decode.onnx"
    onnx.utils.extract_model(str(model), str(first), [source.name], cuts)
    onnx.utils.extract_model(str(model), str(last), cuts, [result.name])
    features = session(first)
    values = features.run(None, feed)
    by_name = {info.name: value for info, value in zip(features.get_outputs(), values)}
    actual, = session(last).run(None, by_name)
    if not (np.isfinite(actual).all() and np.isfinite(expected).all()):
        raise ValueError("Non-finite output")
    np.testing.assert_allclose(actual, expected, atol=1e-3, rtol=1e-5)
    report = dict(model=model.name, input=source.shape, output=list(actual.shape),
                  boundary={k: list(v.shape) for k, v in by_name.items()},
                  max_abs_error=float(np.max(np.abs(actual - expected))))
    (output / "check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("model", "image", "output"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    print(json.dumps(split_check(**vars(args)), indent=2))
