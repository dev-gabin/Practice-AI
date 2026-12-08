"""Inspect an AI-G bundle and summarize tc-nn-app logs offline."""
import argparse
import json
import math
import re
from pathlib import Path


def inspect_bundle(folder):
    sizes = {}
    for name in ("net.so", "npu_cmd.bin", "quantized_network.bin"):
        p = folder / name
        if p.is_symlink() or not p.is_file() or not p.stat().st_size:
            raise ValueError(f"Missing, empty or linked file: {name}")
        sizes[name] = p.stat().st_size
    return sizes


def parse(text):
    counts = re.findall(r"\b(\d+)\s+objects?\s+(?:is|are)\s+detected\b", text)
    hits = re.findall(r"class:\s*(\d+)\s+score:[ \t]*(\S+)", text)
    for _, token in hits:
        if not re.fullmatch(r"(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?", token):
            raise ValueError("Invalid detection score")
        if not math.isfinite(float(token)):
            raise ValueError("Non-finite detection score")
    if len(counts) != 1 or int(counts[0]) != len(hits):
        raise ValueError("Expected one complete detection summary per log")
    flags = []
    if "SIGINT" in text:
        flags.append("interrupted")
    if "[ERROR]" in text:
        flags.append("error")
    if "tc-nn-app finish" not in text:
        flags.append("no_finish")
    return {"count": int(counts[0]), "flags": flags,
            "detections": [{"class_id": int(c), "raw_score": float(s)} for c, s in hits]}


def report(logs, bundle=None):
    rows = [parse(p.read_text(encoding="utf-8", errors="replace")) for p in logs]
    result = {"logs": len(rows), "with_boxes": sum(r["count"] > 0 for r in rows),
              "flagged": sum(bool(r["flags"]) for r in rows), "records": rows}
    if bundle:
        result["file_bytes"] = inspect_bundle(bundle)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--bundle", type=Path)
    args = parser.parse_args()
    paths = []
    for p in args.logs:
        paths.extend(sorted(p.glob("*.log")) if p.is_dir() else [p])
    if not paths:
        parser.error("No logs found")
    print(json.dumps(report(paths, args.bundle), indent=2))
