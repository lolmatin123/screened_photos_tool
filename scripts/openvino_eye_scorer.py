#!/usr/bin/env python3.11
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from openvino._pyopenvino import Core, Tensor


def softmax(values: np.ndarray) -> np.ndarray:
    values = values.astype(np.float64).reshape(-1)
    values -= np.max(values)
    exp = np.exp(values)
    return exp / np.sum(exp)


def predict_closed_probability(compiled_model, crop_path: Path) -> float | None:
    image = cv2.imread(str(crop_path), cv2.IMREAD_COLOR)
    if image is None:
        return None

    resized = cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA)
    nchw = np.transpose(resized, (2, 0, 1))[None, ...].astype(np.float32)
    request = compiled_model.create_infer_request()
    request.infer({compiled_model.input(0): Tensor(nchw)}, False, True)
    output = request.get_output_tensor().data
    probabilities = softmax(np.asarray(output))
    if probabilities.shape[0] < 2:
        return None
    return float(probabilities[1])


def main() -> int:
    parser = argparse.ArgumentParser(description="Score eye crops with OpenVINO open-closed-eye-0001.")
    parser.add_argument("--model", required=True, help="Path to open-closed-eye ONNX/IR model.")
    parser.add_argument("--crops", nargs="+", required=True, help="One or more eye crop image paths.")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        print(json.dumps({"error": f"model not found: {model_path}"}), file=sys.stderr)
        return 2

    core = Core()
    model = core.read_model(str(model_path))
    compiled_model = core.compile_model(model, "CPU", {})

    closed = []
    for crop in args.crops:
        probability = predict_closed_probability(compiled_model, Path(crop))
        closed.append(probability)

    valid = [value for value in closed if value is not None]
    payload = {
        "closed": closed,
        "avg_closed": float(np.mean(valid)) if valid else None,
        "max_closed": float(np.max(valid)) if valid else None,
        "min_closed": float(np.min(valid)) if valid else None,
    }
    print(json.dumps(payload, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
