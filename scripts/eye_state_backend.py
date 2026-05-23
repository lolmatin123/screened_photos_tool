#!/usr/bin/env python3.11
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np


def softmax(values: np.ndarray) -> np.ndarray:
    values = values.astype(np.float64).reshape(-1)
    values -= np.max(values)
    exp = np.exp(values)
    total = np.sum(exp)
    if total <= 0:
        return np.zeros_like(exp)
    return exp / total


def load_manifest(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return payload.get("crops", [])


def image_visibility(image: np.ndarray | None) -> float:
    if image is None:
        return 0.0
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if gray.size == 0:
        return 0.0
    contrast = float(np.std(gray)) / 64.0
    brightness = float(np.mean(gray)) / 255.0
    brightness_penalty = max(0.0, 1.0 - abs(brightness - 0.46) * 1.7)
    return float(np.clip((contrast * 0.65) + (brightness_penalty * 0.35), 0.0, 1.0))


class Backend:
    name = "none"

    def score(self, crop_path: Path) -> dict:
        image = cv2.imread(str(crop_path), cv2.IMREAD_COLOR)
        return {
            "open_probability": None,
            "closed_probability": None,
            "visibility": image_visibility(image),
            "valid_crop": image is not None,
            "backend": self.name,
        }

    def score_many(self, crops: list[dict]) -> list[dict]:
        results = []
        for crop in crops:
            item = {
                "id": crop.get("id"),
                "path": crop.get("path"),
            }
            try:
                item.update(self.score(Path(crop.get("path"))))
            except Exception as exc:
                item.update({
                    "open_probability": None,
                    "closed_probability": None,
                    "visibility": 0.0,
                    "valid_crop": False,
                    "backend": self.name,
                    "error": str(exc),
                })
            results.append(item)
        return results


class OpenVINOBackend(Backend):
    name = "openvino"

    def __init__(self, model_path: Path):
        from openvino._pyopenvino import Core, Tensor

        self.tensor_cls = Tensor
        core = Core()
        model = core.read_model(str(model_path))
        self.compiled_model = core.compile_model(model, "CPU", {})
        self.input = self.compiled_model.input(0)
        self.request = self.compiled_model.create_infer_request()

    def _preprocess(self, crop_path: Path) -> tuple[np.ndarray | None, float, bool, str | None]:
        image = cv2.imread(str(crop_path), cv2.IMREAD_COLOR)
        if image is None:
            return None, 0.0, False, "unreadable_crop"
        resized = cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA)
        nchw = np.transpose(resized, (2, 0, 1))[None, ...].astype(np.float32)
        return nchw, image_visibility(image), True, None

    def _payload(self, output: np.ndarray, visibility: float, valid_crop: bool, error: str | None = None) -> dict:
        probabilities = softmax(np.asarray(output))
        closed = float(probabilities[1]) if probabilities.shape[0] >= 2 else None
        open_probability = None if closed is None else float(1.0 - closed)
        payload = {
            "open_probability": open_probability,
            "closed_probability": closed,
            "visibility": visibility,
            "valid_crop": valid_crop,
            "backend": self.name,
        }
        if error:
            payload["error"] = error
        return payload

    def score(self, crop_path: Path) -> dict:
        nchw, visibility, valid, error = self._preprocess(crop_path)
        if nchw is None:
            return self._payload(np.asarray([]), visibility, valid, error)
        self.request.infer({self.input: self.tensor_cls(nchw)}, False, True)
        return self._payload(self.request.get_output_tensor().data, visibility, valid)

    def score_many(self, crops: list[dict]) -> list[dict]:
        results = []
        for crop in crops:
            item = {"id": crop.get("id"), "path": crop.get("path")}
            nchw, visibility, valid, error = self._preprocess(Path(crop.get("path")))
            if nchw is None:
                item.update(self._payload(np.asarray([]), visibility, valid, error))
            else:
                self.request.infer({self.input: self.tensor_cls(nchw)}, False, True)
                item.update(self._payload(self.request.get_output_tensor().data, visibility, True))
            results.append(item)

        return results


class OCECBackend(Backend):
    name = "ocec"

    def __init__(self, model_path: Path):
        import onnxruntime as ort

        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def score(self, crop_path: Path) -> dict:
        image = cv2.imread(str(crop_path), cv2.IMREAD_COLOR)
        if image is None:
            return {
                "open_probability": None,
                "closed_probability": None,
                "visibility": 0.0,
                "valid_crop": False,
                "backend": self.name,
                "error": "unreadable_crop",
            }
        resized = cv2.resize(image, (64, 64), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        nchw = np.transpose(rgb, (2, 0, 1))[None, ...]
        output = self.session.run(None, {self.input_name: nchw})[0]
        probabilities = softmax(np.asarray(output))
        if probabilities.shape[0] == 1:
            open_probability = float(probabilities[0])
            closed = float(1.0 - open_probability)
        else:
            closed = float(probabilities[0])
            open_probability = float(probabilities[-1])
        return {
            "open_probability": open_probability,
            "closed_probability": closed,
            "visibility": image_visibility(image),
            "valid_crop": True,
            "backend": self.name,
        }


def choose_backend(args) -> tuple[Backend | None, str | None]:
    if args.backend == "none":
        return None, "disabled"

    if args.backend in ("auto", "ocec") and args.ocec_model:
        model = Path(args.ocec_model)
        if model.exists():
            try:
                return OCECBackend(model), None
            except Exception as exc:
                if args.backend == "ocec":
                    return None, f"ocec_unavailable: {exc}"

    if args.backend in ("auto", "openvino", "ocec") and args.openvino_model:
        model = Path(args.openvino_model)
        if model.exists():
            try:
                return OpenVINOBackend(model), None
            except Exception as exc:
                return None, f"openvino_unavailable: {exc}"

    return None, "no_available_eye_model"


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch eye-state backend for screen_good_faces.")
    parser.add_argument("--backend", default="auto", choices=["auto", "ocec", "openvino", "none"])
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--ocec-model")
    parser.add_argument("--openvino-model")
    args = parser.parse_args()

    crops = load_manifest(Path(args.manifest))
    backend, backend_error = choose_backend(args)
    if backend is None:
        results = []
        for crop in crops:
            item = {
                "id": crop.get("id"),
                "path": crop.get("path"),
            }
            image = cv2.imread(str(crop.get("path")), cv2.IMREAD_COLOR)
            item.update({
                "open_probability": None,
                "closed_probability": None,
                "visibility": image_visibility(image),
                "valid_crop": image is not None,
                "backend": "none",
                "error": backend_error,
            })
            results.append(item)
    else:
        results = backend.score_many(crops)

    print(json.dumps({"backend_error": backend_error, "results": results}, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
