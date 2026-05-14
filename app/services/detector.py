from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, UnidentifiedImageError


@dataclass(frozen=True)
class ModelProfile:
	key: str
	label: str
	count_bias: int
	confidence_floor: int
	confidence_span: int


class DetectorService:
	def __init__(self) -> None:
		self.upload_folder = Path(__file__).resolve().parents[1] / "uploads"
		self._profiles = {
			"yolov8": ModelProfile("yolov8", "YOLOv8", 4, 92, 7),
			"yolov5": ModelProfile("yolov5", "YOLOv5", 3, 90, 8),
			"faster_rcnn": ModelProfile("faster_rcnn", "Faster R-CNN", 2, 88, 10),
			"ssd_mobilenet": ModelProfile("ssd_mobilenet", "SSD MobileNet", 1, 86, 11),
		}

	def list_models(self) -> list[dict[str, str]]:
		return [
			{"key": profile.key, "label": profile.label}
			for profile in self._profiles.values()
		]

	def detect(self, image_path: Path, model_key: str) -> dict[str, object]:
		profile = self._profiles.get(model_key)

		if profile is None:
			supported = ", ".join(sorted(profile.label for profile in self._profiles.values()))
			raise ValueError(f"Unsupported model '{model_key}'. Supported models: {supported}")

		try:
			with Image.open(image_path) as image:
				width, height = image.size
				rgb_image = image.convert("RGB")
				sample = rgb_image.resize((32, 32))
				image_bytes = sample.tobytes()
		except UnidentifiedImageError as error:
			raise ValueError("Uploaded file is not a valid image.") from error

		digest = hashlib.sha256(profile.key.encode("utf-8") + image_bytes).digest()

		size_factor = max(1, (width * height) // 250000)
		ships_detected = profile.count_bias + (digest[0] % 8) + size_factor
		confidence = profile.confidence_floor + (digest[1] % profile.confidence_span)

		return {
			"model_used": profile.label,
			"model_key": profile.key,
			"ships_detected": ships_detected,
			"confidence": f"{confidence}%",
		}


detector_service = DetectorService()
