from typing import NamedTuple

import cv2
import numpy as np
from ultralytics import YOLO

from src.config import PlaneDetectionConfig


class BBox(NamedTuple):
    x: int
    y: int
    width: int
    height: int


class PlaneDetector:
    def __init__(self, config: PlaneDetectionConfig | None = None) -> None:
        self._config = config or PlaneDetectionConfig()
        self._model = YOLO(self._config.model_path)

    def detect(self, image_path: str) -> BBox | None:
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")

        h, w = image.shape[:2]
        scale, small = self._resize_for_detection(image, h, w)

        results = self._model(small, verbose=False)
        return self._find_largest_plane(results, scale, w, h)

    def _resize_for_detection(
        self, image: np.ndarray, h: int, w: int
    ) -> tuple[float, np.ndarray]:
        max_side = max(h, w)
        if max_side > self._config.max_side:
            scale = self._config.max_side / float(max_side)
            resized = cv2.resize(
                image,
                (int(w * scale), int(h * scale)),
                interpolation=cv2.INTER_LINEAR,
            )
            return scale, resized
        return 1.0, image

    def _find_largest_plane(
        self, results, scale: float, img_w: int, img_h: int
    ) -> BBox | None:
        best: BBox | None = None
        best_area = 0
        min_area = img_w * img_h * self._config.min_area_ratio

        for result in results:
            for box in result.boxes:
                xyxy = box.xyxy[0].cpu().numpy()
                x1, y1, x2, y2 = xyxy

                if scale != 1.0:
                    x1, y1, x2, y2 = (
                        int(x1 / scale),
                        int(y1 / scale),
                        int(x2 / scale),
                        int(y2 / scale),
                    )

                box_w = int(x2 - x1)
                box_h = int(y2 - y1)
                area = box_w * box_h

                if area >= min_area and area > best_area:
                    best_area = area
                    best = BBox(int(x1), int(y1), box_w, box_h)

        return best
