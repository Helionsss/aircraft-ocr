import cv2
import numpy as np

from src.config import CropConfig
from src.models.plane_detector import BBox


def crop_to_plane(
    image: np.ndarray,
    plane_bbox: BBox,
    config: CropConfig | None = None,
) -> tuple[np.ndarray, int, int]:
    cfg = config or CropConfig()
    x, y, w, h = plane_bbox
    img_h, img_w = image.shape[:2]

    pad_w = int(w * cfg.plane_padding_ratio)
    pad_h = int(h * cfg.plane_padding_ratio)

    x1 = max(0, x - pad_w)
    y1 = max(0, y - pad_h)
    x2 = min(img_w, x + w + pad_w)
    y2 = min(img_h, y + h + pad_h)

    return image[y1:y2, x1:x2], x1, y1


def extract_text_crops(
    image: np.ndarray,
    polygons: list[np.ndarray],
    config: CropConfig | None = None,
) -> list[np.ndarray]:
    cfg = config or CropConfig()
    crops = []
    img_h, img_w = image.shape[:2]

    for poly in polygons:
        x, y, w, h = cv2.boundingRect(np.array(poly, dtype=np.int32))

        if cfg.box_expand_ratio > 0:
            expand_x = int(w * cfg.box_expand_ratio / 2)
            expand_y = int(h * cfg.box_expand_ratio / 2)
            x = max(0, x - expand_x)
            y = max(0, y - expand_y)
            w = min(img_w - x, w + 2 * expand_x)
            h = min(img_h - y, h + 2 * expand_y)

        crops.append(image[y : y + h, x : x + w])

    return crops
