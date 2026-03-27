from typing import NamedTuple

import cv2
import numpy as np

from src.config import FilterConfig
from src.models.plane_detector import BBox


class FilteredPoly(NamedTuple):
    polygon: np.ndarray
    score: float


def filter_by_area(
    polygons: list[np.ndarray],
    scores: list[float],
    img_width: int,
    img_height: int,
    min_area_ratio: float,
) -> list[FilteredPoly]:
    min_area = max(1, int(img_width * img_height * min_area_ratio))
    result = []
    for poly, score in zip(polygons, scores):
        x, y, w, h = cv2.boundingRect(np.array(poly, dtype=np.int32))
        if w * h >= min_area:
            result.append(FilteredPoly(poly, score))
    return result


def filter_by_proportions(
    items: list[FilteredPoly],
    img_width: int,
    img_height: int,
    config: FilterConfig,
) -> list[FilteredPoly]:
    result = []
    for item in items:
        x, y, w, h = cv2.boundingRect(np.array(item.polygon, dtype=np.int32))
        if w <= 0 or h <= 0:
            continue

        wh_ratio = float(w) / float(h + 1e-9)
        area_frac = (w * h) / float(img_width * img_height)
        height_frac = float(h) / float(img_height)

        if (
            wh_ratio < config.min_wh_ratio
            or wh_ratio > config.max_wh_ratio
            or area_frac > config.max_box_area_ratio
            or height_frac < config.min_box_height_ratio
        ):
            continue

        result.append(item)
    return result


def remove_overlapping(
    items: list[FilteredPoly],
    iou_threshold: float,
    max_boxes: int,
) -> list[FilteredPoly]:
    if not items:
        return []

    sorted_items = sorted(items, key=lambda x: x.score, reverse=True)
    kept: list[FilteredPoly] = []

    for item in sorted_items:
        bx, by, bw, bh = cv2.boundingRect(np.array(item.polygon, dtype=np.int32))

        is_overlapping = False
        for kept_item in kept:
            kx, ky, kw, kh = cv2.boundingRect(
                np.array(kept_item.polygon, dtype=np.int32)
            )
            if _rect_iou((bx, by, bw, bh), (kx, ky, kw, kh)) > iou_threshold:
                is_overlapping = True
                break

        if not is_overlapping:
            kept.append(item)
            if len(kept) >= max_boxes:
                break

    return kept


def filter_by_plane_overlap(
    polygons: list[np.ndarray],
    scores: list[float],
    plane_bbox: BBox,
    config: FilterConfig,
) -> list[FilteredPoly]:
    px, py, pw, ph = plane_bbox
    result = []

    for poly, score in zip(polygons, scores):
        bx, by, bw, bh = cv2.boundingRect(np.array(poly, dtype=np.int32))
        area = bw * bh

        if area <= 0:
            continue

        inter_x1 = max(bx, px)
        inter_y1 = max(by, py)
        inter_x2 = min(bx + bw, px + pw)
        inter_y2 = min(by + bh, py + ph)
        inter_w = max(0, inter_x2 - inter_x1)
        inter_h = max(0, inter_y2 - inter_y1)
        inter_area = inter_w * inter_h

        overlap_ratio = inter_area / float(area)
        if (
            overlap_ratio >= config.plane_overlap_threshold
            and score >= config.plane_min_score
        ):
            result.append(FilteredPoly(poly, score))

    return result


def _rect_iou(
    box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]
) -> float:
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b

    inter_x1 = max(ax, bx)
    inter_y1 = max(ay, by)
    inter_x2 = min(ax + aw, bx + bw)
    inter_y2 = min(ay + ah, by + bh)

    inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
    union = aw * ah + bw * bh - inter_area

    return inter_area / union if union > 0 else 0.0
