import os
import tempfile
import time
from typing import NamedTuple

import cv2
import numpy as np

from src.config import PipelineConfig
from src.models.detector import TextDetector
from src.models.plane_detector import BBox, PlaneDetector
from src.models.recognizer import TextRecognizer
from src.processing.annotation import annotate_image, save_annotated
from src.processing.crop import crop_to_plane, extract_text_crops
from src.processing.filter import (
    FilteredPoly,
    filter_by_area,
    filter_by_proportions,
    remove_overlapping,
)
from src.registration import try_match_with_replacements


class RecognitionResult(NamedTuple):
    polygons: list[list]
    det_scores: list[float]
    rec_texts: list[str]
    rec_scores: list[float]
    det_time: float
    rec_time: float
    total_time: float
    plane_bbox: BBox | None


class RecognitionPipeline:
    def __init__(self, config: PipelineConfig | None = None) -> None:
        self._config = config or PipelineConfig()
        self._detector = TextDetector(self._config.detector)
        self._recognizer = TextRecognizer(self._config.recognizer)
        self._plane_detector = PlaneDetector(self._config.plane_detection)

    def run(
        self, image_path: str, save: bool = False, output_path: str | None = None
    ) -> RecognitionResult:
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")

        plane_bbox = None
        if self._config.plane_first:
            plane_bbox = self._plane_detector.detect(image_path)

        if plane_bbox is not None:
            result = self._run_with_plane(image, image_path, plane_bbox)
        else:
            result = self._run_without_plane(image, image_path)

        if save:
            self._save_result(image_path, result, output_path)

        return result

    def _run_with_plane(
        self, image: np.ndarray, image_path: str, plane_bbox: BBox
    ) -> RecognitionResult:
        config = self._config

        cropped, crop_x, crop_y = crop_to_plane(image, plane_bbox, config.crop)

        if cropped.size == 0:
            return RecognitionResult([], [], [], [], 0.0, 0.0, 0.0, plane_bbox)

        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
                temp_path = tmp.name
            cv2.imwrite(temp_path, cropped)

            det_start = time.perf_counter()
            polygons, scores = self._detector.predict(temp_path)
            det_time = time.perf_counter() - det_start

            if len(polygons) == 0:
                return RecognitionResult(
                    [], [], [], [], det_time, 0.0, det_time, plane_bbox
                )

            h, w = cropped.shape[:2]
            filtered = filter_by_area(
                polygons, scores, w, h, config.filters.min_area_ratio
            )

            if config.filters.proportions_enabled:
                filtered = filter_by_proportions(filtered, w, h, config.filters)

            filtered = remove_overlapping(
                filtered,
                config.filters.iou_threshold,
                config.filters.max_boxes,
            )

            poly_list = [f.polygon for f in filtered]
            crops = extract_text_crops(cropped, poly_list, config.crop)

            rec_start = time.perf_counter()
            rec_results = self._recognizer.predict(crops)
            rec_time = time.perf_counter() - rec_start

            out_polys, out_det_scores, out_texts, out_rec_scores = self._build_output(
                filtered, rec_results, crop_x, crop_y
            )

            return RecognitionResult(
                out_polys,
                out_det_scores,
                out_texts,
                out_rec_scores,
                det_time,
                rec_time,
                det_time + rec_time,
                plane_bbox,
            )

        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

    def _run_without_plane(
        self, image: np.ndarray, image_path: str
    ) -> RecognitionResult:
        config = self._config

        det_start = time.perf_counter()
        polygons, scores = self._detector.predict(image_path)
        det_time = time.perf_counter() - det_start

        if len(polygons) == 0:
            return RecognitionResult([], [], [], [], det_time, 0.0, det_time, None)

        h, w = image.shape[:2]
        filtered = filter_by_area(polygons, scores, w, h, config.filters.min_area_ratio)

        if config.filters.proportions_enabled:
            filtered = filter_by_proportions(filtered, w, h, config.filters)

        filtered = remove_overlapping(
            filtered,
            config.filters.iou_threshold,
            config.filters.max_boxes,
        )

        poly_list = [f.polygon for f in filtered]
        crops = extract_text_crops(image, poly_list, config.crop)

        rec_start = time.perf_counter()
        rec_results = self._recognizer.predict(crops)
        rec_time = time.perf_counter() - rec_start

        out_polys, out_det_scores, out_texts, out_rec_scores = self._build_output(
            filtered, rec_results, 0, 0
        )

        return RecognitionResult(
            out_polys,
            out_det_scores,
            out_texts,
            out_rec_scores,
            det_time,
            rec_time,
            det_time + rec_time,
            None,
        )

    def _build_output(
        self,
        filtered: list[FilteredPoly],
        rec_results: list[dict],
        offset_x: int,
        offset_y: int,
    ) -> tuple[list, list[float], list[str], list[float]]:
        out_polys = []
        out_det_scores = []
        out_texts = []
        out_rec_scores = []

        for i, item in enumerate(filtered):
            if i >= len(rec_results):
                break

            rec = rec_results[i]
            rec_score = rec["rec_score"]

            if not self._recognizer.is_confident(rec_score):
                continue

            raw_text = self._recognizer.filter_text(rec["rec_text"])
            matched_text, is_valid = try_match_with_replacements(raw_text)

            if not is_valid:
                continue

            poly = np.array(item.polygon, dtype=np.float32)
            if offset_x != 0 or offset_y != 0:
                poly[:, 0] += offset_x
                poly[:, 1] += offset_y

            out_polys.append(poly.tolist())
            out_det_scores.append(item.score)
            out_texts.append(matched_text)
            out_rec_scores.append(rec_score)

        return out_polys, out_det_scores, out_texts, out_rec_scores

    def _save_result(
        self, image_path: str, result: RecognitionResult, output_path: str | None
    ) -> str:
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")

        annotated = annotate_image(
            image,
            [np.array(p) for p in result.polygons],
            result.rec_texts,
            result.det_scores,
            result.rec_scores,
            result.plane_bbox,
        )

        if output_path is None:
            base = os.path.splitext(image_path)[0]
            output_path = f"{base}_detected.jpg"

        return save_annotated(annotated, output_path)
