import cv2
import numpy as np

from src.models.plane_detector import BBox


def annotate_image(
    image: np.ndarray,
    polygons: list[np.ndarray],
    texts: list[str],
    det_scores: list[float],
    rec_scores: list[float],
    plane_bbox: BBox | None = None,
) -> np.ndarray:
    annotated = image.copy()

    if plane_bbox is not None:
        px, py, pw, ph = plane_bbox
        cv2.rectangle(annotated, (px, py), (px + pw, py + ph), (0, 0, 255), 3)
        cv2.putText(
            annotated,
            "plane",
            (px, max(15, py - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
        )

    for i, poly in enumerate(polygons):
        points = np.array(poly, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(
            annotated, [points], isClosed=True, color=(0, 255, 0), thickness=2
        )

        text = texts[i] if i < len(texts) else ""
        det_score = det_scores[i] if i < len(det_scores) else 0.0
        rec_score = rec_scores[i] if i < len(rec_scores) else 0.0

        label = f"{text} | d:{det_score:.2f} r:{rec_score:.2f}"
        lx = points[0][0][0]
        ly = points[0][0][1] - 10
        cv2.putText(
            annotated, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2
        )

    return annotated


def save_annotated(image: np.ndarray, output_path: str) -> str:
    cv2.imwrite(output_path, image)
    return output_path
