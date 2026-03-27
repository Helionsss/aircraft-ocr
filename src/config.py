from dataclasses import dataclass, field


@dataclass(frozen=True)
class DetectorConfig:
    model_name: str = "PP-OCRv5_mobile_det"
    limit_side_len: int = 640
    limit_type: str = "min"
    thresh: float = 0.10
    box_thresh: float = 0.13
    unclip_ratio: float = 1.2
    enable_mkldnn: bool = False


@dataclass(frozen=True)
class RecognizerConfig:
    model_name: str = "en_PP-OCRv5_mobile_rec"
    enable_mkldnn: bool = False
    min_confidence: float = 0.6


@dataclass(frozen=True)
class PlaneDetectionConfig:
    model_path: str = "yolov8n.pt"
    max_side: int = 640
    min_area_ratio: float = 0.02


@dataclass(frozen=True)
class FilterConfig:
    min_area_ratio: float = 0.0005
    min_area_ratio_crop: float = 0.0003

    proportions_enabled: bool = False
    min_wh_ratio: float = 0.25
    max_wh_ratio: float = 4.0
    max_box_area_ratio: float = 0.25
    min_box_height_ratio: float = 0.02

    iou_threshold: float = 0.10
    max_boxes: int = 80

    plane_overlap_threshold: float = 0.2
    plane_min_score: float = 0.30


@dataclass(frozen=True)
class CropConfig:
    plane_padding_ratio: float = 0.04
    box_expand_ratio: float = 0.15


@dataclass(frozen=True)
class PipelineConfig:
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    recognizer: RecognizerConfig = field(default_factory=RecognizerConfig)
    plane_detection: PlaneDetectionConfig = field(default_factory=PlaneDetectionConfig)
    filters: FilterConfig = field(default_factory=FilterConfig)
    crop: CropConfig = field(default_factory=CropConfig)

    plane_first: bool = False
    filter_small: bool = False


ALLOWED_CHARS: str = "a-zA-Z0-9-"
