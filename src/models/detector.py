from paddleocr import TextDetection

from src.config import DetectorConfig


class TextDetector:
    def __init__(self, config: DetectorConfig | None = None) -> None:
        self._config = config or DetectorConfig()
        self._model = TextDetection(
            model_name=self._config.model_name,
            limit_side_len=self._config.limit_side_len,
            limit_type=self._config.limit_type,
            thresh=self._config.thresh,
            box_thresh=self._config.box_thresh,
            unclip_ratio=self._config.unclip_ratio,
            enable_mkldnn=self._config.enable_mkldnn,
        )

    def predict(self, image_path: str) -> tuple[list, list]:
        result = self._model.predict(image_path)
        return result[0]["dt_polys"], result[0]["dt_scores"]
