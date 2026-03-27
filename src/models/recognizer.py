import re

import numpy as np
from paddleocr import TextRecognition

from src.config import ALLOWED_CHARS, RecognizerConfig


class TextRecognizer:
    def __init__(self, config: RecognizerConfig | None = None) -> None:
        self._config = config or RecognizerConfig()
        self._model = TextRecognition(
            model_name=self._config.model_name,
            enable_mkldnn=self._config.enable_mkldnn,
        )
        self._filter_pattern = re.compile(f"[^{ALLOWED_CHARS}]")

    def predict(self, crops: list[np.ndarray]) -> list[dict]:
        if not crops:
            return []
        return self._model.predict(crops)

    def filter_text(self, text: str) -> str:
        return self._filter_pattern.sub("", text)

    def is_confident(self, score: float) -> bool:
        return score > self._config.min_confidence
