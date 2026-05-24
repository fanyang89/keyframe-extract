from __future__ import annotations

import logging
from collections.abc import Sequence

import cv2
import numpy as np
from PIL import Image

from keyframe_extract.models import FrameSample, ScoredFrame
from keyframe_extract.quality import quality_score

DEFAULT_PROMPTS = [
    "an exciting short video highlight frame",
    "a visually impressive moment",
    "a frame suitable for a social media thumbnail",
    "a beautiful cinematic shot",
]


def _normalize(matrix: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norm, 1e-12)


class _TransformersAliasPathWarningFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args if isinstance(record.args, tuple) else ()
        if not args:
            return True
        return not (
            record.name == "transformers"
            and isinstance(record.msg, str)
            and record.msg.startswith("Accessing `%s` from `%s`.")
            and args[0] == "__path__"
        )


def _install_transformers_alias_warning_filter() -> None:
    logger = logging.getLogger("transformers")
    if not any(isinstance(item, _TransformersAliasPathWarningFilter) for item in logger.filters):
        logger.addFilter(_TransformersAliasPathWarningFilter())


class ClipFrameScorer:
    def __init__(self, model_name: str, device: str = "auto") -> None:
        import torch

        _install_transformers_alias_warning_filter()
        from transformers import AutoModel, AutoProcessor

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self._torch = torch
        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(device)
        self.model.eval()

    def score(self, frames: Sequence[FrameSample], prompts: Sequence[str]) -> list[ScoredFrame]:
        if not frames:
            return []
        if not prompts:
            prompts = DEFAULT_PROMPTS

        pil_images = [_to_pil(frame.image_bgr) for frame in frames]

        image_inputs = self.processor(images=pil_images, return_tensors="pt").to(self.device)
        text_inputs = self.processor(text=list(prompts), return_tensors="pt", padding=True).to(
            self.device
        )

        with self._torch.no_grad():
            image_features = self.model.get_image_features(**image_inputs)
            text_features = self.model.get_text_features(**text_inputs)

        image_embeddings = _feature_output_to_numpy(image_features)
        text_embeddings = _feature_output_to_numpy(text_features)

        image_embeddings = _normalize(image_embeddings)
        text_embeddings = _normalize(text_embeddings)
        similarities = image_embeddings @ text_embeddings.T
        semantic_scores = similarities.max(axis=1)
        semantic_scores = _minmax(semantic_scores)

        return [
            ScoredFrame(
                frame_index=frame.frame_index,
                timestamp_sec=frame.timestamp_sec,
                image_bgr=frame.image_bgr,
                embedding=image_embeddings[index],
                semantic_score=float(semantic_scores[index]),
                quality_score=quality_score(frame.image_bgr),
            )
            for index, frame in enumerate(frames)
        ]


def _to_pil(image_bgr: np.ndarray) -> Image.Image:
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(image_rgb)


def _feature_output_to_numpy(output: object) -> np.ndarray:
    if hasattr(output, "pooler_output"):
        output = output.pooler_output
    return output.detach().cpu().float().numpy()


def _minmax(values: np.ndarray) -> np.ndarray:
    min_value = float(values.min())
    max_value = float(values.max())
    if max_value - min_value < 1e-12:
        return np.ones_like(values, dtype=np.float32)
    return (values - min_value) / (max_value - min_value)
