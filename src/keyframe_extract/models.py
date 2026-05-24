from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FrameSample:
    frame_index: int
    timestamp_sec: float
    image_bgr: np.ndarray


@dataclass(frozen=True)
class ScoredFrame:
    frame_index: int
    timestamp_sec: float
    image_bgr: np.ndarray
    embedding: np.ndarray
    semantic_score: float
    quality_score: float

    @property
    def score(self) -> float:
        return self.semantic_score + self.quality_score
