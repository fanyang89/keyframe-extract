from __future__ import annotations

import numpy as np

from keyframe_extract.models import ScoredFrame
from keyframe_extract.selection import select_top_frames


def test_select_top_frames_respects_time_gap() -> None:
    frames = [
        _frame(0, 0.0, [1.0, 0.0], semantic=1.0),
        _frame(1, 0.5, [0.0, 1.0], semantic=0.9),
        _frame(2, 2.0, [0.0, 1.0], semantic=0.8),
    ]

    selected = select_top_frames(frames, top_n=2, min_gap_sec=1.0, max_similarity=0.99)

    assert [frame.frame_index for frame in selected] == [0, 2]


def test_select_top_frames_filters_similar_embeddings() -> None:
    frames = [
        _frame(0, 0.0, [1.0, 0.0], semantic=1.0),
        _frame(1, 2.0, [0.99, 0.01], semantic=0.9),
        _frame(2, 4.0, [0.0, 1.0], semantic=0.8),
    ]

    selected = select_top_frames(frames, top_n=2, min_gap_sec=0.0, max_similarity=0.95)

    assert [frame.frame_index for frame in selected] == [0, 2]


def test_select_top_frames_fallback_does_not_compare_numpy_arrays() -> None:
    frames = [
        _frame(0, 0.0, [1.0, 0.0], semantic=1.0),
        _frame(1, 0.5, [0.0, 1.0], semantic=0.9),
    ]

    selected = select_top_frames(frames, top_n=2, min_gap_sec=10.0, max_similarity=0.95)

    assert [frame.frame_index for frame in selected] == [0, 1]


def _frame(
    frame_index: int,
    timestamp_sec: float,
    embedding: list[float],
    semantic: float,
) -> ScoredFrame:
    return ScoredFrame(
        frame_index=frame_index,
        timestamp_sec=timestamp_sec,
        image_bgr=np.zeros((8, 8, 3), dtype=np.uint8),
        embedding=np.asarray(embedding, dtype=np.float32),
        semantic_score=semantic,
        quality_score=0.0,
    )
