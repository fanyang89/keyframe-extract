from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from keyframe_extract.models import ScoredFrame


def select_top_frames(
    frames: Sequence[ScoredFrame],
    top_n: int,
    min_gap_sec: float,
    max_similarity: float = 0.92,
) -> list[ScoredFrame]:
    if top_n <= 0:
        raise ValueError("top_n must be greater than 0")
    if min_gap_sec < 0:
        raise ValueError("min_gap_sec must be non-negative")

    ordered = sorted(frames, key=lambda frame: frame.score, reverse=True)
    selected: list[ScoredFrame] = []

    for frame in ordered:
        if len(selected) >= top_n:
            break
        if _too_close_in_time(frame, selected, min_gap_sec):
            continue
        if _too_similar(frame, selected, max_similarity):
            continue
        selected.append(frame)

    if len(selected) < top_n:
        selected_ids = {id(frame) for frame in selected}
        for frame in ordered:
            if len(selected) >= top_n:
                break
            if id(frame) not in selected_ids and not _too_similar(frame, selected, max_similarity):
                selected.append(frame)
                selected_ids.add(id(frame))

    return selected


def _too_close_in_time(
    frame: ScoredFrame, selected: Sequence[ScoredFrame], min_gap_sec: float
) -> bool:
    return any(abs(frame.timestamp_sec - other.timestamp_sec) < min_gap_sec for other in selected)


def _too_similar(
    frame: ScoredFrame, selected: Sequence[ScoredFrame], max_similarity: float
) -> bool:
    return any(
        _cosine_similarity(frame.embedding, other.embedding) >= max_similarity for other in selected
    )


def _cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator <= 1e-12:
        return 0.0
    return float(np.dot(left, right) / denominator)
