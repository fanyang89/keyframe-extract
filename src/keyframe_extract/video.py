from __future__ import annotations

from pathlib import Path

import cv2

from keyframe_extract.models import FrameSample


def sample_video(video_path: Path, sample_interval: float) -> list[FrameSample]:
    if sample_interval <= 0:
        raise ValueError("sample_interval must be greater than 0")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration_sec = frame_count / fps if fps > 0 and frame_count > 0 else 0.0

        samples: list[FrameSample] = []
        timestamp = 0.0
        while True:
            if duration_sec > 0 and timestamp > duration_sec:
                break

            cap.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            frame_index = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
            samples.append(
                FrameSample(
                    frame_index=max(frame_index, 0),
                    timestamp_sec=timestamp,
                    image_bgr=frame,
                )
            )
            timestamp += sample_interval

        if not samples:
            raise ValueError(f"No frames could be sampled from video: {video_path}")
        return samples
    finally:
        cap.release()
