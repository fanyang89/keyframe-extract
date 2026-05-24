from __future__ import annotations

import cv2
import numpy as np


def quality_score(image_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    brightness = float(gray.mean() / 255.0)
    brightness_score = max(0.0, 1.0 - abs(brightness - 0.5) / 0.5)

    contrast_score = min(float(gray.std() / 64.0), 1.0)

    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    sharpness_score = min(laplacian_var / 500.0, 1.0)

    return float(0.35 * brightness_score + 0.25 * contrast_score + 0.40 * sharpness_score)
