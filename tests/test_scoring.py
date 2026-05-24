from __future__ import annotations

import logging
from types import SimpleNamespace

import numpy as np

from keyframe_extract.scoring import (
    _feature_output_to_numpy,
    _TransformersAliasPathWarningFilter,
)

TRANSFORMERS_ALIAS_WARNING = (
    "Accessing `%s` from `%s`. Returning `%s` instead. Behavior may be "
    "different and this alias will be removed in future versions."
)


class FakeTensor:
    def __init__(self, values: list[list[float]]) -> None:
        self.values = np.asarray(values, dtype=np.float64)

    def detach(self) -> FakeTensor:
        return self

    def cpu(self) -> FakeTensor:
        return self

    def float(self) -> FakeTensor:
        self.values = self.values.astype(np.float32)
        return self

    def numpy(self) -> np.ndarray:
        return self.values


def test_feature_output_to_numpy_handles_tensor() -> None:
    output = FakeTensor([[1.0, 2.0]])

    result = _feature_output_to_numpy(output)

    assert result.dtype == np.float32
    np.testing.assert_array_equal(result, np.array([[1.0, 2.0]], dtype=np.float32))


def test_feature_output_to_numpy_handles_pooled_model_output() -> None:
    output = SimpleNamespace(pooler_output=FakeTensor([[3.0, 4.0]]))

    result = _feature_output_to_numpy(output)

    assert result.dtype == np.float32
    np.testing.assert_array_equal(result, np.array([[3.0, 4.0]], dtype=np.float32))


def test_transformers_alias_warning_filter_suppresses_path_alias_warnings() -> None:
    record = logging.LogRecord(
        name="transformers",
        level=logging.WARNING,
        pathname=__file__,
        lineno=1,
        msg=TRANSFORMERS_ALIAS_WARNING,
        args=("__path__", ".models.vitpose.image_processing_pil_vitpose", "__path__"),
        exc_info=None,
    )

    assert not _TransformersAliasPathWarningFilter().filter(record)


def test_transformers_alias_warning_filter_keeps_other_transformers_warnings() -> None:
    record = logging.LogRecord(
        name="transformers",
        level=logging.WARNING,
        pathname=__file__,
        lineno=1,
        msg=TRANSFORMERS_ALIAS_WARNING,
        args=("CLIPProcessorFast", ".models.clip.processing_clip", "CLIPProcessor"),
        exc_info=None,
    )

    assert _TransformersAliasPathWarningFilter().filter(record)
