# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Framework-agnostic evaluation utilities for RF-DETR."""

from rfdetr.evaluation.fp_fn import (
    ImageFPFNResult,
    match_image_fp_fn,
    validate_fp_fn_thresholds,
)
from rfdetr.evaluation.keypoint_oks import (
    DEFAULT_KEYPOINT_MAX_DETS,
    MetricKeypointOKS,
    OKSKey,
)

__all__ = [
    "DEFAULT_KEYPOINT_MAX_DETS",
    "ImageFPFNResult",
    "OKSKey",
    "MetricKeypointOKS",
    "match_image_fp_fn",
    "validate_fp_fn_thresholds",
]
