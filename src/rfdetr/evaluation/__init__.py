# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Framework-agnostic evaluation utilities for RF-DETR."""

from rfdetr.evaluation.confusion_matrix import (
    compute_batch_confusion_matrix,
    normalize_confusion_matrix,
    print_confusion_matrix_table,
    render_confusion_matrix_text,
    resolve_confusion_matrix_classes,
    save_confusion_matrix_csv,
    save_confusion_matrix_json,
    save_confusion_matrix_plot,
    validate_confusion_matrix_thresholds,
)
from rfdetr.evaluation.keypoint_oks import (
    DEFAULT_KEYPOINT_MAX_DETS,
    MetricKeypointOKS,
    OKSKey,
)

__all__ = [
    "DEFAULT_KEYPOINT_MAX_DETS",
    "OKSKey",
    "MetricKeypointOKS",
    "compute_batch_confusion_matrix",
    "normalize_confusion_matrix",
    "print_confusion_matrix_table",
    "render_confusion_matrix_text",
    "resolve_confusion_matrix_classes",
    "save_confusion_matrix_csv",
    "save_confusion_matrix_json",
    "save_confusion_matrix_plot",
    "validate_confusion_matrix_thresholds",
]
