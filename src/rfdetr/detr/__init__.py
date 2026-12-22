# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""The :class:`RFDETR` model class.

The code lives in private modules; this package only re-exports it.
"""

from __future__ import annotations

import importlib
from typing import Any

from rfdetr.detr._checkpoint import _VARIANT_EXPORTS
from rfdetr.detr._core import RFDETR
from rfdetr.inference import ModelContext
from rfdetr.inference import _build_model_context as _build_model_context

__all__ = ["RFDETR", "ModelContext", *_VARIANT_EXPORTS]


def __getattr__(name: str) -> Any:
    """Lazily resolve legacy re-exports without creating import-order cycles."""
    if name in _VARIANT_EXPORTS:
        module = importlib.import_module("rfdetr.variants")
        value = getattr(module, name)
        globals()[name] = value
        return value

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Include lazy re-exports in interactive discovery."""
    return sorted(set(globals()) | set(_VARIANT_EXPORTS))
