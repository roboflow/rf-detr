---
description: RF-DETR inference API reference for RFDETRInference, prediction, class names, runtime constraints, and per-format device values.
---

# Inference API Reference

For a narrative guide with runnable examples, see [Inference](../learn/inference/index.md).

::: rfdetr.inference.RFDETRInference
    options:
      show_source: false
      members:
        - __init__
        - predict
        - class_names
        - runtime_info

## TTAConfig

Test-time augmentation settings for `RFDETRInference.predict(tta=...)`. See [Test-Time Augmentation](../learn/tta.md).

::: rfdetr.TTAConfig
    options:
      show_source: false
      members: false

## Resolution

Input size with named sides for `resolution=` and `shape=`. See [Non-square resolution](../learn/train/training-parameters.md#non-square-resolution).

::: rfdetr.Resolution
    options:
      show_source: false
      members: false
