# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Optional Albumentations augmentation presets for RF-DETR training.

The default ``augmentation_backend="cpu"`` prefers Albumentations, then Kornia when it is installed and CUDA is
available, then torchvision. When Albumentations is selected, ``aug_config=None`` uses the default ``AUG_CONFIG``.
Set ``augmentation_backend="torchvision"`` to pin the default pipeline for ``aug_config=None`` or ``{}``.
An empty ``aug_config`` disables configured transforms and default flips while keeping the training resize.
A non-empty config on the CPU path uses Albumentations. Install the optional backends with
``pip install 'rfdetr[augment]'``.

Import a preset and pass it as ``aug_config`` to your training call:

```python
from rfdetr.datasets.aug_configs import AUG_CONSERVATIVE, AUG_AGGRESSIVE, AUG_AERIAL, AUG_INDUSTRIAL

model.train(dataset_dir="...", aug_config=AUG_CONSERVATIVE)

# Or the aggressive preset
model.train(dataset_dir="...", aug_config=AUG_AGGRESSIVE)

# Disable flips and Albumentations transforms. Multi-scale training and random cropping remain enabled by default.
# Pass multi_scale=False and scale_jitter=False for one fixed resize.
model.train(dataset_dir="...", aug_config={})

# Fully custom
model.train(dataset_dir="...", aug_config={"HorizontalFlip": {"p": 0.5}})
```

## Available presets

| Preset         | Best for                                         |
| -------------- | ------------------------------------------------ |
| ``AUG_CONSERVATIVE``  | Small datasets (under 500 images)             |
| ``AUG_AGGRESSIVE``    | Large datasets (2000+ images)                 |
| ``AUG_AERIAL``        | Satellite / overhead imagery                  |
| ``AUG_INDUSTRIAL``    | Manufacturing / inspection data               |

## Transform Categories

**Geometric transforms** (automatically transform bounding boxes; this representative list is not exhaustive):
- Flips and square symmetries: HorizontalFlip, TimeReverse, VerticalFlip, D4, SquareSymmetry
- Rotations: Rotate, Affine, ShiftScaleRotate
- Crops: RandomCrop, CenterCrop, RandomResizedCrop
- Perspective: Perspective, ElasticTransform, GridDistortion

**Pixel-level transforms** (preserve bounding boxes):
- Color: ColorJitter, HueSaturationValue, RandomBrightnessContrast, ToGray
- Blur/Noise: GaussianBlur, GaussNoise, Blur
- Enhancement: CLAHE, Sharpen, Equalize

## Best Practices

1. **Start conservative**: Use moderate probabilities (p=0.3-0.5) and small parameter ranges
2. **Geometric caution**: Extreme rotations (>45°) or crops may remove too many boxes
3. **Keypoint safety**: Keypoint pipelines with an empty `keypoint_flip_pairs` list disable
   all horizontal-flip-capable aliases, including `TimeReverse`, `D4`, and `SquareSymmetry`;
   provide left/right pairs to retain them.
4. **Performance**: Fewer transforms = faster training; prioritize transforms that match your domain
5. **Validation**: Monitor validation mAP - excessive augmentation can hurt performance
6. **Domain-specific**: Enable augmentations that reflect real-world variations in your data

## Adding Custom Transforms

For geometric transforms not in GEOMETRIC_TRANSFORMS set, add them in transforms.py:

```python
GEOMETRIC_TRANSFORMS = {
    ...
    "YourCustomTransform",  # Add here
}
```

## Kornia GPU Backend

When ``augmentation_backend="kornia"`` is set in ``TrainConfig`` (or ``"auto"``/``"cpu"`` resolves to it because
Kornia is installed and CUDA is available), augmentations run on the GPU via Kornia instead of CPU Albumentations
or torchvision defaults. Install it with ``pip install 'rfdetr[augment]'``.

**Supported transforms** (all presets):

| Preset key | Kornia equivalent | Notes |
|---|---|---|
| ``HorizontalFlip`` | ``K.RandomHorizontalFlip`` | Direct |
| ``VerticalFlip`` | ``K.RandomVerticalFlip`` | Direct |
| ``Rotate`` | ``K.RandomRotation`` | ``limit`` may be scalar or tuple |
| ``Affine`` | ``K.RandomAffine`` / pixel translation | Pixel shifts or fractional translation; see below |
| ``ColorJitter`` | ``K.ColorJitter`` | Albumentations default ranges; non-RGB inputs skip default saturation and hue |
| ``ToGray`` | ``K.RandomGrayscale`` | Grayscale, 3 channels; only ``p`` honored, method/num_output_channels ignored |
| ``RandomBrightnessContrast`` | ``K.ColorJiggle`` | Pair endpoints are deltas. Brightness clips after sampling. |
| ``GaussianBlur`` | ``K.RandomGaussianBlur`` | ``sigma_limit`` wins; auto kernel sizing follows Albumentations 2.x |
| ``GaussNoise`` | ``K.RandomGaussianNoise`` | Per-image ranges; unclipped output; ignores ``noise_scale_factor`` |
| ``Blur`` | ``K.RandomBoxBlur`` | Box blur; ``blur_limit`` rounded up to odd, pair collapses to its upper bound |
| ``Sharpen`` | ``K.RandomSharpness`` | ``sharpness = 1 + 13 * alpha``; ``lightness``/``method`` ignored |
| ``Equalize`` | ``K.RandomEqualize`` | Only ``p`` honored; ``mode``/``by_channels``/``mask`` ignored |
| ``CLAHE`` | ``K.RandomClahe`` | Scalar ``clip_limit=v`` -> ``(1, v)``; pairs and ``tile_grid_size`` pass through |
| ``Perspective`` | ``K.RandomPerspective`` | Approximate; see the note below. ``keep_size=False`` raises |
| ``ShiftScaleRotate`` | ``K.RandomAffine`` | Limits are deltas, not absolute ranges; see the note below |

For ``Perspective``, Albumentations samples each
corner offset from ``abs(N(0, scale))``, Kornia samples uniformly from ``distortion_scale``, so the two
produce different distortion distributions for the same config. The upper bound of ``scale`` is used as
``distortion_scale`` and a scalar ``scale`` is read as ``(0, scale)``; the divergence is logged for every
config, not only for a range. ``keep_size=False`` raises rather than silently resizing, and
``fit_output``, ``interpolation``,
``mask_interpolation``, ``border_mode``, ``fill`` and ``fill_mask`` are ignored. Use the Albumentations
backend when the exact Albumentations semantics matter.

``ShiftScaleRotate`` maps onto the same ``K.RandomAffine`` as ``Affine``, which is what makes it safe here:
it preserves the output resolution, so the padding-mask constraint that keeps the crops unsupported does not
apply. Its limits are deltas rather than absolute ranges, so they are converted rather than forwarded.
``scale_limit`` is biased by 1 in Albumentations, meaning it samples from ``(1 + low, 1 + high)``, so the
default ``(-0.1, 0.1)`` is a scale between ``0.9`` and ``1.1``; that pivot is applied here. All three limits
also read a scalar ``v`` as the symmetric ``(-v, v)``. ``shift_limit_x`` and ``shift_limit_y`` map onto
Kornia's per-axis ``translate``; ``None`` uses the shared ``shift_limit``. Kornia can sample only symmetric shift
ranges, so an asymmetric Albumentations pair such as ``(0.1, 0.2)`` becomes ``(-0.2, 0.2)`` and emits a warning.
Use the Albumentations backend when that distribution must be preserved. ``interpolation``, ``border_mode``,
``mask_interpolation``, ``fill``, ``fill_mask`` and ``rotate_method`` have no equivalent and are ignored with a warning.
Note that
Albumentations itself deprecates ``ShiftScaleRotate`` in favour of ``Affine``, which this backend already
supports; new configs should prefer ``Affine``. Kornia also warns about these ignored options for ``Rotate`` and for
``Affine`` when ``translate_px`` is unset.

``Affine(translate_px=...)`` accepts fixed offsets, inclusive ``(min, max)`` pairs, and per-axis ``x``/``y``
mappings on Kornia; an offset may be any integer or an integral float such as ``4.0``. It applies whole-pixel
shifts to images, boxes, instance masks and padding masks together. Options that cannot change a whole-pixel
shift are accepted and have no effect: ``interpolation`` and ``mask_interpolation`` codes 0-4, ``keep_ratio``,
``balanced_scale``, ``rotate_method``, a unit ``scale`` or zero ``shear``, and ``fill``/``fill_mask`` with a
replicate border. Pipeline construction raises for nonzero rotation or shear, nonunit scale (a per-axis
``scale``/``shear`` mapping's missing axis counts as ``1``, as on Albumentations, so ``shear={"x": 0}`` raises),
``fit_output=True``, interpolation codes outside 0-4, border modes other than constant or replicate, a nonzero
``fill``/``fill_mask`` with a constant border, the deprecated Albumentations 1.x aliases ``cval``, ``cval_mask``
and ``mode`` (use ``fill``, ``fill_mask`` and ``border_mode``), and boolean, fractional, reversed or
out-of-64-bit-range offsets. Use Albumentations for those combinations.
The existing ``translate_percent`` mapping uses a size fraction; a scalar becomes a signed Kornia range instead
of Albumentations' fixed positive shift and emits a warning. A scalar ``scale`` becomes ``(v, v)``.
Use ``translate_percent={"x": (-0.1, 0.1), "y": (-0.2, 0.2)}`` for per-axis translation or
``scale={"x": (0.9, 1.1), "y": (0.8, 1.2)}`` for per-axis scaling. A missing axis is left unchanged.
With ``keep_ratio=True``, the resulting x and y scale ranges must match. Kornia widens asymmetric mapped
translation ranges around zero and warns. It can retain fractional pixel offsets, while Albumentations
truncates percentage shifts to integer pixels.

Not yet supported on Kornia: ``HueSaturationValue`` (Albumentations shifts hue/saturation/value additively,
Kornia's ``ColorJiggle`` scales them multiplicatively, so there is no faithful mapping), and the geometric
group ``RandomCrop``, ``CenterCrop``, ``RandomResizedCrop``,
``ElasticTransform`` and ``GridDistortion``, whose CPU behavior is not faithfully mapped by the current
Kornia pipeline. These still work on the Albumentations backend.

The GPU augmentation path transports the padded-batch mask with every geometric transform. Segmentation models also
carry instance-mask channels in the same synchronized mask tensor.
"""

# ---------------------------------------------------------------------------
# Default configuration (backward-compatible baseline)
# ---------------------------------------------------------------------------

AUG_CONFIG = {
    "HorizontalFlip": {"p": 0.5},
    # "VerticalFlip": {"p": 0.5},
    # "Rotate": {"limit": 15, "p": 0.5},  # Better keep small angles
}

# ---------------------------------------------------------------------------
# Named presets — import and pass directly as aug_config=<preset>
# ---------------------------------------------------------------------------

#: Minimal augmentations — safe for small datasets (under 500 images).
AUG_CONSERVATIVE = {
    "HorizontalFlip": {"p": 0.5},
    "RandomBrightnessContrast": {
        "brightness_limit": 0.1,
        "contrast_limit": 0.1,
        "p": 0.3,
    },
}

#: Aggressive augmentations — for larger datasets (2000+ images).
AUG_AGGRESSIVE = {
    "HorizontalFlip": {"p": 0.5},
    "VerticalFlip": {"p": 0.5},
    "Rotate": {"limit": 45, "p": 0.5},
    "Affine": {
        "scale": (0.8, 1.2),
        "translate_percent": (-0.1, 0.1),
        "rotate": (-15, 15),
        "shear": (-5, 5),
        "p": 0.5,
    },
    "ColorJitter": {
        "brightness": 0.2,
        "contrast": 0.2,
        "saturation": 0.2,
        "hue": 0.1,
        "p": 0.5,
    },
}

#: Optimised for aerial / satellite imagery (overhead views, 90° rotations).
AUG_AERIAL = {
    "HorizontalFlip": {"p": 0.5},
    "VerticalFlip": {"p": 0.5},
    "Rotate": {"limit": (90, 90), "p": 0.5},
    "RandomBrightnessContrast": {
        "brightness_limit": 0.15,
        "contrast_limit": 0.15,
        "p": 0.4,
    },
}

#: Optimised for industrial / manufacturing data (lighting & sensor noise).
AUG_INDUSTRIAL = {
    "HorizontalFlip": {"p": 0.3},
    "RandomBrightnessContrast": {
        "brightness_limit": 0.2,
        "contrast_limit": 0.2,
        "p": 0.5,
    },
    "GaussianBlur": {"blur_limit": 3, "p": 0.3},
    "GaussNoise": {"std_range": (0.01, 0.05), "p": 0.3},
}
