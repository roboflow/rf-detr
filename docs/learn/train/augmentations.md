---
description: Configure RF-DETR training augmentations with Albumentations, Kornia or torchvision.
---

# Augmentations

By default, RF-DETR prefers Albumentations for training. If Albumentations is missing, RF-DETR uses Kornia when installed with CUDA available and torchvision otherwise. Validation, prediction and export preprocessing use torchvision.

RF-DETR also supports advanced custom data augmentations via optional [Albumentations](https://albumentations.ai/), with automatic bounding box and mask handling for geometric transforms. Albumentations 1.4.24+ and 2.x are supported.

## Augmentation Backend Values

`augmentation_backend` (on `model.train()`/`TrainConfig`) selects which pipeline runs the augmentation stack:

| Value              | Behavior                                                                                                                    |
| ------------------ | --------------------------------------------------------------------------------------------------------------------------- |
| `"cpu"` (default)  | Tries Albumentations, then Kornia on CUDA, then torchvision. With Albumentations, omitting `aug_config` loads `AUG_CONFIG`. |
| `"auto"`           | Prefers Kornia on CUDA, then Albumentations, then torchvision.                                                              |
| `"torchvision"`    | Pins the default stack to torchvision. A non-empty `aug_config` still uses Albumentations and requires `rfdetr[augment]`.   |
| `"albumentations"` | Forces the CPU Albumentations pipeline; requires `rfdetr[augment]`.                                                         |
| `"kornia"`         | Forces the GPU Kornia pipeline; requires `rfdetr[augment]`.                                                                 |

`"cpu"`/`"auto"` resolution is late (checked at dataset-build time, not when `TrainConfig` is constructed), so a saved config stays portable across environments with different optional packages installed. The legacy strings are still accepted as aliases:

- `"tv"` for `"torchvision"`.
- `"albu"` for `"albumentations"`.
- `"gpu"` for `"kornia"`.

## Quick Start

Install the optional augmentation extra before using custom `aug_config` dictionaries or built-in Albumentations presets:

```bash
pip install "rfdetr[train,augment]"
```

Then pass `aug_config` to your training call. Import one of the built-in presets:

```python
from rfdetr import RFDETRSmall
from rfdetr.datasets.aug_configs import AUG_CONSERVATIVE, AUG_AGGRESSIVE, AUG_AERIAL, AUG_INDUSTRIAL

model = RFDETRSmall()
model.train(dataset_dir="path/to/dataset", epochs=100, aug_config=AUG_CONSERVATIVE)
```

Or pass a custom dict directly — keys are Albumentations transform names:

```python
model.train(
    dataset_dir="path/to/dataset",
    epochs=100,
    aug_config={
        "HorizontalFlip": {"p": 0.5},
        "Rotate": {"limit": 15, "p": 0.3},
        "GaussianBlur": {"p": 0.2},
    },
)
```

Pass `aug_config={}` to disable the augmentation stack, including the default horizontal flip (50% probability). Resizing and normalization still run, and resizing uses torchvision even with `augmentation_backend="albumentations"`.

The resize → crop → resize branch runs independently of `aug_config`. Set `scale_jitter=False` to remove this random crop. Geometric transforms in `aug_config` can still clip boxes near image borders.

## Built-in Presets

| Preset             | Best for                          |
| ------------------ | --------------------------------- |
| `AUG_CONSERVATIVE` | Small datasets (under 500 images) |
| `AUG_AGGRESSIVE`   | Large datasets (2000+ images)     |
| `AUG_AERIAL`       | Satellite / overhead imagery      |
| `AUG_INDUSTRIAL`   | Manufacturing / inspection data   |

For `num_channels=4`, avoid `HueSaturationValue` and `ToGray`. Albumentations also rejects four-channel `ColorJitter`. On the Kornia backend, a custom `ColorJitter` configuration can adjust brightness and contrast when saturation and hue are omitted or set to `0`. Avoid `AUG_AGGRESSIVE` on four-channel inputs because it explicitly enables both RGB-only factors.

All presets are Albumentations config dicts and require `rfdetr[augment]`. They are plain dicts, so you can inspect or extend them before passing:

```python
from rfdetr.datasets.aug_configs import AUG_AGGRESSIVE

my_config = {**AUG_AGGRESSIVE, "VerticalFlip": {"p": 0.1}}
model.train(dataset_dir="...", aug_config=my_config)
```

### Recommendations by Dataset Size

| Dataset Size     | Recommended preset                                              |
| ---------------- | --------------------------------------------------------------- |
| Under 500 images | `AUG_CONSERVATIVE` — flip + mild brightness/contrast            |
| 500–2000 images  | Default or `AUG_CONSERVATIVE` with a few extra transforms added |
| 2000+ images     | `AUG_AGGRESSIVE` — rotations, affine, color jitter              |

## Nested Transforms

RF-DETR supports `OneOf`, `SomeOf`, and `Sequential` container transforms from Albumentations. The most common pattern is `OneOf`, which randomly picks one transform from a group:

```python
aug_config = {
    "HorizontalFlip": {"p": 0.5},
    "OneOf": {
        "transforms": [
            {"Rotate": {"limit": 45, "p": 1.0}},
            {"Affine": {"scale": (0.8, 1.2), "p": 1.0}},
        ],
    },
    "GaussianBlur": {"p": 0.2},
}
```

A container has `p` at two levels:

- A child's `p` depends on the container. In `OneOf` it is the child's relative selection weight. In `Sequential` it is the probability that the child applies. `SomeOf` depends on the installed Albumentations version: 2.0.8 picks `n` children uniformly and each picked child then applies with its own `p`, while 1.4.24 uses `p` as the selection weight and always applies the picked children.
- The container-level `p` controls whether the whole container is applied; for `OneOf` and `Sequential`, RF-DETR defaults an omitted value to `1.0` for backward compatibility (`SomeOf` already defaults to `1.0`), while explicit values follow standard Albumentations semantics.

`model.train()` requires a dictionary for `aug_config`. To repeat a transform in order, put the list under `Sequential` as its `transforms` value. Only the lower-level `AlbumentationsWrapper.from_config()` accepts a top-level list.

Bounding boxes are updated automatically when a container holds any geometric transform — no extra configuration needed.

## Geometric vs. Pixel-Level Transforms

- **Geometric transforms** (flips, rotations, crops, affine, perspective): RF-DETR automatically handles bounding boxes.
- **Pixel-level transforms** (blur, noise, color): coordinates are preserved unchanged.

You don't need to handle this distinction — it's automatic based on the transform name.

## Best Practices

!!! tip "Start Conservative"

    Begin with simple augmentations (horizontal flip, small brightness changes) and gradually add more as needed.

!!! warning "Geometric Transforms"

    Be careful with aggressive rotations and crops on datasets where object orientation matters (e.g., text detection, oriented objects).

- **Default path:** To use torchvision regardless of installed packages, set `augmentation_backend="torchvision"` and omit `aug_config`.

- **Custom CPU path:** Non-empty `aug_config` dictionaries use Albumentations and require `rfdetr[augment]`.

- **GPU path:** `augmentation_backend="kornia"` uses Kornia and requires `rfdetr[augment]`.

- **`GaussNoise` on Kornia:** each image samples its noise strength from `std_range`. `noise_scale_factor` has no Kornia equivalent: a value other than `1` is ignored with a warning.

- **Changed Kornia settings in 1.14.1:** These settings follow Albumentations more closely than in 1.14.0, so an unchanged config can train differently.

    - `RandomBrightnessContrast`: a `brightness_limit` or `contrast_limit` pair is a pair of deltas around zero. Write `(-0.2, 0.2)`, not `(0.8, 1.2)`. Scalar limits behave as before.
    - `Sharpen`: the sharpness factor is `1 + 13 * alpha`. Divide an `alpha` tuned on 1.14.0 by 13. If you left `alpha` out, set `(0.2 / 13, 0.5 / 13)`. `lightness` and `method` are ignored.
    - `ColorJitter`: a factor you leave out uses the Albumentations default range. Set it to `0` to turn it off. Non-RGB inputs skip the default saturation and hue.
    - `GaussianBlur`: `sigma_limit` is applied; 1.14.0 ignored it. Remove it to keep the old blur.
    - `Affine`: `translate_percent` and `scale` accept per-axis `x`/`y` mappings.

- **Pixel translation on Kornia:** `{"Affine": {"translate_px": {"x": (-4, 4), "y": (-4, 4)}, "p": 1.0}}` shifts images, boxes and masks by whole pixels; an offset may be an integer or an integral float such as `4.0`. This form supports pure translation with constant-zero or replicate borders. Options that cannot change a whole-pixel shift are accepted and have no effect: `interpolation` and `mask_interpolation` codes 0-4, `keep_ratio`, `balanced_scale`, `rotate_method`, a unit `scale` or zero `shear`, and `fill`/`fill_mask` with a replicate border. Building a batch pipeline with `build_kornia_pipeline` raises for:

    - nonzero rotation or shear.
    - nonunit scale (a missing axis in a per-axis `scale`/`shear` mapping counts as `1`, as on Albumentations, so `shear={"x": 0}` raises).
    - `fit_output=True`.
    - interpolation codes outside 0-4.
    - border modes other than constant or replicate.
    - a nonzero `fill`/`fill_mask` with a constant border.
    - the deprecated Albumentations 1.x aliases `cval`, `cval_mask` and `mode` (use `fill`, `fill_mask` and `border_mode`).
    - boolean or fractional offsets, reversed ranges and offsets outside `-2**63 <= offset < 2**63 - 1`.

    Use the Albumentations backend for those combinations. Training with `model.train()` runs a `translate_px` entry on the CPU before the resize and also accepts `rotate`, `scale` and `shear` with it; `rotate` in a Kornia `Affine` turns the same way as on the Albumentations backend, and a single number is a fixed angle, not a range.

- **Padded batches on Kornia:** Either `square_resize_div_64=False` or `multi_scale="per-sample"` collates images of different sizes into a padded canvas. The GPU path normalizes targets by that canvas, which is wrong for smaller images, so setup raises `ValueError`. Use `square_resize_div_64=True` with `multi_scale="per-batch"` or `"off"`, or `augmentation_backend="torchvision"` or `"albumentations"`.

- **CPU-bound custom configs:** More transforms means slower data loading

- **Use `num_workers`:** Parallelize augmentation across data loader workers

- **Monitor training mAP vs validation mAP:** With strong augmentations it's normal for training mAP to be lower — validation uses original images while training uses augmented (harder) ones

## Troubleshooting

**Kornia rejects a transform such as `RandomCrop`**: Some transforms are available in Albumentations but not Kornia. Pass `augmentation_backend="albumentations"` to `model.train()` to keep that transform, even when CUDA is available. Install the optional dependencies with `pip install 'rfdetr[augment]'` if needed.

**Training is slow** — reduce the number of transforms or increase `num_workers`.

**Boxes disappear after augmentation** — aggressive rotations or crops can push boxes outside the image boundary. Reduce rotation angles or avoid large crops.

**Model not improving** — augmentations may be too aggressive. Start with `AUG_CONSERVATIVE` and add transforms gradually. Try removing geometric transforms first to isolate the cause.

**Validation mAP is much higher than training mAP** — this is expected with strong augmentations and not a bug. See the monitoring tip above.

**Upgrading albumentations to 2.x with existing `RandomSizedCrop` configs?** RF-DETR automatically adapts `height`/`width` kwargs to the `size=(height, width)` format required by albumentations 2.x. No config changes needed.

## Advanced: Custom Transforms

Choose transforms that support your image channel count. RF-DETR looks up each transform by name on the `albumentations` module. Expose a custom class there before training (for example, `albumentations.YourCustomTransform = YourCustomTransform`), or the default loader logs a warning and skips it. For geometric transforms, also add the class name to `GEOMETRIC_TRANSFORMS` in `rfdetr/datasets/transforms.py` so boxes are updated automatically:

```python
GEOMETRIC_TRANSFORMS = {
    ...,
    "YourCustomTransform",
}
```

Then use it like any other transform:

```python
model.train(
    dataset_dir="...",
    aug_config={
        "HorizontalFlip": {"p": 0.5},
        "YourCustomTransform": {"param": 1, "p": 0.3},
    },
)
```

### Keep the channel count

Each top-level entry of `aug_config` must return an image with as many channels as it received, or training raises a `ValueError` that names the transform. For example, `ToGray` with `num_output_channels=1` followed by `ToRGB` fails as two separate entries. Put both inside one `Sequential` entry, so that only its final output is checked:

```python
aug_config = {
    "Sequential": {
        "transforms": [
            {"ToGray": {"num_output_channels": 1, "p": 1.0}},
            {"ToRGB": {"p": 1.0}},
        ],
        "p": 0.1,
    },
}
```

## Reference

- [Albumentations docs](https://albumentations.ai/docs/)
- [All available transforms](https://albumentations.ai/docs/api_reference/augmentations/)

## Next Steps

- [Monitor training with TensorBoard](loggers.md#tensorboard)
- [Use early stopping](advanced.md#early-stopping) to prevent overfitting
- [Export your trained model](../../exports/index.md) for deployment
