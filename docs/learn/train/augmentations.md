---
description: Configure RF-DETR training augmentations with torchvision, Albumentations, or Kornia.
---

# Augmentations

RF-DETR uses torchvision preprocessing for validation, prediction, and export. The default training policy (`augmentation_backend="cpu"`) chooses Albumentations when installed, then Kornia when installed and CUDA is available, then torchvision. Pass `augmentation_backend="torchvision"` to pin torchvision. Omitting `aug_config` uses the default training augmentation stack: resize/crop scale jitter plus horizontal flip at 50%. Passing `aug_config={}` disables the horizontal flip while keeping required resizing and normalization.

RF-DETR also supports advanced custom data augmentations via optional [Albumentations](https://albumentations.ai/), with automatic bounding box and mask handling for geometric transforms. Albumentations 1.4.24+ and 2.x are supported.

## Augmentation Backend Values

`augmentation_backend` (on `model.train()`/`TrainConfig`) selects which pipeline runs the augmentation stack:

| Value              | Behavior                                                                                                                  |
| ------------------ | ------------------------------------------------------------------------------------------------------------------------- |
| `"cpu"` (default)  | Prefers installed backends in this order: Albumentations > Kornia (only when CUDA is available) > torchvision.            |
| `"auto"`           | Same priority as `"cpu"`, but prefers GPU-side Kornia first when CUDA is available.                                       |
| `"torchvision"`    | Forces the torchvision-native default pipeline, never auto-upgraded — use to pin behavior regardless of what's installed. |
| `"albumentations"` | Forces the CPU Albumentations pipeline; requires `rfdetr[augment]`.                                                       |
| `"kornia"`         | Forces the GPU Kornia pipeline; requires `rfdetr[augment]`.                                                               |

`"cpu"`/`"auto"` resolution is late (checked at dataset-build time, not when `TrainConfig` is constructed), so a saved config stays portable across environments with different optional packages installed. The legacy strings `"tv"`, `"albu"`, and `"gpu"` are still accepted as aliases for `"torchvision"`, `"albumentations"`, and `"kornia"` respectively.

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

To disable all optional training augmentation including the torchvision default horizontal flip: `aug_config={}`.

`aug_config` controls only the augmentation stack — the torchvision-native default, or the Albumentations/Kornia stack when a non-empty `aug_config` is passed. To also disable the independent resize → crop → resize branch (Option B) in the training resize pipeline — so no spatial clipping occurs and annotations near image borders stay intact — pass `scale_jitter=False` to `model.train()`.

## Built-in Presets

| Preset             | Best for                          |
| ------------------ | --------------------------------- |
| `AUG_CONSERVATIVE` | Small datasets (under 500 images) |
| `AUG_AGGRESSIVE`   | Large datasets (2000+ images)     |
| `AUG_AERIAL`       | Satellite / overhead imagery      |
| `AUG_INDUSTRIAL`   | Manufacturing / inspection data   |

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

Each child's `p` controls its relative selection weight when the container fires. The container-level `p` controls whether the whole container is applied; RF-DETR defaults an omitted value to `1.0` for backward compatibility, while explicit values follow standard Albumentations semantics.

If you need the same transform twice, or want explicit ordering, pass a list instead of a dict:

```python
aug_config = [
    {"HorizontalFlip": {"p": 0.5}},
    {"Rotate": {"limit": 45, "p": 0.3}},
    {"Rotate": {"limit": 5, "p": 0.5}},  # second Rotate — only possible with list format
]
```

Bounding boxes are updated automatically when a container holds any geometric transform — no extra configuration needed.

## Geometric vs. Pixel-Level Transforms

RF-DETR automatically handles bounding boxes for **geometric transforms** (flips, rotations, crops, affine, perspective). **Pixel-level transforms** (blur, noise, color) preserve coordinates unchanged. You don't need to handle this distinction — it's automatic based on the transform name.

## Best Practices

!!! tip "Start Conservative"

    Begin with simple augmentations (horizontal flip, small brightness changes) and gradually add more as needed.

!!! warning "Geometric Transforms"

    Be careful with aggressive rotations and crops on datasets where object orientation matters (e.g., text detection, oriented objects).

- **Default path:** Selects Albumentations, Kornia with CUDA, or torchvision in that order. Use `augmentation_backend="torchvision"` to pin torchvision.
- **Custom CPU path:** Non-empty `aug_config` dictionaries use Albumentations and require `rfdetr[augment]`.
- **GPU path:** `augmentation_backend="kornia"` uses Kornia and requires `rfdetr[augment]`.
- **Pixel translation on Kornia:** `{"Affine": {"translate_px": {"x": (-4, 4), "y": (-4, 4)}, "p": 1.0}}` shifts images, boxes and masks by whole pixels; an offset may be any integer or an integral float such as `4.0`. This form supports pure translation with constant-zero or replicate borders. Options that cannot change a whole-pixel shift are accepted and have no effect: `interpolation` and `mask_interpolation` codes 0-4, `keep_ratio`, `balanced_scale`, `rotate_method`, a unit `scale` or zero `shear`, and `fill`/`fill_mask` with a replicate border. Building a batch pipeline with `build_kornia_pipeline` raises for nonzero rotation or shear, nonunit scale (a missing axis in a per-axis `scale`/`shear` mapping counts as `1`, as on Albumentations, so `shear={"x": 0}` raises), `fit_output=True`, interpolation codes outside 0-4, border modes other than constant or replicate, a nonzero `fill`/`fill_mask` with a constant border, the deprecated Albumentations 1.x aliases `cval`, `cval_mask` and `mode` (use `fill`, `fill_mask` and `border_mode`), and boolean, fractional, reversed or out-of-64-bit-range offsets. Use the Albumentations backend for those combinations. Training with `model.train()` runs a `translate_px` entry on the CPU before the resize and also accepts `rotate`, `scale` and `shear` with it; `rotate` in a Kornia `Affine` turns the opposite way to the Albumentations backend.
- **Padded batches on Kornia:** Either `square_resize_div_64=False` or `multi_scale="per-sample"` collates images of different sizes into a padded canvas. The GPU path normalizes targets by that canvas, which is wrong for smaller images, so setup raises `ValueError`. Use `square_resize_div_64=True` with `multi_scale="per-batch"` or `"off"`, or `augmentation_backend="torchvision"` or `"albumentations"`.
- **CPU-bound custom configs:** More transforms means slower data loading
- **Use `num_workers`:** Parallelize augmentation across data loader workers
- **Monitor training mAP vs validation mAP:** With strong augmentations it's normal for training mAP to be lower — validation uses original images while training uses augmented (harder) ones

## Troubleshooting

**Training is slow** — reduce the number of transforms or increase `num_workers`.

**Boxes disappear after augmentation** — aggressive rotations or crops can push boxes outside the image boundary. Reduce rotation angles or avoid large crops.

**Model not improving** — augmentations may be too aggressive. Start with `AUG_CONSERVATIVE` and add transforms gradually. Try removing geometric transforms first to isolate the cause.

**Validation mAP is much higher than training mAP** — this is expected with strong augmentations and not a bug. See the monitoring tip above.

**Upgrading albumentations to 2.x with existing `RandomSizedCrop` configs?** RF-DETR automatically adapts `height`/`width` kwargs to the `size=(height, width)` format required by albumentations 2.x. No config changes needed.

## Advanced: Custom Transforms

Any Albumentations transform works by name. If your custom transform is geometric, register it in `rfdetr/datasets/transforms.py` so boxes are updated automatically:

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
