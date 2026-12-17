---
description: RF-DETR dataset format guide for COCO JSON and YOLO. Auto-detection, directory structure, annotation schemas, and format conversion.
---

# Dataset Formats

RF-DETR supports training on datasets in two popular formats: **COCO** and **YOLO**. The format is automatically detected based on your dataset's directory structure—simply pass your dataset directory to the `train()` method.

## Automatic Format Detection

When you call `model.train(dataset_dir=<path>)`, RF-DETR checks the following:

1. **COCO format**: Looks for `train/_annotations.coco.json`
2. **YOLO format**: Looks for `data.yaml` (or `data.yml`) and a training image directory resolved from its split paths or the `train/images/` fallback

COCO takes precedence when both formats are present. If neither format is detected, an error is raised with instructions on what's expected.

!!! tip "Roboflow Export"

    [Roboflow](https://roboflow.com/annotate) can export datasets in both COCO and YOLO formats. When downloading from Roboflow, select the appropriate format based on your preference.

!!! note "Photo orientation"

    Phones and many cameras store a photo's pixels in sensor order and record how the camera was held in an EXIF orientation tag. Image viewers and labeling tools show the photo turned by that tag, so that is where labels are drawn. RF-DETR turns photos upright during training and validation and when you pass a file path or URL to `predict()`. For a PIL image, `predict()` keeps the supplied pixel order, so call `PIL.ImageOps.exif_transpose` first. Like that function, RF-DETR also reads the orientation from two other places: `tiff:Orientation` in the file's XMP metadata, when the EXIF block records none, and a PNG's `Raw profile type exif` text chunk, when the file has no EXIF block. OpenCV's `imread` reads only the EXIF block and shows such a file as stored, so check how your labeling tool shows one before training on it. In a PNG, metadata stored after the pixel data counts only as an `eXIf` chunk: an XMP packet or `Raw profile type exif` chunk placed there is ignored, and an orientation found before the pixel data wins over a different one in a later `eXIf` chunk, unlike `PIL.ImageOps.exif_transpose`. Files with no orientation in any of these places are read as stored. If your labels were drawn on the stored (unturned) pixels instead, remove the orientation from those files before training: the EXIF tag, `tiff:Orientation` from their XMP metadata, or the `Raw profile type exif` chunk.

---

## COCO Format

COCO (Common Objects in Context) format uses JSON files to store annotations in a structured format with images, categories, and annotations.

### Directory Structure

```
dataset/
├── train/
│   ├── _annotations.coco.json
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ... (other image files)
├── valid/
│   ├── _annotations.coco.json
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ... (other image files)
└── test/
    ├── _annotations.coco.json
    ├── image1.jpg
    ├── image2.jpg
    └── ... (other image files)
```

### Annotation File Structure

Each `_annotations.coco.json` file contains:

```json
{
  "info": {
    "description": "Dataset description",
    "version": "1.0"
  },
  "licenses": [],
  "images": [
    {
      "id": 1,
      "file_name": "image1.jpg",
      "width": 640,
      "height": 480
    }
  ],
  "categories": [
    {
      "id": 1,
      "name": "cat",
      "supercategory": "animal"
    },
    {
      "id": 2,
      "name": "dog",
      "supercategory": "animal"
    }
  ],
  "annotations": [
    {
      "id": 1,
      "image_id": 1,
      "category_id": 1,
      "bbox": [
        100,
        150,
        200,
        180
      ],
      "area": 36000,
      "iscrowd": 0
    }
  ]
}
```

#### Key Fields

| Field         | Description                                                           |
| ------------- | --------------------------------------------------------------------- |
| `images`      | List of image metadata including `id`, `file_name`, `width`, `height` |
| `categories`  | List of object categories with `id` and `name`                        |
| `annotations` | List of object annotations linking images to categories               |
| `bbox`        | Bounding box in `[x, y, width, height]` format (top-left corner)      |
| `area`        | Area of the bounding box                                              |
| `iscrowd`     | 0 for individual objects, 1 for crowd regions (see below)             |

Crowd regions (`iscrowd: 1`) are not training targets. In validation and test mAP, a detection on a crowd region of its class is ignored, as in pycocotools; `val/F1` ignores it only when its IoU with the crowd is at least 0.5 — measured against the crowd box for detection models, and against the crowd mask for segmentation models. This applies to loose-file COCO datasets loaded through the `RFDETRDataModule`; WebDataset shards do not score crowd regions (see [WebDataset Shards](#webdataset-shards-sequential-io) below), and neither does a hand-built `Trainer.validate(model, dataloaders=...)` call with no datamodule attached — both fall back to scoring crowd detections as false positives.

### Segmentation Annotations

For training segmentation models, your COCO annotations must include a `segmentation` key with polygon coordinates:

```json
{
  "id": 1,
  "image_id": 1,
  "category_id": 1,
  "bbox": [
    100,
    150,
    200,
    180
  ],
  "area": 36000,
  "iscrowd": 0,
  "segmentation": [
    [
      100,
      150,
      150,
      150,
      200,
      200,
      150,
      250,
      100,
      200
    ]
  ]
}
```

The `segmentation` field contains a list of polygons, where each polygon is a flat list of coordinates: `[x1, y1, x2, y2, x3, y3, ...]`.

---

### Keypoint Annotations

For training the keypoint preview model, use COCO JSON keypoint annotations. Roboflow-style COCO exports are supported when the split files are named `train/_annotations.coco.json` and `valid/_annotations.coco.json`.

Each keypoint annotation must include a bounding box plus COCO keypoint fields:

```json
{
  "id": 1,
  "image_id": 1,
  "category_id": 0,
  "bbox": [
    100,
    150,
    200,
    180
  ],
  "area": 36000,
  "iscrowd": 0,
  "num_keypoints": 17,
  "keypoints": [
    110,
    160,
    2,
    125,
    158,
    2
  ]
}
```

The category should declare the keypoint schema:

```json
{
  "id": 0,
  "name": "person",
  "supercategory": "person",
  "keypoints": [
    "nose",
    "left_eye",
    "right_eye"
  ],
  "skeleton": []
}
```

The `keypoints` array above is shortened for readability. In a valid COCO person-keypoint annotation it contains `17 * 3` values: `x`, `y`, and visibility for each keypoint.

The keypoint preview model is pretrained on COCO person-style keypoints. Its default COCO schema is `[17]`, so keypoint-bearing categories are mapped onto the active keypoint label slot during COCO loading. Legacy checkpoints may still report a background-first `[0, 17]` schema, which RF-DETR accepts for compatibility. Custom keypoint training can also use YOLO pose labels, described below.

---

## YOLO Format

YOLO format uses separate text files for each image's annotations and a `data.yaml` configuration file that defines class names.

### Directory Structure

```
dataset/
├── data.yaml
├── train/
│   ├── images/
│   │   ├── image1.jpg
│   │   ├── image2.jpg
│   │   └── ...
│   └── labels/
│       ├── image1.txt
│       ├── image2.txt
│       └── ...
├── valid/
│   ├── images/
│   │   ├── image1.jpg
│   │   ├── image2.jpg
│   │   └── ...
│   └── labels/
│       ├── image1.txt
│       ├── image2.txt
│       └── ...
└── test/
    ├── images/
    │   ├── image1.jpg
    │   └── ...
    └── labels/
        ├── image1.txt
        └── ...
```

The YAML split paths also support layouts such as `images/train` with `labels/train`, and `images/val` with `labels/val`. An optional `path` sets the base for these paths; relative bases are resolved from the dataset root, and a relative base that is not a directory under the root is ignored in favour of the root itself, so a stock Ultralytics file whose `path` repeats the dataset directory name works unchanged. YAML paths must resolve within the dataset root. Without usable YAML split paths, RF-DETR falls back to `train/images` and `valid/images` (or `val/images`), with matching `labels` directories. Class discovery requires both training and validation directories; the test split is optional.

### data.yaml Configuration

The `data.yaml` file at the root of your dataset directory defines the class names:

```yaml
names:
  - cat
  - dog
  - bird

nc: 3

train: train/images
val: valid/images
test: test/images
```

| Field                  | Description                                                          |
| ---------------------- | -------------------------------------------------------------------- |
| `names`                | List of class names (0-indexed)                                      |
| `nc`                   | Number of classes                                                    |
| `train`, `val`, `test` | Paths to image directories (relative to `path`, or the dataset root) |
| `path`                 | Optional base directory for split paths                              |

!!! note "Alternative format"

    Some YOLO datasets use a dictionary format for names:

    ```yaml
    names:
      0: cat
      1: dog
      2: bird
    ```

    Both formats are supported. Dictionary keys may be integers or quoted numeric strings (for example, `"0"`). Declare `names` once in the mapping that supplies the class list. Repeating a class key in that class map or one of its merge sources (for example, `0: cat` followed by `0: dog` in the same mapping) raises `ValueError`. A YAML merge followed by an explicit override is allowed. Class IDs must be unique after numeric conversion and form a contiguous range starting at `0`; names are ordered by numeric ID.

!!! warning "Zero-padded numeric keys in the dictionary format"

    Two-digit zero padding (e.g. `08`) works correctly, but three-digit-or-more zero padding does not: under YAML 1.1, an unquoted key like `010` is parsed as the octal integer 8, colliding with `008`. Quote such keys (`"010"`) or drop the leading-zero padding (`10`) to avoid this.

### Label File Format

Each image has a corresponding `.txt` file in the `labels/` directory with the same base name. Each line in the label file represents one object:

```
<class_id> <x_center> <y_center> <width> <height>
```

**Example** (`image1.txt`):

```
0 0.5 0.4 0.3 0.2
1 0.2 0.6 0.15 0.25
```

#### Coordinate Format

| Field      | Range        | Description                                     |
| ---------- | ------------ | ----------------------------------------------- |
| `class_id` | 0, 1, 2, ... | Zero-indexed class ID from `names` in data.yaml |
| `x_center` | 0.0 - 1.0    | Normalized x-coordinate of bounding box center  |
| `y_center` | 0.0 - 1.0    | Normalized y-coordinate of bounding box center  |
| `width`    | 0.0 - 1.0    | Normalized width of bounding box                |
| `height`   | 0.0 - 1.0    | Normalized height of bounding box               |

All coordinates are normalized relative to image dimensions. For example, if an image is 640×480 pixels and the bounding box center is at (320, 240):

- `x_center` = 320 / 640 = 0.5
- `y_center` = 240 / 480 = 0.5

### Segmentation Labels (YOLO-Seg)

For segmentation, YOLO format extends the label format with polygon coordinates:

```
<class_id> <x1> <y1> <x2> <y2> <x3> <y3> ...
```

**Example** (`image1.txt` with segmentation):

```
0 0.1 0.2 0.3 0.2 0.4 0.5 0.2 0.6 0.1 0.4
```

The coordinates after the class ID represent the polygon vertices in normalized format.

Box and polygon coordinates must be finite numbers. A label file with a `nan` or `inf` coordinate fails dataset loading with an error that names the file and its line number; blank lines count toward that number.

---

### Pose Labels (YOLO Pose)

For keypoint preview training, RF-DETR supports Ultralytics YOLO pose labels in the same directory layout shown above. The `data.yaml` file must declare `kpt_shape`:

```yaml
names:
  0: person

kpt_shape: [17, 3] # [number_of_keypoints, dimensions]; dimensions must be 2 or 3
flip_idx: [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
kpt_names:
  0:
    - nose
    - left_eye
    - right_eye
```

`kpt_names` is optional. When omitted, RF-DETR creates placeholder names such as `keypoint_0`. `flip_idx` is an Ultralytics-style length-`K` permutation used to infer RF-DETR's flat `keypoint_flip_pairs` for horizontal-flip augmentation.

Each pose label row contains a bounding box followed by keypoints:

```text
<class_id> <x_center> <y_center> <width> <height> <px1> <py1> <v1> ... <pxK> <pyK> <vK>
```

For `kpt_shape: [K, 2]`, omit the visibility value:

```text
<class_id> <x_center> <y_center> <width> <height> <px1> <py1> ... <pxK> <pyK>
```

All box and keypoint coordinates are normalized to `[0, 1]`. RF-DETR converts keypoints to COCO-style `(x, y, visibility)` tensors internally. For `[K, 3]`, the visibility values are preserved. For `[K, 2]`, visibility is synthesized: nonzero points are marked visible (`2`) and `(0, 0)` points are marked absent (`0`).

Use the YOLO schema helper when you want to configure a model explicitly:

```python
from pathlib import Path

from rfdetr import RFDETRKeypointPreview
from rfdetr.datasets._keypoint_schema import infer_yolo_keypoint_schema

DATASET_DIR = Path("/path/to/yolo-pose-dataset")
schema = infer_yolo_keypoint_schema(DATASET_DIR / "data.yaml")

model = RFDETRKeypointPreview(
    num_classes=len(schema.class_names),
    num_keypoints_per_class=schema.num_keypoints_per_class,
)

model.train(
    dataset_file="yolo",
    dataset_dir=str(DATASET_DIR),
    class_names=schema.class_names,
    keypoint_oks_sigmas=schema.keypoint_oks_sigmas,
)
```

!!! note "flip_idx and keypoint_flip_pairs"

    `flip_idx` is a permutation, while `keypoint_flip_pairs` is a flat pair list. During `model.train()`, RF-DETR infers the pair list automatically from `flip_idx` when no explicit `keypoint_flip_pairs` is provided.

---

## WebDataset Shards (Sequential I/O)

A COCO-format split stored as loose files costs one `open()` per image per epoch. Raising `num_workers` to keep a GPU fed multiplies that into thousands of concurrent random opens — cheap against a local NVMe disk, expensive against network storage, an object-store mount, or any filesystem whose metadata operations are slow.

`dataset_file="webdataset"` reads the same images from a handful of `.tar` shards instead. Each worker walks its own shards front to back, so an epoch becomes a set of large sequential reads and one `open()` per shard rather than one per image. Augmentation is unchanged: shards decode into the same `(image, target)` pairs the loose-file loader produces, go through the same CPU Albumentations/torchvision pipeline, and reach the GPU through the same `pin_memory` hand-off and Kornia stage.

This is an alternative input path, not a replacement — `coco`, `roboflow` and `yolo` behave exactly as before.

!!! note "It is not a general speed-up"

    Whether packing helps depends on where your input pipeline is actually blocked. Measured on a 32-vCPU machine with an NVMe-attached persistent disk, on COCO 2017, throughput was the same either way — between 0.92x and 1.03x across six configurations. Measurements identified the worker-to-main batch transfer as the ceiling, not decode/augmentation or file access: `iowait` stayed under 1%, and raw reads on the same disk sustained roughly 5.5x the images per second the loader consumed. Packing pays off where per-file access genuinely is the constraint — network filesystems, object-store mounts, directories with millions of small files. What it improves regardless is construction.

### What it does change, everywhere

Building the dataset stops parsing the split's annotation file. `dataset_file="coco"` loads `instances_train2017.json` into a `pycocotools` index before the first batch; the streaming path reads a small JSON listing shards, sample count and categories, and takes each image's annotations from the shard next to its pixels.

On full COCO 2017 that is a median 19.9 s and 2,810 MB of resident memory before the first batch, against 0.012 s and 0.9 MB (three cold runs per arm; the spread is under 0.13 s and RSS is identical to the tenth of a MB). Both are per process, so per rank under DDP.

### Packing a split

Shards are written with the standard library, so packing needs no extra dependency:

```bash
python -m rfdetr.cli.webdataset \
    --image-dir /data/coco/train2017 \
    --annotations /data/coco/annotations/instances_train2017.json \
    --output-dir /data/coco-shards \
    --split train
```

Repeat once per split, into the same `--output-dir`:

```
coco-shards/
├── train-a1b2c3d4-000000.tar   # ~100 MB each, override with --max-shard-mb
├── train-a1b2c3d4-000001.tar
├── ...
├── train-index.json        # shard list, sample count, categories
├── val-5e6f7a8b-000000.tar
└── val-index.json
```

The hex segment in a shard name is a generation token derived from the packed contents. It lets a re-pack write its shards alongside the ones the published index still points at, so the index swap is the only moment the pack changes; because it is derived from the contents rather than random, re-packing unchanged data reproduces the same names instead of churning the directory.

Repacking is an offline operation: stop every reader and other packer for that split before starting. Publication swaps the index after all new shards exist, then removes the old generation. A running dataset retains its old index and can fail with `FileNotFoundError` after that cleanup. Atomic index publication does not make live repacking safe; construct new datasets/loaders after repacking completes.

Image bytes are copied verbatim — no re-encode — so a packed split decodes to exactly the same pixels as the directory it came from. A `.json` member next to each image carries that image's `image_id`, `file_name` and annotation list, segmentation polygons included.

`--category-ids` chooses the label space, and the index records the choice so the loader never has to guess:

| Value             | Labels                                                       | Matches                   |
| ----------------- | ------------------------------------------------------------ | ------------------------- |
| `remap` (default) | contiguous `0..N-1`, unannotated grouping categories dropped | `dataset_file="roboflow"` |
| `raw`             | the source `category_id` values                              | `dataset_file="coco"`     |

### Training from shards

```python
from rfdetr import RFDETRSmall

model = RFDETRSmall()
model.train(
    dataset_dir="/data/coco-shards",
    dataset_file="webdataset",
    epochs=10,
    batch_size=16,
    num_workers=16,
)
```

Install the reader with `pip install "rfdetr[data]"`.

`num_classes` auto-detects from `train-index.json` when not set on the model, the same as the other formats — under `raw`, that is the **highest `id` in `categories`, plus one** (COCO's own ids run 1-90 with gaps for its 80 categories, so `len(categories)` undercounts it — the same `max_obj_id + 1` convention `dataset_file="coco"` uses); under `remap`, it is simply the number of categories left after grouping nodes are dropped. Class *names* are read from the same index, indexed by the same labels the loader emits, so checkpoints and `predict()` label output are unaffected. Pass `num_classes` explicitly to override auto-detection, e.g. to keep a pretrained head's width.

### How an epoch is sized

A streaming dataset has no index to sample from, so the two loaders size an epoch differently:

- **Training** gives every worker the same fixed number of samples, with full batches per worker and full accumulation windows across each rank. For `W = max(1, num_workers)` workers and `A = max(1, grad_accum_steps)`, each worker's count is floored to a multiple of `batch_size × A / gcd(W, A)`. For example, two workers with batch size 4 and accumulation 2 need only 4 samples each: together they supply one complete accumulation window. The epoch length is then exact, which is what the LR schedule needs — it is derived from `trainer.estimated_stepping_batches`. The cost is that a worker holding fewer shards than average repeats some of its own samples inside the epoch.
- **Validation and test** let every worker drain its shards once, so the split is scored exactly once with nothing repeated or dropped. Those loaders report no length, so their progress bar shows no total.

The test stage uses a packed `test` split when the directory has one, and falls back to `val` with a log line when it does not — a shard directory only has a split someone packed deliberately.

Training raises a `ValueError` rather than starting if `world_size × num_workers` exceeds the shard count, because a worker left without a shard would silently shorten every epoch. Pack with a smaller `--max-shard-mb` to get more shards, or lower `num_workers`.

### Pack plenty of shards

Shards are split across workers by count, so an uneven split leaves the worst-served worker short of the samples a fixed epoch asks of it: it repeats some of its own while better-supplied workers leave some unseen. This is measurable. On a 2,000-image, 3-epoch fine-tune at `num_workers=8`, packing into 39 shards — the short worker 18% under the average — scored about 0.011 `mAP@50:95` below the loose-file loader; re-packing the identical split into 290 shards, 0.6% under, matched it. The loader logs a warning when that shortfall passes 5%, measured from each shard's real sample count (shards are cut by byte size, so a count-only estimate can be badly wrong when image sizes vary a lot within a split).

Aim for a shard count that divides `world_size × num_workers`, or simply for many more shards than workers. `--max-shard-mb` is the knob.

### Shuffling

Shard visiting order is shuffled, and samples are shuffled again in a reservoir buffer as they stream. That is a local shuffle, not the global permutation `shuffle=True` gives a map-style loader: two samples in the same shard stay more likely to land in the same epoch region. The loader uses a dedicated generator initialized from the dataset seed on every rank, so rank-local random draws cannot change the shared pre-split shard permutation. Restarted workers receive the next generator seed; persistent workers retain their initial seed and advance a local epoch counter. Augmentation and reservoir seeds remain rank- and worker-specific. All ranks must use the same dataset seed, worker configuration and epoch sequence. This does not guarantee identical sample order across worker configurations or checkpoint-resumed runs.

### Not covered

Keypoint training rejects `dataset_file="webdataset"` with an explicit error. Its label space is inferred from a whole parsed COCO annotation file, which a shard index does not carry — use `coco`, `roboflow` or `yolo` for keypoints. Detection and segmentation splits are supported.

Validation and test metrics on shards do not score crowd regions (`iscrowd: 1`): a detection on one counts as a false positive, where the loose-file `coco` loader ignores it as pycocotools does. Evaluate from the loose-file split when comparing against COCO numbers.

---

## Grayscale and Four-Channel Images

Models take RGB images by default. Set `num_channels` on the model to train on grayscale or four-channel data. The dataset loaders of every format (COCO, YOLO and WebDataset) then decode each image for that channel count.

```python
from rfdetr import RFDETRSmall

model = RFDETRSmall(num_channels=4)
model.train(dataset_dir="<DATASET_PATH>", epochs=50)

# Later: predict or fine-tune from that run.
model = RFDETRSmall(num_channels=4, pretrain_weights="output/checkpoint_best_total.pth")
```

| `num_channels` | Images are loaded as | What the files must contain                                                                    |
| -------------- | -------------------- | ---------------------------------------------------------------------------------------------- |
| `1`            | Grayscale            | An 8-bit image or a supported 16-bit grayscale image. Color images are converted to luminance. |
| `3` (default)  | RGB                  | Any image.                                                                                     |
| `4`            | RGBA                 | A fourth channel in every file, for example a PNG with an alpha channel.                       |

With `num_channels=4` the alpha channel is treated as data, such as depth, infrared or optical flow stored next to RGB. A missing fourth channel stops training. The error identifies the file for loose images or the sample key and shard URL for WebDataset. A transparency colour key counts as a fourth channel only for palette images.

For loose TIFF files, tag data planes `ExtraSamples=2` because the reader un-premultiplies associated alpha (`ExtraSamples=1`). The WebDataset packer accepts only `.jpg`, `.jpeg`, `.png`, `.webp` and `.bmp`, so use PNG with an alpha channel for four-channel shards.

Other channel counts are not supported by the dataset loaders and are refused when the dataset is built. A `num_channels` other than 3 works only with DINOv2 encoders, so the PE-based Plus models Atto, Femto and Pico raise a `ValueError`.

Unsigned 16-bit grayscale images in Pillow modes `I;16`, `I;16L`, and `I;16B`, including 16-bit grayscale PNGs, are reduced to 8 bits by integer division by 257 before grayscale or RGB conversion. Single-channel datasets still reject 32-bit integer (`I`) and floating-point (`F`) images.

An RGB checkpoint initializes the fourth channel from the pretrained RGB filters. A four-channel checkpoint restores the saved filters and requires `num_channels=4`. Training and `predict()` normalize the fourth channel with the red mean and standard deviation.

With `freeze_encoder=True` or `backbone_lora=True`, RF-DETR freezes the patch embedding and warns that its filters will not be trained. The fourth-channel filters keep their RGB-derived or saved values. Without either option, layer-wise decay gives the patch embedding the lowest learning rate, about 2% of `lr_encoder` with the default `lr_vit_layer_decay=0.8` and `lr_component_decay=0.7`.

Color augmentations that need RGB input, such as `HueSaturationValue`, `ColorJitter` and `ToGray`, do not accept four-channel images. Geometric augmentations work. Pixel augmentations that accept any channel count, such as `RandomBrightnessContrast`, change the fourth channel as well. An Albumentations transform that changes the channel count now raises an error instead of silently continuing. `predict()` reads image files and PIL images for the same three channel counts, and a four-channel model refuses an image without a fourth channel there too. Video, camera and screen sources supply RGB frames only, so pass four-channel frames as arrays or tensors.

---

## Converting Between Formats

### YOLO to COCO

You can use the [supervision](https://github.com/roboflow/supervision) library to convert datasets:

```python
import supervision as sv

# Load YOLO dataset
dataset = sv.DetectionDataset.from_yolo(
    images_directory_path="path/to/images",
    annotations_directory_path="path/to/labels",
    data_yaml_path="path/to/data.yaml",
)

# Save as COCO
dataset.as_coco(images_directory_path="output/images", annotations_path="output/annotations.json")
```

### COCO to YOLO

```python
import supervision as sv

# Load COCO dataset
dataset = sv.DetectionDataset.from_coco(
    images_directory_path="path/to/images", annotations_path="path/to/annotations.json"
)

# Save as YOLO
dataset.as_yolo(
    images_directory_path="output/images", annotations_directory_path="output/labels", data_yaml_path="output/data.yaml"
)
```

### Using Roboflow

[Roboflow](https://roboflow.com) provides a web interface to:

1. Upload datasets in any format
2. Annotate new images or edit existing annotations
3. Export in COCO, YOLO, or other formats

This is often the easiest way to convert between formats while also having the option to augment your data.

---

## Which Format Should I Use?

Both formats work equally well with RF-DETR. Choose based on your workflow:

| Consideration                     | COCO                       | YOLO                    |
| --------------------------------- | -------------------------- | ----------------------- |
| **Annotation storage**            | Single JSON file per split | One text file per image |
| **Human readability**             | JSON structure, verbose    | Simple text, compact    |
| **Other framework compatibility** | DETR family, MMDetection   | Ultralytics YOLO        |
| **Segmentation support**          | Full polygon support       | Full polygon support    |
| **Editing annotations**           | Requires JSON parsing      | Simple text editing     |

!!! tip "Recommendation"

    If you're exporting from Roboflow or already have a dataset in one format, simply use that format. RF-DETR handles both identically.

---

## Troubleshooting

### Format Detection Fails

If you see an error like:

```
Could not detect dataset format in /path/to/dataset
```

Check that:

**For COCO format:**

- `train/_annotations.coco.json` exists
- The JSON file is valid

**For YOLO format:**

- `data.yaml` or `data.yml` exists at the root
- `train/images/` directory exists with images

### Empty Annotations

If images have no objects, handle them as follows:

**COCO format:** Include the image in the `images` array but don't add any annotations for it.

**YOLO format:** Create an empty `.txt` file (0 bytes) for the image, or omit the label file entirely.

### Class ID Mismatch

**COCO format:** Category IDs in annotations must match IDs defined in the `categories` array.

**YOLO format:** Class IDs in label files must be valid indices (0 to `nc-1`) based on the `names` list in `data.yaml`.
