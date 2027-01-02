---
description: RF-DETR dataset format guide for COCO JSON and YOLO. Auto-detection, directory structure, annotation schemas, and format conversion.
---

# Dataset Formats

RF-DETR supports training on datasets in two popular formats: **COCO** and **YOLO**. If your dataset uses one of the layouts that RF-DETR detects automatically, you only need to pass its directory to the `train()` method. A COCO dataset with other folder or file names needs [more settings](#native-coco-layout).

## Automatic Format Detection

When you call `model.train(dataset_dir=<path>)`, RF-DETR checks the following:

1. **COCO format**: Looks for `train/_annotations.coco.json`
2. **YOLO format**: Looks for `data.yaml` (or `data.yml`) and a training image directory resolved from its split paths or the `train/images/` fallback

COCO takes precedence when both formats are present. If neither format is detected, an error is raised with instructions on what's expected.

This check runs only with the default `dataset_file="roboflow"`. It does not find datasets in the COCO 2017 layout, so set `dataset_file="coco"` for those. See [Native COCO Layout](#native-coco-layout).

!!! tip "Roboflow Export"

    [Roboflow](https://roboflow.com/annotate) can export datasets in both COCO and YOLO formats. When downloading from Roboflow, select the appropriate format based on your preference.

!!! note "Photo orientation"

    Phones and many cameras store a photo's pixels in sensor order and record how the camera was held in an EXIF orientation tag. Image viewers and labeling tools show the photo turned by that tag, so that is where labels are drawn.

    - RF-DETR turns photos upright during training and validation and when you pass a file path or URL to `predict()`.
    - For a PIL image, `predict()` keeps the supplied pixel order, so call `PIL.ImageOps.exif_transpose` first.

    Like that function, RF-DETR also reads the orientation from two other places:

    - `tiff:Orientation` in the file's XMP metadata, when the EXIF block records none.
    - A PNG's `Raw profile type exif` text chunk, when the file has no EXIF block.

    OpenCV's `imread` reads only the EXIF block and shows such a file as stored, so check how your labeling tool shows one before training on it.

    In a PNG, metadata stored after the pixel data counts only as an `eXIf` chunk: an XMP packet or `Raw profile type exif` chunk placed there is ignored, and an orientation found before the pixel data wins over a different one in a later `eXIf` chunk, unlike `PIL.ImageOps.exif_transpose`. Files with no orientation in any of these places are read as stored.

    If your labels were drawn on the stored (unturned) pixels instead, remove the orientation from those files before training: the EXIF tag, `tiff:Orientation` from their XMP metadata, or the `Raw profile type exif` chunk.

---

## COCO Format

COCO annotation files and YOLO label files may be saved as UTF-8 with a byte order mark, as some Windows tools write them. Training and evaluation read such files from rfdetr 1.14.2.

COCO (Common Objects in Context) format uses JSON files to store annotations in a structured format with images, categories, and annotations.

### Directory Structure

This is the COCO layout that RF-DETR detects automatically:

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

### Native COCO Layout

Set `dataset_file="coco"` for a dataset that keeps images and annotations in separate folders, as COCO 2017 does. RF-DETR never detects this layout by itself, because the default is `dataset_file="roboflow"`. Without other settings, it expects the COCO 2017 names:

```
dataset/
├── train2017/
├── val2017/
└── annotations/
    ├── instances_train2017.json
    └── instances_val2017.json
```

Keypoint models read `annotations/person_keypoints_train2017.json` and `annotations/person_keypoints_val2017.json` instead.

If your folders and files have other names, give RF-DETR their paths. For example, take this dataset:

```
dataset/
├── images/
│   ├── train/
│   └── val/
└── annotations/
    ├── train.json
    └── val.json
```

Set the image folder and the annotation file of each split:

```python
from rfdetr import RFDETRSmall

model = RFDETRSmall()
model.train(
    dataset_dir="dataset",
    dataset_file="coco",
    train_image_dir="images/train",
    train_annotations="annotations/train.json",
    val_image_dir="images/val",
    val_annotations="annotations/val.json",
)
```

- Relative paths start at `dataset_dir`, not at the current folder. Absolute paths and `~` also work.
- A path you leave out keeps its COCO 2017 name. If only your annotation files have other names, set only those two.
- There are no paths for a test split. With `dataset_file="coco"`, RF-DETR evaluates `test` on the validation split.
- These paths work only with `dataset_file="coco"`. Any other value raises an error.
- For keypoint models, give the keypoint annotation files.

Detection and segmentation models use the category IDs in these files as labels, without renumbering them. If you do not set `num_classes`, the highest ID sets the [class count](#class-count-with-dataset_filecoco-or-o365).

### Annotation File Structure

Each annotation file contains:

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

For loose-file COCO datasets, each record's `id` must be unique within its collection (`images`, `annotations`, or `categories`) in a split. Multiple annotations can reference the same image or category. Category remapping can also make two IDs, such as `1` and `"01"`, refer to the same label. If the loader reports a duplicate, correct the ID in the named collection and file, then update any references to the changed record.

Crowd regions (`iscrowd: 1`) are not training targets. In validation and test metrics, crowd overlap is the share of a detection inside a same-class region, measured against the crowd box for box metrics, and against the crowd mask for mask mAP and, on segmentation models, F1. After matching regular ground truths, F1 ignores an unmatched detection when at least 0.5 of its area overlaps a crowd region. mAP applies the same crowd rule at each of its overlap thresholds from 0.5 to 0.95, as in pycocotools.

This applies to loose-file COCO datasets and WebDataset shards loaded through the `RFDETRDataModule`. A hand-built `Trainer.validate(model, dataloaders=...)` call with no datamodule attached scores crowd detections as false positives.

#### Class count with `dataset_file="coco"` or `"o365"`

Native COCO detection and segmentation and native Objects365 detection use raw category IDs as labels. When you do not set `num_classes`, training takes it from the highest category `id` in the train and validation annotations, not from the number of categories. `class_names` is indexed by category ID, with `""` for unused IDs.

- A dataset with IDs 1, 2 and 3 gets 3 classes.
- A dataset with IDs 1, 5 and 900 gets 900.
- Pass `num_classes` to keep another head size, for example `num_classes=90` for the head of a pretrained COCO checkpoint.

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

The YAML split paths also support layouts such as `images/train` with `labels/train`, and `images/val` with `labels/val`. An optional `path` sets the base for these paths; relative bases are resolved from the dataset root, and a relative base that is not a directory under the root is ignored in favour of the root itself, so a stock Ultralytics file whose `path` repeats the dataset directory name works unchanged. YAML paths must resolve within the dataset root.

Without usable YAML split paths, RF-DETR falls back to `train/images` and `valid/images` (or `val/images`), with matching `labels` directories. Class discovery requires both training and validation directories; the test split is optional.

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

    Both formats are supported. Dictionary keys may be integers or quoted numeric strings (for example, `"0"`). Declare `names` once in the mapping that supplies the class list. Repeating a class key in that class map or one of its merge sources (for example, `0: cat` followed by `0: dog` in the same mapping) raises `ValueError`. An explicit class entry can override a YAML merge entry when PyYAML treats the two keys as equal. For example, an explicit integer `0` overrides an inherited integer `0`, while a quoted `"0"` is a distinct YAML key.

    Class IDs must be unique after numeric conversion and form a contiguous range starting at `0`; names are ordered by numeric ID.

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
    - left_ear
    - right_ear
    - left_shoulder
    - right_shoulder
    - left_elbow
    - right_elbow
    - left_wrist
    - right_wrist
    - left_hip
    - right_hip
    - left_knee
    - right_knee
    - left_ankle
    - right_ankle
```

- `kpt_names` is optional. When omitted, RF-DETR creates placeholder names such as `keypoint_0`.
- `flip_idx` is an Ultralytics-style length-`K` permutation used to infer RF-DETR's flat `keypoint_flip_pairs` for horizontal-flip augmentation.

Each pose label row contains a bounding box followed by keypoints:

```text
<class_id> <x_center> <y_center> <width> <height> <px1> <py1> <v1> ... <pxK> <pyK> <vK>
```

For `kpt_shape: [K, 2]`, omit the visibility value:

```text
<class_id> <x_center> <y_center> <width> <height> <px1> <py1> ... <pxK> <pyK>
```

All box and keypoint coordinates are normalized to `[0, 1]`. RF-DETR converts keypoints to COCO-style `(x, y, visibility)` tensors internally. Visibility depends on the `kpt_shape` dimensions:

- `[K, 3]`: the visibility values are preserved.
- `[K, 2]`: visibility is synthesized: nonzero points are marked visible (`2`) and `(0, 0)` points are marked absent (`0`).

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

`dataset_file="webdataset"` reads the same images from `.tar` shards instead. Workers open an archive for a run of consecutive images rather than opening a file per image. The `(image, target)` pairs still go through the same CPU transforms, `pin_memory` hand-off and Kornia stage as loose files.

This is an alternative input path, not a replacement — `coco`, `roboflow` and `yolo` behave exactly as before.

!!! note "It is not a general speed-up"

    Whether packing helps depends on where your input pipeline is actually blocked. Measured on a 32-vCPU machine with an NVMe-attached persistent disk, on COCO 2017, throughput was the same either way — between 0.92x and 1.03x across six configurations. Measurements identified the worker-to-main batch transfer as the ceiling, not decode/augmentation or file access: `iowait` stayed under 1%, and raw reads on the same disk sustained roughly 5.5x the images per second the loader consumed.

    Packing pays off where per-file access genuinely is the constraint — network filesystems, object-store mounts, directories with millions of small files. What it improves regardless is construction.

### What it does change, everywhere

Building the dataset stops parsing the split's annotation file:

- `dataset_file="coco"` loads the training annotation file (`instances_train2017.json` by default) into a `pycocotools` index before the first batch.
- The streaming path reads a small JSON listing shards, sample count and categories, and takes each image's annotations from the shard next to its pixels.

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

!!! warning "Repacking a split"

    Repacking is an offline operation: stop every reader and other packer for that split before starting. Publication swaps the index after all new shards exist, then removes the old generation. The packer finds the old generation through the previous index, so when that index cannot be read or fails the current release's checks, it logs a warning and leaves those shards on disk for you to delete. A running dataset retains its old index and can fail with `FileNotFoundError` after that cleanup. Atomic index publication does not make live repacking safe; construct new datasets/loaders after repacking completes.

Image bytes are copied verbatim — no re-encode — so a packed split decodes to exactly the same pixels as the directory it came from. A `.json` member next to each image carries that image's `image_id`, `file_name` and annotation list, segmentation polygons included.

`--category-ids` chooses the label space, and the index records the choice so the loader never has to guess:

| Value             | Labels                                                       | Matches                   |
| ----------------- | ------------------------------------------------------------ | ------------------------- |
| `remap` (default) | contiguous `0..N-1`, unannotated grouping categories dropped | `dataset_file="roboflow"` |
| `raw`             | the source `category_id` values; negative IDs are refused    | `dataset_file="coco"`     |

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

Install the reader and the training dependencies with `pip install "rfdetr[train,data]"`; `rfdetr[data]` alone has no training loop.

`num_classes` auto-detects from `train-index.json` when not set on the model, the same as the other formats:

- `raw`: that is the **highest `id` in `categories`, plus one** (COCO's own ids run 1-90 with gaps for its 80 categories, so `len(categories)` undercounts it). `dataset_file="coco"` on loose files uses the highest `id` itself, so it sets one class fewer.
- `remap`: it is simply the number of categories left after grouping nodes are dropped.

Class *names* are read from the same index, indexed by the same labels the loader emits, so checkpoints and `predict()` label output are unaffected. Pass `num_classes` explicitly to override auto-detection, e.g. to keep a pretrained head's width.

### How an epoch is sized

**Training.** Each rank gets the same number of full batches. With an index that records per-shard sample counts (`samples_per_shard`), workers read disjoint ranges of images, so two workers can share one training tar without repeating any images. If a rank needs five batches, two workers read three batches and two batches respectively.

Changing `num_workers` does not change how many images or optimizer steps fit in an epoch. An index without those counts is sized differently, see [Existing packs](#existing-packs).

One global optimizer step consumes `world_size × batch_size × grad_accum_steps` images. The loader drops only the remainder that cannot fill that step. For example, 43 images on two ranks with batch size 2 and accumulation 2 give 40 distinct images per epoch: ten batches and five optimizer steps on each rank. Fewer than eight images cannot fill one step with those settings. Reduce the batch size, accumulation or number of ranks in that case.

**Validation and test.** Workers drain their assigned whole shards once per epoch, with no padding or cropping of the split. On the first metric update of a run, the callback also reads the JSON sidecars for that rank’s assigned shards to index crowd regions. This pass does not decode images. Pack at least one evaluation shard per rank.

An uneven distribution can give ranks different numbers of evaluation batches, and a rank that reaches epoch-end synchronization before the busiest one can wait there indefinitely. To reduce the imbalance, re-pack with a smaller `--max-shard-mb` and aim for a shard count that is a multiple of the number of ranks. These loaders report no length, so their progress bar shows no total.

The test stage uses a packed `test` split when the directory has one, and falls back to `val` with a log line when it does not — a shard directory only has a split someone packed deliberately.

### Existing packs

Training uses the `samples_per_shard` counts in the index. Older packs with counts need no conversion, provided their category fields are lists without null, their shard list names each file once and their `annotated_category_ids` holds only integers or integer strings (floats and booleans are rejected). Annotation sidecars are not converted on load: a non-crowd annotation whose `category_id` is a string, such as `"03"`, fails when the image is read, so re-pack that split. New packs also store occasional byte offsets so a worker starting partway through a tar can seek near its first image. Without offsets the worker reads past the prefix before yielding its range.

An index without per-shard counts still uses whole shards for training. That path needs at least one shard per rank and worker, and can repeat images from shorter shards. When the shards do not divide evenly among all rank and worker pairs, the loader measures how many fewer shards than average the smallest worker gets: above 5% it logs a warning, and above 30% it refuses to build the training loader. The worker count also changes the epoch size here, because each worker's quota is rounded down to whole batches on its own. Re-pack that split to use sample ranges.

### Shuffling

For training from a counted index, every rank derives the same shuffled shard order and starting image from the epoch seed. The start moves even for a single archive, so an incomplete optimizer window does not always exclude the same images. Each worker then shuffles its samples in a reservoir buffer. This is a local shuffle, not the global permutation of a map-style loader. Use the same dataset seed, worker configuration and epoch sequence on all ranks. Changing the worker count can change sample order; restarting from a checkpoint does not guarantee the same order.

### Not covered

Keypoint training rejects `dataset_file="webdataset"` with an explicit error. Its label space is inferred from a whole parsed COCO annotation file, which a shard index does not carry — use `coco`, `roboflow` or `yolo` for keypoints. Detection and segmentation splits are supported.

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

An RGB checkpoint initializes the fourth channel from the pretrained RGB filters. A four-channel checkpoint restores the saved filters and requires `num_channels=4`.

Training and `predict()` normalize the fourth channel with the red mean and standard deviation.

Whether those filters train depends on the encoder settings:

- `freeze_encoder=True` or `backbone_lora=True`: RF-DETR freezes the patch embedding and warns that its filters will not be trained. The fourth-channel filters keep their RGB-derived or saved values.
- Without either option, layer-wise decay gives the patch embedding the lowest learning rate, about 2% of `lr_encoder` with the default `lr_vit_layer_decay=0.8` and `lr_component_decay=0.7`.

RGB-only augmentations such as `HueSaturationValue` and `ToGray` require three channels. Albumentations rejects four-channel `ColorJitter`. Kornia supports four-channel `ColorJitter` when saturation and hue are omitted or set to `0`. Its default contrast uses the mean of each image. Geometric augmentations work. Pixel augmentations that accept any channel count, such as `RandomBrightnessContrast`, change the fourth channel as well. An Albumentations transform that changes the channel count now raises an error instead of silently continuing. `predict()` reads image files and PIL images for the same three channel counts, and a four-channel model refuses an image without a fourth channel there too. Video, camera and screen sources supply RGB frames only, so pass four-channel frames as arrays or tensors.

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
- You set `dataset_file="coco"` if the dataset uses the COCO 2017 names or your own (see [Native COCO Layout](#native-coco-layout))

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
