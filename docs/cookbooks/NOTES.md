# Notebooks

Each `.ipynb` file here is rendered as a page under `/cookbooks/` in the docs site.

Cards on the cookbooks landing page are driven by [`cards.yaml`](cards.yaml). The MkDocs hook `docs/hooks/cookbooks_cards.py` loads that file and exposes it to `docs/theme/notebooks.html`, which renders each entry as a card via a Jinja loop.

## Converting a jupytext `.py` to `.ipynb`

Cookbook source files live as jupytext percent-format `.py` scripts (e.g. `fine-tune_keypoints.py`) inside `docs/cookbooks/`. Each script requires at minimum a **docs render copy**; some also have a `notebooks/` copy for users who want to run it directly. Regenerate every existing copy after each edit:

```bash
# Docs render copy (served by mkdocs-jupyter at /cookbooks/) — always required
jupytext --to notebook fine-tune_keypoints.py --output docs/cookbooks/fine-tune_keypoints.ipynb

# Runnable copy in notebooks/ — only for notebooks explicitly placed there
jupytext --to notebook fine-tune_keypoints.py --output notebooks/fine-tune_keypoints.ipynb
```

New notebooks default to the docs-only copy. Add a `notebooks/` copy only when there is an explicit need (e.g. a runnable starter notebook shipped with the repo). Omit `--execute` — notebooks are rendered statically by `mkdocs-jupyter` with `execute: false`, so pre-run outputs in the `.ipynb` are displayed as-is.

If jupytext is not installed: `pip install jupytext` (or `uv add jupytext --dev`).

## Adding a notebook

1. Add the `.ipynb` file here, named after its content (e.g. `custom-augmentations.ipynb`, `onnx-export.ipynb`).
2. Add a new entry to `docs/cookbooks/cards.yaml` under the `cards:` list:

<!-- prettier-ignore -->

```yaml
  - href: content-slug/
    name: Short Title
    labels: [LABEL1, LABEL2]
    version: vX.Y.0
    author: GitHubUsername
    description: One sentence describing what the notebook demonstrates.
```

Available labels (reuse these to keep tags standardised): `TRAINING`, `AUGMENTATION`, `EXPORT`, `TFLITE`, `PYTORCH LIGHTNING`, `INFERENCE`, `SEGMENTATION`, `DEPLOY`, `CUDA`, `CPU`, `MOBILE`, `APPLE`, `COCO2017`. Current tag colours are assigned dynamically by the docs UI, so they may change if cards or labels are added or reordered.

For newly added or updated notebooks, write markdown cells in plain, notebook-portable Markdown only — no MkDocs Material syntax (`!!! note`, `=== "Tab"`, admonition blocks). `mkdocs-jupyter` renders the site copy through the same plain renderer as a raw `.ipynb`, so MkDocs-only syntax shows up as literal text (e.g. `!!! warning "..."`) instead of a styled callout. Use a blockquote (`> **Note:** ...`) for callouts instead.

## Writing a notebook

Keep every notebook as simple and straightforward as it can be: cells that run top to bottom, and no wrapper function around something that a library call or a single command already does.

- **Add the Colab badge.** Put `[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/roboflow/rf-detr/blob/develop/docs/cookbooks/<notebook-name>.ipynb)` on its own line right under the title (the `#` heading) in the first markdown cell, with `<notebook-name>` the file name without `.ipynb`. The `cookbook-rules` pre-commit hook rejects a notebook without it.
- **Plot inline.** Put `%matplotlib inline` and `%config InlineBackend.close_figures = True` once, at the top of the imports cell. A figure then shows at the end of its cell, so leave out `plt.show()`.
- **Install with `%pip`.** Write `%pip install ...`, never `!pip install`, so the packages go to the environment of the running kernel.
- **Install quietly.** Write `-q` right after `install` in every `pip install` line of a notebook (`%pip install -q ...`), so the install cell prints no log. The `cookbook-rules` pre-commit hook checks it.
- **Run other commands with `!`.** Write `!curl -sSfL --retry 5 -C - -o "{path}" "{url}"` or any other shell command as an IPython `!` line, and put a Python variable in it as `{name}`. Never call `subprocess` or `os.system` from a notebook. `curl -C -` resumes a partial download and does nothing for a finished file, so a download cell needs no existence check.
- **Prefer other magics to Python helpers** where one fits, for example `%time` or `%%time` to time a cell.
- **Use a package the project already installs before writing a helper.** Take the device from `rfdetr.config.DEVICE` rather than a `cuda`/`mps`/`cpu` chain, show progress with `tqdm.auto` rather than hand-timed prints, extract an archive with `!tar -xf "{archive}" -C "{folder}"`. Extract required annotations into a fresh folder and check the shell exit code before reading them. Use `supervision` for box overlap and OpenCV to retrieve only requested frames. A notebook that needs a package outside its `%pip install` line adds it there.
- **A failed `!` command prints its error but does not stop the notebook.** Keep `curl -sS` so the error shows, and expect the next cell to fail if a download did.

## Removing a notebook

1. Delete the `.ipynb` file.
2. Remove the matching entry (the `- href: content-slug/` block) from `docs/cookbooks/cards.yaml`.

## Current notebooks

| File                                    | Card title                                                            | Version |
| --------------------------------------- | --------------------------------------------------------------------- | ------- |
| `camera-pose-from-people.ipynb`         | Locate a Camera from People with RF-DETR Keypoint Uncertainty         | v1.13.0 |
| `rig-self-calibration.ipynb`            | Calibrate a Camera Rig from People with RF-DETR Keypoint Uncertainty  | v1.13.0 |
| `tta-ablation-study.ipynb`              | TTA Ablation for One RF-DETR Size: Zoom Range, Antialiasing and Masks | v1.13.0 |
| `tta-latency-accuracy.ipynb`            | TTA Views: Latency, Memory and Accuracy                               | v1.13.0 |
| `coco-accuracy.ipynb`                   | Reproduce the COCO Accuracy of Pretrained Models                      | v1.13.0 |
| `custom-augmentations.ipynb`            | Custom Augmentations and Live Training Progress                       | v1.5.0  |
| `custom-optimizer-scheduler.ipynb`      | Custom Optimizer and LR Scheduler                                     | v1.9.0  |
| `export-cuda.ipynb`                     | RF-DETR on NVIDIA GPUs — Export, Inference & Latency                  | v1.11.0 |
| `export-cpu.ipynb`                      | RF-DETR on CPU — Export, Inference & Latency                          | v1.11.0 |
| `export-mobile.ipynb`                   | RF-DETR on Mobile & Edge — Export, Inference & Latency                | v1.11.0 |
| `export-apple.ipynb`                    | RF-DETR on Apple Silicon — Export, Inference & Latency                | v1.11.0 |
| `measure-latency.ipynb`                 | Find the Fastest RF-DETR Configuration on Your Hardware               | v1.13.0 |
| `multi-source-rf100vl.ipynb`            | Train on RF100-VL sources with size-balanced weights                  | v1.13.0 |
| `fine-tune_detection.ipynb`             | Fine-Tune RF-DETR Object Detection                                    | v1.8.0  |
| `fine-tune_keypoints.ipynb`             | Fine-Tune RF-DETR Keypoint Detection                                  | v1.8.0  |
| `fine-tune_segmentation.ipynb`          | Fine-Tune RF-DETR Instance Segmentation                               | v1.8.2  |
| `per-class-confidence-thresholds.ipynb` | Per-Class Confidence Thresholds                                       | v1.12.0 |
| `pytorch-lightning.ipynb`               | Training with PyTorch Lightning                                       | v1.6.0  |
| `train-coco2017.ipynb`                  | Train RF-DETR Nano on COCO2017                                        | v1.10.0 |
