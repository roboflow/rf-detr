---
description: End-to-end batch-1 latency of every RF-DETR detection, segmentation and keypoint size on an NVIDIA T4, L4, A100 and RTX PRO 6000, with the fastest PyTorch and TensorRT configuration, the runs and the package versions.
---

# RF-DETR Speed on NVIDIA GPUs

End-to-end batch-1 latency of every pretrained size on four NVIDIA GPUs, from the [latency cookbook](../../../cookbooks/measure-latency/). How to read the tables and what is timed are on the [Speed / Latency](index.md) page, and the TensorRT export options are on the [TensorRT page](../../exports/tensorrt.md#latency-across-nvidia-gpus).

## Detection

The configuration with the lowest end-to-end latency for each size on four NVIDIA GPUs, batch 1. Run the [latency cookbook](../../../cookbooks/measure-latency/) on your own GPU to find yours.

<!-- COPIES: every number comes from the results of docs/cookbooks/measure-latency.ipynb (HARDWARE = "cuda", one run per GPU, provenance in docs/learn/speed/nvidia-gpu.md). -->

> △ Requires the `rfdetr_plus` extension, under the [Roboflow Platform Model License (PML 1.0)](https://github.com/roboflow/rf-detr_plus/blob/main/LICENSE): commercial use is included when you deploy on Roboflow, and commercial self-hosting requires the Enterprise add-on. See [detection model licensing and installation](../inference/detection.md#pre-trained-checkpoints).

=== "NVIDIA T4"

    |      Size       | PyTorch CUDA graph FP16 [ms] | TensorRT FP16 [ms] | TensorRT FP16 graph [ms] | TensorRT INT8 [ms] | TensorRT INT8 graph [ms] |
    | :-------------: | :--------------------------: | :----------------: | :----------------------: | :----------------: | :----------------------: |
    |   Atto (A) △    |         3.60 (4.24)          |    3.76 (4.17)     |       3.57 (4.22)        |    3.41 (3.91)     |     **3.23 (3.58)**      |
    |   Femto (F) △   |         4.04 (4.56)          |    3.84 (4.54)     |     **3.69 (4.04)**      |  **3.62 (3.99)**   |     **3.57 (3.90)**      |
    |   Pico (P) △    |         4.64 (4.98)          |    4.12 (4.59)     |       4.19 (4.54)        |  **4.03 (4.34)**   |     **3.92 (4.21)**      |
    |    Nano (N)     |         5.17 (5.90)          |    4.78 (5.61)     |       4.91 (5.42)        |  **4.61 (5.59)**   |     **4.44 (4.90)**      |
    |    Small (S)    |         7.99 (8.38)          |    6.88 (7.24)     |       7.03 (7.85)        |  **6.32 (6.99)**   |     **6.33 (6.65)**      |
    |   Medium (M)    |        10.04 (10.46)         |    8.50 (8.84)     |       8.83 (9.48)        |  **7.51 (7.89)**   |     **7.50 (8.05)**      |
    |    Large (L)    |        14.91 (15.37)         |   12.41 (13.07)    |      12.74 (13.24)       | **11.11 (11.77)**  |    **11.21 (11.74)**     |
    |  XLarge (XL) △  |        27.25 (28.77)         |   24.12 (26.20)    |      24.56 (26.54)       | **19.83 (20.46)**  |    **20.08 (20.69)**     |
    | 2XLarge (2XL) △ |        39.69 (41.26)         |   38.18 (40.39)    |      35.50 (37.99)       | **28.10 (29.72)**  |    **29.47 (31.13)**     |

=== "NVIDIA L4"

    |      Size       | PyTorch CUDA graph FP16 [ms] | TensorRT FP16 [ms] | TensorRT FP16 graph [ms] | TensorRT INT8 [ms] | TensorRT INT8 graph [ms] |
    | :-------------: | :--------------------------: | :----------------: | :----------------------: | :----------------: | :----------------------: |
    |   Atto (A) △    |       **2.44 (2.78)**        |    3.06 (3.40)     |       2.90 (3.19)        |    3.12 (3.47)     |       2.85 (3.10)        |
    |   Femto (F) △   |       **2.80 (3.10)**        |    3.21 (3.51)     |       2.98 (3.20)        |    3.38 (4.32)     |       3.02 (3.53)        |
    |   Pico (P) △    |       **3.00 (3.20)**        |    3.32 (3.59)     |       3.16 (3.85)        |    3.47 (3.81)     |     **3.11 (3.56)**      |
    |    Nano (N)     |       **3.20 (3.42)**        |    3.87 (4.14)     |       3.54 (3.89)        |    3.55 (4.13)     |       3.45 (4.06)        |
    |    Small (S)    |       **4.01 (4.33)**        |    4.23 (4.51)     |     **4.03 (4.31)**      |    4.12 (4.48)     |     **3.90 (4.21)**      |
    |   Medium (M)    |         4.81 (5.09)          |    4.82 (5.35)     |     **4.56 (5.09)**      |    4.74 (5.09)     |     **4.43 (4.87)**      |
    |    Large (L)    |         6.01 (6.30)          |    5.89 (6.28)     |       5.65 (6.01)        |  **5.27 (5.75)**   |     **5.10 (5.54)**      |
    |  XLarge (XL) △  |        11.02 (11.41)         |    9.90 (10.37)    |       9.87 (10.20)       |  **8.53 (8.89)**   |     **8.34 (8.72)**      |
    | 2XLarge (2XL) △ |        14.80 (15.39)         |   12.67 (13.12)    |      12.56 (12.96)       | **10.07 (10.88)**  |     **9.95 (10.54)**     |

=== "NVIDIA A100"

    |      Size       | PyTorch CUDA graph FP16 [ms] | TensorRT FP16 [ms] | TensorRT FP16 graph [ms] | TensorRT INT8 [ms] | TensorRT INT8 graph [ms] |
    | :-------------: | :--------------------------: | :----------------: | :----------------------: | :----------------: | :----------------------: |
    |   Atto (A) △    |       **3.08 (3.35)**        |    3.40 (3.80)     |     **3.23 (3.72)**      |    3.41 (4.14)     |     **3.08 (3.65)**      |
    |   Femto (F) △   |       **3.25 (3.65)**        |    3.38 (3.76)     |     **3.11 (3.39)**      |    3.65 (4.59)     |     **3.12 (3.38)**      |
    |   Pico (P) △    |         3.72 (4.00)          |    3.67 (4.05)     |     **3.34 (3.59)**      |    3.63 (4.15)     |     **3.27 (3.55)**      |
    |    Nano (N)     |       **3.35 (3.92)**        |    3.74 (4.17)     |     **3.44 (3.73)**      |    3.68 (4.10)     |       3.54 (4.18)        |
    |    Small (S)    |       **3.81 (4.43)**        |    4.03 (4.49)     |     **3.67 (3.97)**      |    4.00 (4.61)     |     **3.68 (4.16)**      |
    |   Medium (M)    |       **4.06 (4.64)**        |    4.38 (5.02)     |     **4.06 (4.38)**      |    4.31 (4.85)     |     **3.93 (4.33)**      |
    |    Large (L)    |         4.64 (5.04)          |    4.81 (5.36)     |     **4.38 (4.84)**      |    4.82 (5.54)     |       4.68 (4.98)        |
    |  XLarge (XL) △  |         6.18 (6.50)          |    6.13 (6.76)     |     **5.75 (6.01)**      |    5.99 (6.38)     |     **5.66 (6.04)**      |
    | 2XLarge (2XL) △ |         6.90 (7.13)          |    6.67 (7.03)     |     **6.32 (6.89)**      |  **6.38 (6.78)**   |     **6.10 (6.44)**      |

=== "NVIDIA RTX PRO 6000"

    |      Size       | PyTorch CUDA graph FP16 [ms] | TensorRT FP16 [ms] | TensorRT FP16 graph [ms] | TensorRT INT8 [ms] | TensorRT INT8 graph [ms] |
    | :-------------: | :--------------------------: | :----------------: | :----------------------: | :----------------: | :----------------------: |
    |   Atto (A) △    |         1.53 (1.60)          |    1.46 (1.53)     |     **1.27 (1.35)**      |    1.44 (1.51)     |     **1.25 (1.32)**      |
    |   Femto (F) △   |         1.73 (1.78)          |    1.54 (1.62)     |     **1.34 (1.41)**      |    1.55 (1.62)     |     **1.29 (1.36)**      |
    |   Pico (P) △    |         1.86 (1.90)          |    1.71 (1.83)     |       1.46 (1.53)        |    1.68 (1.77)     |     **1.39 (1.46)**      |
    |    Nano (N)     |         1.73 (1.82)          |    1.72 (1.79)     |       1.54 (1.62)        |    1.69 (1.77)     |     **1.43 (1.51)**      |
    |    Small (S)    |         2.07 (2.16)          |    1.94 (2.00)     |       1.73 (1.80)        |    1.87 (1.99)     |     **1.63 (1.70)**      |
    |   Medium (M)    |         2.23 (2.33)          |    2.07 (2.14)     |       1.84 (1.90)        |    1.96 (2.02)     |     **1.73 (1.81)**      |
    |    Large (L)    |         2.52 (2.58)          |    2.30 (2.42)     |       2.09 (2.15)        |    2.19 (2.26)     |     **1.96 (2.02)**      |
    |  XLarge (XL) △  |         3.63 (3.70)          |    3.13 (3.19)     |       2.93 (3.10)        |    2.98 (3.13)     |     **2.78 (2.84)**      |
    | 2XLarge (2XL) △ |         4.27 (4.35)          |    3.77 (3.84)     |       3.54 (3.61)        |    3.43 (3.51)     |     **3.19 (3.27)**      |

Cells are median ms (95th percentile), lower is better. Bold marks the fastest median of each row and every median within 5% of it, and those are tied. [How the numbers were measured](index.md).

- For Atto, Femto and Pico the best INT8 engine takes 0.91 to 1.01 times the time of the best FP16 engine, so INT8 and FP16 are tied on most GPUs. INT8 is clearly ahead only for Atto on the T4 (0.91) and Pico on the RTX PRO 6000 (0.95). On the L4, PyTorch CUDA graph FP16 is the fastest configuration for Atto and Femto.

- The Atto, Femto and Pico rows are from a second run on 2026-11-21, after the INT8 placement of these sizes changed; all five configurations were timed again in it.

    The later change that keeps the fused `qkv` projection of FP16 attention blocks in FP16 is not in these rows. A rerun of the three sizes with that change and `rfdetr_plus` 1.3.1 (`rfdetr` commit `b8d29ddc`, 2026-12-07) on the L4 and A100 80 GB moved the TensorRT times, each divided by the PyTorch time of its own run, by -8% to +3% against this table, and on the T4, in a noisier session, by -3% to +20%; the RTX PRO 6000 was not rerun. The A100 of that run is the 80 GB part, the other sizes were timed on the 40 GB part. See [How the numbers were measured](#configurations-and-runs).

- From Small up an INT8 engine is among the fastest on every GPU, except at Large on the A100, where FP16 graph alone is.

- The 95th percentile stays within 1.22 times the median, except for Femto on the L4 (1.28 times) and on the A100 (1.26 times).

## Segmentation

The configuration with the lowest end-to-end latency for each size on four NVIDIA GPUs, batch 1. Run the [latency cookbook](../../../cookbooks/measure-latency/) on your own GPU to find yours.

<!-- COPIES: every number comes from the results of docs/cookbooks/measure-latency.ipynb (HARDWARE = "cuda", one run per GPU, provenance in docs/learn/speed/nvidia-gpu.md). -->

=== "NVIDIA T4"

    |     Size      | PyTorch CUDA graph FP16 [ms] | TensorRT FP16 [ms] | TensorRT FP16 graph [ms] | TensorRT INT8 [ms] | TensorRT INT8 graph [ms] |
    | :-----------: | :--------------------------: | :----------------: | :----------------------: | :----------------: | :----------------------: |
    |   Nano (N)    |         9.04 (9.63)          |    7.22 (7.70)     |       7.59 (8.39)        |  **6.87 (7.39)**   |     **6.98 (8.01)**      |
    |   Small (S)   |        11.32 (11.76)         |    9.22 (9.98)     |       9.19 (9.73)        |  **8.35 (8.90)**   |     **8.62 (9.40)**      |
    |  Medium (M)   |        16.13 (16.73)         |   12.00 (12.83)    |      12.19 (12.84)       | **11.30 (11.85)**  |    **11.44 (12.16)**     |
    |   Large (L)   |        20.94 (21.83)         |   16.80 (17.55)    |      17.13 (18.03)       | **15.16 (15.81)**  |    **15.64 (16.21)**     |
    |  XLarge (XL)  |        35.44 (37.11)         |   26.47 (27.93)    |      26.47 (27.81)       | **24.41 (25.54)**  |    **24.73 (26.01)**     |
    | 2XLarge (2XL) |        61.49 (65.45)         |   43.51 (47.45)    |    **40.39 (41.38)**     | **40.43 (41.68)**  |    **39.21 (41.05)**     |

=== "NVIDIA L4"

    |     Size      | PyTorch CUDA graph FP16 [ms] | TensorRT FP16 [ms] | TensorRT FP16 graph [ms] | TensorRT INT8 [ms] | TensorRT INT8 graph [ms] |
    | :-----------: | :--------------------------: | :----------------: | :----------------------: | :----------------: | :----------------------: |
    |   Nano (N)    |       **4.48 (4.84)**        |    4.97 (5.60)     |     **4.65 (5.23)**      |    4.71 (5.17)     |     **4.55 (5.02)**      |
    |   Small (S)   |         5.14 (5.50)          |    5.28 (5.71)     |       5.09 (5.92)        |    5.15 (5.85)     |     **4.83 (5.19)**      |
    |  Medium (M)   |         6.57 (6.93)          |    6.16 (6.59)     |       5.94 (6.35)        |  **5.83 (6.40)**   |     **5.65 (6.17)**      |
    |   Large (L)   |         7.58 (7.92)          |    7.15 (7.60)     |       7.06 (7.55)        |  **6.86 (7.24)**   |     **6.72 (7.31)**      |
    |  XLarge (XL)  |        11.82 (12.26)         |   10.78 (11.35)    |    **10.37 (10.95)**     |  **9.93 (10.38)**  |     **9.90 (10.40)**     |
    | 2XLarge (2XL) |        18.18 (19.13)         |   16.36 (17.13)    |      16.01 (16.69)       | **14.93 (15.39)**  |    **14.81 (15.37)**     |

=== "NVIDIA A100"

    |     Size      | PyTorch CUDA graph FP16 [ms] | TensorRT FP16 [ms] | TensorRT FP16 graph [ms] | TensorRT INT8 [ms] | TensorRT INT8 graph [ms] |
    | :-----------: | :--------------------------: | :----------------: | :----------------------: | :----------------: | :----------------------: |
    |   Nano (N)    |       **4.42 (4.89)**        |    4.72 (5.48)     |     **4.32 (4.69)**      |    4.64 (5.17)     |     **4.25 (4.59)**      |
    |   Small (S)   |       **4.69 (5.10)**        |    4.80 (5.49)     |     **4.51 (4.87)**      |    4.79 (5.37)     |     **4.49 (4.85)**      |
    |  Medium (M)   |         5.28 (5.63)          |    5.39 (5.86)     |     **5.02 (5.34)**      |    5.36 (6.00)     |     **5.01 (5.46)**      |
    |   Large (L)   |         5.68 (6.04)          |    5.73 (6.47)     |     **5.38 (5.77)**      |    5.92 (6.59)     |     **5.38 (5.70)**      |
    |  XLarge (XL)  |         7.22 (7.51)          |    7.23 (7.54)     |     **6.57 (6.95)**      |    7.01 (7.44)     |     **6.50 (6.82)**      |
    | 2XLarge (2XL) |         9.16 (9.60)          |    8.44 (8.90)     |     **7.66 (8.20)**      |    8.11 (8.46)     |     **7.69 (8.09)**      |

=== "NVIDIA RTX PRO 6000"

    |     Size      | PyTorch CUDA graph FP16 [ms] | TensorRT FP16 [ms] | TensorRT FP16 graph [ms] | TensorRT INT8 [ms] | TensorRT INT8 graph [ms] |
    | :-----------: | :--------------------------: | :----------------: | :----------------------: | :----------------: | :----------------------: |
    |   Nano (N)    |         2.25 (2.39)          |    2.16 (2.24)     |     **1.89 (1.97)**      |    2.18 (2.26)     |     **1.89 (1.98)**      |
    |   Small (S)   |         2.41 (2.49)          |    2.24 (2.33)     |       2.01 (2.09)        |    2.17 (2.25)     |     **1.90 (1.98)**      |
    |  Medium (M)   |         2.75 (2.84)          |    2.51 (2.59)     |       2.30 (2.40)        |    2.34 (2.43)     |     **2.11 (2.21)**      |
    |   Large (L)   |         2.98 (3.10)          |    2.72 (2.81)     |     **2.49 (2.61)**      |    2.59 (2.67)     |     **2.39 (2.49)**      |
    |  XLarge (XL)  |         3.92 (4.00)          |    3.32 (3.40)     |     **3.08 (3.16)**      |    3.24 (3.36)     |     **3.02 (3.12)**      |
    | 2XLarge (2XL) |         5.08 (5.20)          |    4.31 (4.40)     |       4.03 (4.15)        |    4.07 (4.16)     |     **3.80 (3.90)**      |

Cells are median ms (95th percentile), lower is better. Bold marks the fastest median of each row and every median within 5% of it, and those are tied. [How the numbers were measured](index.md).

- TensorRT INT8 is among the fastest at every size on every GPU.
- On the A100 TensorRT FP16 graph is level at every size. PyTorch CUDA graph FP16 is level only at Nano on the L4 and A100 and at Small on the A100.

## Keypoints

The configuration with the lowest end-to-end latency on four NVIDIA GPUs, batch 1. Run the [latency cookbook](../../../cookbooks/measure-latency/) on your own GPU to find yours.

<!-- COPIES: every number comes from the results of docs/cookbooks/measure-latency.ipynb (HARDWARE = "cuda", one run per GPU, provenance in docs/learn/speed/nvidia-gpu.md). -->

=== "NVIDIA T4"

    |        Size        | PyTorch CUDA graph FP16 [ms] | TensorRT FP16 [ms] | TensorRT FP16 graph [ms] | TensorRT INT8 [ms] | TensorRT INT8 graph [ms] |
    | :----------------: | :--------------------------: | :----------------: | :----------------------: | :----------------: | :----------------------: |
    | Keypoint (Preview) |        20.33 (22.75)         |   18.76 (19.88)    |      19.07 (19.91)       | **16.98 (18.02)**  |    **17.32 (18.29)**     |

=== "NVIDIA L4"

    |        Size        | PyTorch CUDA graph FP16 [ms] | TensorRT FP16 [ms] | TensorRT FP16 graph [ms] | TensorRT INT8 [ms] | TensorRT INT8 graph [ms] |
    | :----------------: | :--------------------------: | :----------------: | :----------------------: | :----------------: | :----------------------: |
    | Keypoint (Preview) |         9.95 (10.62)         |    9.28 (10.17)    |     **8.78 (9.15)**      |  **8.80 (9.34)**   |     **8.40 (9.24)**      |

=== "NVIDIA A100"

    |        Size        | PyTorch CUDA graph FP16 [ms] | TensorRT FP16 [ms] | TensorRT FP16 graph [ms] | TensorRT INT8 [ms] | TensorRT INT8 graph [ms] |
    | :----------------: | :--------------------------: | :----------------: | :----------------------: | :----------------: | :----------------------: |
    | Keypoint (Preview) |         7.95 (8.30)          |    8.09 (8.55)     |     **7.14 (7.57)**      |    8.10 (8.67)     |     **7.47 (8.02)**      |

=== "NVIDIA RTX PRO 6000"

    |        Size        | PyTorch CUDA graph FP16 [ms] | TensorRT FP16 [ms] | TensorRT FP16 graph [ms] | TensorRT INT8 [ms] | TensorRT INT8 graph [ms] |
    | :----------------: | :--------------------------: | :----------------: | :----------------------: | :----------------: | :----------------------: |
    | Keypoint (Preview) |         4.30 (4.40)          |    3.68 (3.78)     |     **3.40 (3.48)**      |    3.56 (3.64)     |     **3.24 (3.31)**      |

Cells are median ms (95th percentile), lower is better. Bold marks the fastest median of each row and every median within 5% of it, and those are tied. [How the numbers were measured](index.md).

TensorRT INT8 graph is among the fastest on every GPU. FP16 graph is level with it on the L4, A100 and RTX PRO 6000.

!!! warning "FP16 and INT8 can lower accuracy"

    Most of the fastest configurations above run in FP16 or INT8, and accuracy was scored for only some of them. Check it on your own data before you rely on one; [the scored configurations and sources](index.md#fp16-and-int8-can-lower-accuracy).

## Configurations and Runs

- **Configurations:**

    - PyTorch CUDA graph FP16 is `model.inference()` with fp16 and a captured CUDA graph.
    - TensorRT FP16 and INT8 are static engines from `RFDETR.export(format="tensorrt")`, loaded by `RFDETRInference`. The INT8 engines are calibrated on 128 train2017 images.
    - TensorRT *graph* replays the same engine as a CUDA graph through the `cuda_graph` runtime option.

    The TensorRT INT8 engines of Atto, Femto and Pico keep the MLPs of the first six backbone blocks in FP16, and their accuracy at that placement is scored on the [Detection page](../inference/detection.md#pre-trained-checkpoints). The later change that also keeps the fused `qkv` projection of FP16 attention blocks in FP16 is not in these tables and was not scored there.

- **Run:** NVIDIA T4, NVIDIA L4, NVIDIA A100-SXM4-40GB and NVIDIA RTX PRO 6000 Blackwell Server Edition, one run of the cookbook per GPU on 2026-11-13, each with the versions in the [table below](#package-versions). Every engine was built on the GPU that timed it.

    Atto, Femto and Pico were timed again in a second run of the cookbook limited to those three models, on 2026-11-21 with `rfdetr` at commit `e4cadc4f`, because their INT8 placement changed after the first run; all five configurations were timed again in it, and its A100 is an NVIDIA A100-SXM4-80GB.

- **Host:** the host CPU was not recorded, and a call includes host work, so a small model on a fast GPU can be limited by the host.

## Package Versions

| Run                                                                     | `rfdetr`                        | `rfdetr_plus` | PyTorch            | Runtime packages    |
| ----------------------------------------------------------------------- | ------------------------------- | ------------- | ------------------ | ------------------- |
| NVIDIA T4, L4, A100 and RTX PRO 6000                                    | 1.13.0.dev0                     | 1.2.0         | 2.14.1 (CUDA 13.0) | TensorRT 11.4.0.106 |
| NVIDIA T4, L4, A100 (80 GB) and RTX PRO 6000, Atto, Femto and Pico only | 1.13.0.dev0 (commit `e4cadc4f`) | 1.3.0         | 2.14.1 (CUDA 13.0) | TensorRT 11.4.0.106 |

The NVIDIA runs of 2026-11-13 installed `rfdetr` 1.13.0.dev0 from the `docs/measure-latency-cookbook` branch archive, so no commit hash and no Python version were recorded for them. The cookbook installs the `plus,tensorrt` extras. To reproduce a number, see [Reproducing a Number](index.md#reproducing-a-number).
