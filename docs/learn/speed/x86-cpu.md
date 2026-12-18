---
description: End-to-end batch-1 latency of every RF-DETR detection, segmentation and keypoint size on a Colab x86 CPU with PyTorch TorchScript, ONNX Runtime and OpenVINO, with the runs and the package versions.
---

# RF-DETR Speed on an x86 CPU

End-to-end batch-1 latency of every pretrained size on a Colab x86 CPU, from the [latency cookbook](../../../cookbooks/measure-latency/). How to read the tables and what is timed are on the [Speed / Latency](index.md) page, and the export options are on the [ONNX](../../exports/onnx.md#on-an-x86-cpu) and [OpenVINO](../../exports/openvino.md#measured-latency-on-an-x86-cpu) pages.

## Detection

The configuration with the lowest end-to-end latency for each size on a Colab x86 CPU (AMD EPYC 7B12, 8 logical cores), batch 1. Run the [latency cookbook](../../../cookbooks/measure-latency/) on your own CPU to find yours.

> △ Requires the `rfdetr_plus` extension; see [detection model licensing and installation](../inference/detection.md#pre-trained-checkpoints).

<!-- COPIES: every number comes from the results of docs/cookbooks/measure-latency.ipynb (HARDWARE = "cpu"; Atto, Femto and Pico from the run of 2026-12-07, every other size from the run of 2026-11-22 and 2026-11-23; provenance in docs/learn/speed/x86-cpu.md). -->

|      Size       | PyTorch TorchScript FP32 [ms] |  ONNX FP32 [ms]   |    ONNX INT8 [ms]     | ONNX compact [ms] | OpenVINO FP32 [ms]  | OpenVINO FP16 [ms]  | OpenVINO INT8 [ms]  |
| :-------------: | :---------------------------: | :---------------: | :-------------------: | :---------------: | :-----------------: | :-----------------: | :-----------------: |
|   Atto (A) △    |       **49.71 (84.00)**       |   65.79 (99.66)   |           —           | **50.69 (87.09)** |    52.94 (84.37)    |    53.07 (94.61)    |          —          |
|   Femto (F) △   |        72.18 (110.14)         |  98.66 (121.64)   |           —           |  76.53 (111.93)   | **59.89 (111.64)**  | **61.98 (112.19)**  |          —          |
|   Pico (P) △    |        96.38 (130.93)         |  135.30 (168.28)  |           —           |  100.82 (137.30)  | **84.18 (139.94)**  | **87.11 (132.71)**  |          —          |
|    Nano (N)     |      **158.08 (245.97)**      |  249.21 (281.89)  |    169.75 (209.25)    |         —         |   167.17 (257.91)   |   179.72 (278.98)   | **152.08 (259.56)** |
|    Small (S)    |        273.47 (569.05)        |  407.39 (443.08)  |  **259.15 (301.92)**  |         —         | **258.05 (399.15)** |   321.81 (474.43)   | **261.56 (458.74)** |
|   Medium (M)    |      **355.16 (950.70)**      |  505.60 (547.70)  |  **342.88 (384.67)**  |         —         |   371.45 (567.63)   | **351.54 (529.80)** | **339.10 (568.12)** |
|    Large (L)    |     **529.01 (1222.42)**      |  676.97 (756.59)  |  **513.09 (574.21)**  |         —         |   555.97 (776.07)   |   568.16 (813.45)   | **530.42 (839.05)** |
|  XLarge (XL) △  |       1177.53 (2183.39)       | 1379.60 (1527.71) | **933.85 (1037.51)**  |         —         |  1245.84 (1656.02)  |  1288.71 (1708.34)  |  1135.08 (1730.73)  |
| 2XLarge (2XL) △ |       1662.25 (2719.25)       | 1823.72 (1968.23) | **1333.04 (1493.49)** |         —         |  1893.48 (2653.58)  |  2053.03 (2612.76)  |  1626.12 (2354.66)  |

Cells are median ms (95th percentile), lower is better. Bold marks the fastest median of each row and every median within 5% of it, and those are tied. [How the numbers were measured](index.md). Atto, Femto and Pico have no INT8 cell, and ONNX compact exists only for them. Their row is from a different run than the other sizes, see [How the numbers were measured](#configurations-and-runs). Run on an AMD EPYC 7B12 with 8 logical cores, `rfdetr` 1.13.0.dev0 (commit `add6c3e4`), `rfdetr_plus` 1.3.0, PyTorch 2.14.1 (CPU build), ONNX Runtime 1.32.0, OpenVINO 2026.4.1 and NNCF 3.4.0, from 2026-11-22 21:41 to 2026-11-23 03:47 UTC. The Atto, Femto and Pico rows were run on 2026-12-07 on the same CPU type, with `rfdetr` 1.13.0 (commit `b8d29ddc`), `rfdetr_plus` 1.3.1 and the same PyTorch and runtime versions.

- Atto, Femto and Pico have no single fastest configuration. On Atto, TorchScript FP32 and ONNX compact are tied. On Femto and Pico, OpenVINO FP32 and FP16 are tied. Medium is a four-way tie.
- ONNX compact takes 22% to 25% less time than ONNX FP32 on all three sizes. It does not beat TorchScript FP32 on any of them, and on Femto and Pico it takes 28% and 20% more time than OpenVINO FP32. With `rfdetr_plus` 1.3.0, whose `export_cpu_onnx()` output 1.3.1 does not change, it scored 30.35, 37.45 and 41.45 AP on all 5000 val2017 images, 0.32, 0.16 and 0.21 below PyTorch FP32 on the same CPU.
- From Small up ONNX INT8 is fastest or tied, and alone at XLarge and 2XLarge, 21.5% and 22.0% ahead of the next configuration (OpenVINO INT8) and 26.1% and 24.7% ahead of TorchScript FP32. At Nano it is 11.6% behind the fastest (OpenVINO INT8).
- OpenVINO INT8 takes 0.86 to 1.01 times the OpenVINO FP32 time from Nano to 2XLarge, and OpenVINO FP16 0.95 to 1.25 times. The 95th percentile reaches 2.68 times the median (PyTorch TorchScript FP32, Medium), so this one shared-host run cannot order configurations inside the 5% band.

## Segmentation

The configuration with the lowest end-to-end latency for each size on a Colab x86 CPU (AMD EPYC 7B12, 8 logical cores), batch 1. Run the [latency cookbook](../../../cookbooks/measure-latency/) on your own CPU to find yours.

<!-- COPIES: every number comes from the results of docs/cookbooks/measure-latency.ipynb (HARDWARE = "cpu", one run, provenance in docs/learn/speed/x86-cpu.md). -->

|     Size      | PyTorch TorchScript FP32 [ms] |  ONNX FP32 [ms]   |    ONNX INT8 [ms]     | OpenVINO FP32 [ms]  | OpenVINO FP16 [ms]  |  OpenVINO INT8 [ms]   |
| :-----------: | :---------------------------: | :---------------: | :-------------------: | :-----------------: | :-----------------: | :-------------------: |
|   Nano (N)    |      **228.99 (470.69)**      |  362.72 (412.89)  |    251.14 (304.69)    |   260.39 (374.66)   |   267.41 (378.40)   |    240.54 (404.24)    |
|   Small (S)   |      **311.40 (734.21)**      |  475.15 (525.74)  |    324.28 (392.06)    | **307.42 (500.07)** | **313.91 (496.94)** |    335.01 (572.86)    |
|  Medium (M)   |       446.07 (1124.72)        |  595.50 (640.02)  |  **428.08 (494.29)**  | **411.67 (650.09)** | **427.84 (672.18)** |    438.03 (772.86)    |
|   Large (L)   |     **611.97 (1403.02)**      |  851.27 (949.15)  |  **584.26 (660.66)**  | **607.02 (910.19)** |   629.65 (936.26)   |    621.37 (974.41)    |
|  XLarge (XL)  |     **1010.92 (2027.29)**     | 1257.18 (1350.61) | **1007.35 (1116.39)** |  1121.05 (1510.36)  |  1117.08 (1492.21)  | **1033.27 (1539.97)** |
| 2XLarge (2XL) |       1685.04 (2764.99)       | 2046.94 (2189.02) | **1585.41 (1728.70)** |  1840.57 (2429.77)  |  1867.45 (2369.34)  |   1930.56 (2583.56)   |

Cells are median ms (95th percentile), lower is better. Bold marks the fastest median of each row and every median within 5% of it, and those are tied. [How the numbers were measured](index.md). Atto, Femto and Pico have no INT8 cell. Run on an AMD EPYC 7B12 with 8 logical cores, `rfdetr` 1.13.0.dev0 (commit `add6c3e4`), `rfdetr_plus` 1.3.0, PyTorch 2.14.1 (CPU build), ONNX Runtime 1.32.0, OpenVINO 2026.4.1 and NNCF 3.4.0, from 2026-11-22 21:41 to 2026-11-23 03:47 UTC.

- ONNX INT8 is fastest or level from Medium up, and alone at 2XLarge (6.3% ahead of TorchScript FP32). PyTorch TorchScript FP32 is fastest or level at Nano, Small, Large and XLarge; at Nano ONNX INT8 is 9.7% behind it.
- OpenVINO INT8 against OpenVINO FP32 swings with size (0.92 to 1.09 times). The 95th percentile reaches 2.52 times the median (TorchScript FP32, Medium).

## Keypoints

The configuration with the lowest end-to-end latency on a Colab x86 CPU (AMD EPYC 7B12, 8 logical cores), batch 1. Run the [latency cookbook](../../../cookbooks/measure-latency/) on your own CPU to find yours.

<!-- COPIES: every number comes from the results of docs/cookbooks/measure-latency.ipynb (HARDWARE = "cpu", one run, provenance in docs/learn/speed/x86-cpu.md). -->

|        Size        | PyTorch TorchScript FP32 [ms] |  ONNX FP32 [ms]  |   ONNX INT8 [ms]    | OpenVINO FP32 [ms] | OpenVINO FP16 [ms] | OpenVINO INT8 [ms] |
| :----------------: | :---------------------------: | :--------------: | :-----------------: | :----------------: | :----------------: | :----------------: |
| Keypoint (Preview) |       811.00 (1655.81)        | 986.71 (1091.36) | **738.26 (848.24)** |  800.24 (1138.00)  |  823.17 (1447.85)  |  775.78 (1223.29)  |

Cells are median ms (95th percentile), lower is better. Bold marks the fastest median of each row and every median within 5% of it, and those are tied. [How the numbers were measured](index.md). Atto, Femto and Pico have no INT8 cell. Run on an AMD EPYC 7B12 with 8 logical cores, `rfdetr` 1.13.0.dev0 (commit `add6c3e4`), `rfdetr_plus` 1.3.0, PyTorch 2.14.1 (CPU build), ONNX Runtime 1.32.0, OpenVINO 2026.4.1 and NNCF 3.4.0, from 2026-11-22 21:41 to 2026-11-23 03:47 UTC.

ONNX INT8 is fastest (738.26 ms, p95 848.24). OpenVINO INT8 (775.78 ms) is 5.1% behind, OpenVINO FP32 (800.24 ms) is 8.4% behind and TorchScript FP32 (811.00 ms) is 9.9% behind. TorchScript FP32 has the widest tail: its p95 is 1655.81 ms, 2.04 times its median.

!!! warning "FP16 and INT8 can lower accuracy"

    Most of the fastest configurations above run in FP16 or INT8, and accuracy was scored for only some of them. Check it on your own data before you rely on one; [the scored configurations and sources](index.md#fp16-and-int8-can-lower-accuracy).

## Configurations and Runs

- **Configurations:** PyTorch TorchScript in FP32 (`model.inference()` with `compile_backend="torchscript"`), ONNX Runtime in FP32 and INT8, the compact CPU ONNX export of `rfdetr_plus` 1.3 (`export_cpu_onnx`, for Atto, Femto and Pico only) and OpenVINO in FP32, FP16 and INT8 (the FP16 IR stores its weights in FP16 and still computes in FP32), all loaded by `RFDETRInference` on the CPU. The cookbook uses `export_cpu_onnx` for compact ONNX and `RFDETR.export` for the other ONNX and OpenVINO artifacts. Every runtime is asked for all 8 logical cores: PyTorch through `torch.set_num_threads`, ONNX Runtime and OpenVINO through the `num_threads` runtime option, with OpenVINO hyper-threading enabled. The INT8 artifacts are calibrated on 128 train2017 images. The cookbook skips static ONNX and OpenVINO INT8 for Atto, Femto and Pico because their accuracy in those configurations has not been measured.
- **Run:** a Colab x86 host with an AMD EPYC 7B12 and 8 logical cores, with the versions in the [table below](#package-versions). Nano to 2XLarge, every segmentation size and keypoints were timed in one continuous run of the cookbook from 2026-11-22 21:41 to 2026-11-23 03:47 UTC, with `rfdetr` at commit `add6c3e496b4b9546ceee25183aba802f2ed629a`, which keeps the attention-value multiply of the ONNX INT8 export in float. Atto, Femto and Pico were timed on 2026-12-07 with `rfdetr` at commit `b8d29ddcd5b4b90aa4ce0023dd7fdfd971aafc30` and `rfdetr_plus` 1.3.1, every configuration of the three sizes, the compact ONNX export included, in one session. Three sessions on the same host type on 2026-11-20 gave different absolute times (PyTorch TorchScript FP32 on Pico: 135, 98 and 106 ms), so compare configurations within a session, not across sessions. The host is shared, and the 95th percentile reaches 2.68 times the median in the worst cell (TorchScript FP32 on detection Medium).

## Package Versions

| Run                                                                  | `rfdetr`                        | `rfdetr_plus` | PyTorch            | Runtime packages                                                 |
| -------------------------------------------------------------------- | ------------------------------- | ------------- | ------------------ | ---------------------------------------------------------------- |
| x86 CPU (AMD EPYC 7B12), Nano to 2XLarge, segmentation and keypoints | 1.13.0.dev0 (commit `add6c3e4`) | 1.3.0         | 2.14.1 (CPU build) | ONNX Runtime 1.32.0, OpenVINO 2026.4.1, NNCF 3.4.0, psutil 5.9.5 |
| x86 CPU (AMD EPYC 7B12), Atto, Femto and Pico only                   | 1.13.0 (commit `b8d29ddc`)      | 1.3.1         | 2.14.1 (CPU build) | ONNX Runtime 1.32.0, OpenVINO 2026.4.1, NNCF 3.4.0, psutil 5.9.5 |

Both x86 runs record their commit in every row. The cookbook installs the `plus,onnx,openvino` extras and adds `nncf` and `psutil`. To reproduce a number, see [Reproducing a Number](index.md#reproducing-a-number).
