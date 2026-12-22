---
description: End-to-end batch-1 latency of every RF-DETR detection, segmentation and keypoint size on an Apple M4 Max with PyTorch inductor, TorchScript and CoreML, with the runs and the package versions.
---

# RF-DETR Speed on Apple Silicon

End-to-end batch-1 latency of every pretrained size on an Apple M4 Max, from the [latency cookbook](../../../cookbooks/measure-latency/). How to read the tables and what is timed are on the [Speed / Latency](index.md) page, and the CoreML export options are on the [CoreML page](../../exports/coreml.md#measured-latency-on-apple-silicon).

## Detection

The configuration with the lowest end-to-end latency for each size on an Apple M4 Max, batch 1. Run the [latency cookbook](../../../cookbooks/measure-latency/) on your own device to find yours.

<!-- COPIES: every number comes from three runs of docs/cookbooks/measure-latency.ipynb (HARDWARE = "apple"); each cell is the median of the three run medians, provenance in docs/learn/speed/apple-silicon.md. -->

|      Size       |  PyTorch inductor FP32 [ms]  |  PyTorch inductor FP16 [ms]  | PyTorch TorchScript FP16 [ms] |       CoreML FP32 [ms]       |       CoreML FP16 [ms]       |     CoreML GPU FP32 [ms]     |       CoreML GPU FP16 [ms]       |
| :-------------: | :--------------------------: | :--------------------------: | :---------------------------: | :--------------------------: | :--------------------------: | :--------------------------: | :------------------------------: |
|   Atto (A) △    |         5.15 (5.62)          |         5.18 (5.58)          |          5.94 (6.56)          |         3.93 (5.17)          |       **3.19 (3.49)**        |         4.01 (4.49)          |           3.70 (4.12)            |
|   Femto (F) △   |  9.82 (12.40)<br>6.23–10.04  |  7.48 (12.05)<br>6.35–10.83  |  11.19 (12.32)<br>7.56–11.36  |   7.95 (9.45)<br>6.83–8.45   | **6.09 (8.20)**<br>5.88–7.07 |   7.71 (9.07)<br>6.98–8.01   |     7.32 (8.87)<br>7.11–8.05     |
|   Pico (P) △    |  8.00 (9.93)<br>7.38–11.41   |  7.44 (8.09)<br>7.41–11.70   |  8.92 (11.27)<br>8.76–11.82   |   8.48 (9.26)<br>7.64–9.13   |   8.53 (9.63)<br>7.82–9.04   |   8.59 (9.68)<br>7.96–9.08   |     8.61 (9.68)<br>8.58–9.15     |
|    Nano (N)     | 10.15 (12.07)<br>9.36–11.00  |  9.60 (11.68)<br>9.39–10.27  |         9.93 (11.93)          |   7.52 (8.12)<br>7.23–7.76   |        11.61 (12.39)         |   7.73 (8.75)<br>7.41–8.00   |     6.75 (7.94)<br>6.73–8.05     |
|    Small (S)    |        13.52 (14.25)         | 12.73 (13.37)<br>12.43–13.33 |         13.12 (13.74)         |        10.73 (11.21)         |        23.66 (24.63)         |        10.66 (11.10)         |         **9.63 (10.04)**         |
|   Medium (M)    |        16.34 (17.13)         |        15.16 (16.09)         |         15.70 (16.54)         |        13.14 (13.52)         |        32.72 (33.78)         |        13.05 (13.46)         |        **11.69 (12.18)**         |
|    Large (L)    |        20.96 (21.71)         |        19.25 (19.99)         |         19.17 (19.78)         |        18.33 (19.09)         |        56.29 (59.04)         |        17.61 (17.98)         |        **15.65 (16.22)**         |
|  XLarge (XL) △  |        39.51 (40.97)         |        37.11 (38.21)         |         36.30 (37.01)         |        37.61 (39.18)         |        91.57 (93.70)         | 38.39 (42.35)<br>35.75–43.13 | **33.33 (36.27)**<br>30.87–33.60 |
| 2XLarge (2XL) △ | 53.63 (60.19)<br>51.06–60.36 | 49.66 (50.84)<br>46.73–50.24 |         47.57 (49.02)         | 49.66 (54.85)<br>48.27–52.12 |       125.76 (129.61)        | 48.44 (52.44)<br>47.70–53.09 | **41.47 (41.99)**<br>41.37–44.80 |

Cells are median ms (95th percentile) over three runs, lower is better. A second line gives the lowest and highest median of the three runs, shown where they differ by more than 5%. Bold marks a configuration within 5% of the fastest median of its row in every run. [How the numbers were measured](#configurations-and-runs).

Run on an Apple M4 Max (16-core CPU, 40-core GPU) with macOS 27.2.1, `rfdetr` 1.13.0 with the FP16 CoreML fix released in 1.13.1, `rfdetr_plus` 1.3.1, PyTorch 2.14.0 and coremltools 9.0, from 2026-12-08 19:49 to 2026-12-09 02:17 UTC.

- From Small to 2XLarge, CoreML GPU FP16 is the only bold cell.
- Atto and Femto are fastest with CoreML FP16 under the default compute units (3.19 and 6.09 ms), but that setting lost 0.6 AP on Atto and 0.1 AP on Femto against PyTorch FP32. With `device="cpu_and_gpu"` the same FP16 package stayed within 0.02 AP (see the [CoreML export page](../../exports/coreml.md)).
- Nano and Pico have no bold cell, because no configuration stayed within 5% of the fastest in all three runs. For Nano, CoreML GPU FP16 has the lowest median (6.75 ms) but reached 8.05 ms in one run.
- Femto and Pico varied most between runs: Pico with PyTorch inductor FP16 took from 7.41 to 11.70 ms. Measure on your own device before you choose among configurations whose ranges overlap.

## Segmentation

The configuration with the lowest end-to-end latency for each size on an Apple M4 Max, batch 1. Run the [latency cookbook](../../../cookbooks/measure-latency/) on your own device to find yours.

<!-- COPIES: every number comes from three runs of docs/cookbooks/measure-latency.ipynb (HARDWARE = "apple"); each cell is the median of the three run medians, provenance in docs/learn/speed/apple-silicon.md. -->

|     Size      |  PyTorch inductor FP32 [ms]  |  PyTorch inductor FP16 [ms]  | PyTorch TorchScript FP16 [ms] |       CoreML FP32 [ms]       |       CoreML FP16 [ms]       |     CoreML GPU FP32 [ms]     |       CoreML GPU FP16 [ms]       |
| :-----------: | :--------------------------: | :--------------------------: | :---------------------------: | :--------------------------: | :--------------------------: | :--------------------------: | :------------------------------: |
|   Nano (N)    | 13.62 (14.05)<br>13.29–14.03 |        13.64 (14.47)         |         13.85 (14.69)         |        10.83 (11.47)         | 22.14 (26.02)<br>20.49–22.77 |        10.84 (11.70)         |         **9.93 (10.78)**         |
|   Small (S)   | 16.27 (16.87)<br>15.80–17.07 | 15.97 (16.84)<br>15.15–17.50 | 15.95 (16.75)<br>15.88–16.86  | 13.18 (14.30)<br>13.05–13.79 | 24.41 (28.02)<br>22.86–24.53 |        13.25 (13.95)         |        **12.07 (12.93)**         |
|  Medium (M)   | 18.99 (19.67)<br>18.64–20.07 | 17.94 (18.63)<br>17.76–19.31 | 18.72 (19.65)<br>18.68–20.00  | 17.44 (18.28)<br>17.21–18.52 |        31.84 (36.64)         |        17.31 (18.01)         |        **15.97 (16.83)**         |
|   Large (L)   |        23.11 (24.18)         | 21.46 (22.32)<br>21.42–22.96 | 22.06 (22.73)<br>21.92–23.58  | 21.91 (23.19)<br>21.33–23.17 |        45.40 (48.42)         | 21.37 (22.27)<br>21.37–29.56 | **19.47 (20.44)**<br>19.31–23.46 |
|  XLarge (XL)  |        34.89 (35.94)         |      **31.32 (32.52)**       |       **31.62 (32.85)**       |        36.01 (37.34)         |       123.50 (131.11)        |        35.51 (36.59)         |        **30.38 (31.31)**         |
| 2XLarge (2XL) | 55.23 (57.95)<br>53.88–57.01 | 50.52 (52.23)<br>49.47–52.93 |       **47.81 (49.93)**       | 59.50 (62.67)<br>56.97–61.64 |       218.37 (227.55)        | 59.22 (64.32)<br>57.27–62.61 |          51.20 (56.37)           |

Cells are median ms (95th percentile) over three runs, lower is better. A second line gives the lowest and highest median of the three runs, shown where they differ by more than 5%. Bold marks a configuration within 5% of the fastest median of its row in every run. [How the numbers were measured](#configurations-and-runs).

Run on an Apple M4 Max (16-core CPU, 40-core GPU) with macOS 27.2.1, `rfdetr` 1.13.0 with the FP16 CoreML fix released in 1.13.1, PyTorch 2.14.0 and coremltools 9.0, from 2026-12-08 19:49 to 2026-12-09 02:17 UTC.

- From Nano to Large, CoreML GPU FP16 is the only bold cell.
- XLarge is a three-way tie of PyTorch inductor FP16, PyTorch TorchScript FP16 and CoreML GPU FP16. 2XLarge is fastest with PyTorch TorchScript FP16 (47.81 ms).
- Large with CoreML GPU reached 29.56 ms in FP32 and 23.46 ms in FP16 in one of the three runs, against 21.37 and 19.47 ms at the median.

## Keypoints

The configuration with the lowest end-to-end latency on an Apple M4 Max, batch 1. Run the [latency cookbook](../../../cookbooks/measure-latency/) on your own device to find yours.

<!-- COPIES: every number comes from three runs of docs/cookbooks/measure-latency.ipynb (HARDWARE = "apple"); each cell is the median of the three run medians, provenance in docs/learn/speed/apple-silicon.md. -->

|        Size        | PyTorch inductor FP32 [ms] | PyTorch inductor FP16 [ms] | PyTorch TorchScript FP16 [ms] |       CoreML FP32 [ms]       | CoreML FP16 [ms] | CoreML GPU FP32 [ms] | CoreML GPU FP16 [ms] |
| :----------------: | :------------------------: | :------------------------: | :---------------------------: | :--------------------------: | :--------------: | :------------------: | :------------------: |
| Keypoint (Preview) |       30.38 (31.52)        |       28.12 (29.10)        |         29.41 (30.14)         | 26.49 (27.35)<br>25.11–26.75 |  72.62 (77.55)   |    24.71 (25.40)     |  **21.64 (22.32)**   |

Cells are median ms (95th percentile) over three runs, lower is better. A second line gives the lowest and highest median of the three runs, shown where they differ by more than 5%. Bold marks a configuration within 5% of the fastest median of its row in every run. [How the numbers were measured](#configurations-and-runs).

Run on an Apple M4 Max (16-core CPU, 40-core GPU) with macOS 27.2.1, `rfdetr` 1.13.0 with the FP16 CoreML fix released in 1.13.1, PyTorch 2.14.0 and coremltools 9.0, from 2026-12-08 19:49 to 2026-12-09 02:17 UTC.

CoreML GPU FP16 is fastest (21.64 ms). The next fastest, CoreML GPU FP32, takes 14% longer (24.71 ms).

!!! warning "FP16 and INT8 can lower accuracy"

    Most of the fastest configurations above run in FP16 or INT8, and accuracy was scored for only some of them. Check it on your own data before you rely on one; [the scored configurations and sources](index.md#fp16-and-int8-can-lower-accuracy).

## Configurations and Runs

- **Configurations:** PyTorch with inductor in FP32 and FP16, PyTorch with TorchScript in FP16, and CoreML in FP32 and FP16 with two sets of compute units.
    - PyTorch TorchScript is the traced model that `model.inference()` builds with `compile_backend="torchscript"`.
    - CoreML uses the default `device="auto"`, which lets Core ML plan work on the Neural Engine, and CoreML GPU loads the same package with `device="cpu_and_gpu"`.
    - No INT8 configuration is measured on Apple Silicon, because the Core ML export has no INT8 option.
- **Runs:** Apple M4 Max (16-core CPU, 40-core GPU), macOS 27.2.1 (build 26B131), Python 3.13, three runs of the cookbook for all 16 models on 2026-12-08 and 2026-12-09 UTC, with `rfdetr` 1.13.0 plus the fix that loads FP16 CoreML Femto and Pico (released in 1.13.1), from a local commit that is not on `develop` and whose `src` is identical to that of commit `70fab4cc`, and the versions in the [table below](#package-versions). The result rows do not record the commit.
- **Load:** each model ran in its own notebook process.
    - It started after three checks, 20 seconds apart, found AC power, High Power mode, a one-minute load average under 6, no other process above one CPU core and the GPU at most 25% busy.
    - A model was timed again when, during its timing, the median load was above 8, another process was above one core in more than 25% of the samples, or High Power mode was lost.
    - Six model timings were repeated for this reason, and one because a package installation overlapped it.
- **Cells:** each is the median of the three run medians, with the median of the three 95th percentiles. The cookbook produces one run at a time. The per-run rows behind these cells, and behind the two-run means on the export pages, are not published.
- **Spread:** 48 of the 112 cells, in 12 of the 16 models, differ by more than 5% between runs and show their range. The largest differences are on Femto and Pico (up to 60% of the middle value), also in timings that passed the load checks. The cause is not established.
- **Inductor:** PyTorch inductor predictors are built by `model.inference()`, which holds Dynamo's recompile limit above the default of 8 and compiles with `dynamic=False`. Without that, inductor predictors built after the eighth in one process run several times slower or fail to compile, as the [FAQ](../../faq.md#why-is-an-inductor-predictor-slower-after-i-built-several-models-in-one-process) explains.

## Package Versions

| Run                      | `rfdetr`                     | `rfdetr_plus` | PyTorch | Runtime packages                    |
| ------------------------ | ---------------------------- | ------------- | ------- | ----------------------------------- |
| Apple M4 Max, three runs | 1.13.0 (`src` of `70fab4cc`) | 1.3.1         | 2.14.0  | coremltools 9.0, torchvision 0.29.0 |

The Apple rows record coremltools. The torchvision version above describes the recorded run environment. The cookbook installs the `plus,coreml` extras. To reproduce a number, see [Reproducing a Number](index.md#reproducing-a-number).
