---
description: Test-time augmentation for RF-DETR detection and segmentation. How to turn on shifted and zoomed views, what they add in box AP for every model size on COCO val2017, what they cost in latency and memory, which recipe to choose, and when a larger model is the better use of the time.
---

# Test-Time Augmentation

Test-time augmentation (TTA) predicts each image several times, as slightly different *views*, and averages the matching detections. It is off by default and needs no retraining. This page shows how to turn it on, then what it bought and what it cost across every RF-DETR detection size on full COCO val2017, so you can decide whether a given model should use it.

## Turn It On

Pass `tta` to `RFDETRInference.predict`. Leaving it out, or passing `tta=None`, is the plain prediction.

```python
from rfdetr import RFDETRInference, RFDETRSmall, TTAConfig

predictor = RFDETRInference(RFDETRSmall())

detections = predictor.predict("image.jpg", threshold=0.5, tta=TTAConfig())
```

`TTAConfig()` is the recommended recipe: one native-scale view and two zooms, 1.5 and 2.0, on padded canvases. Ask for another mix with explicit fields. Views add up, they do not multiply: four shifts and three zooms are seven views.

Multi-view test-time augmentation fuses class ids as 16-bit integers, so a class id outside `[-32768, 32767]` raises `ValueError`. Predict a model with such class ids with `tta=None`.

| Config                                 | Views | What runs                                                       |
| -------------------------------------- | ----- | --------------------------------------------------------------- |
| `TTAConfig()`                          | 3     | the native-scale view and zooms of 1.5 and 2.0                  |
| `TTAConfig(zoom=(0.85, 1.25, 1.5))`    | 4     | the recipe that was the default through 1.13.2                  |
| `TTAConfig(zoom=(1.25,))`              | 2     | the native-scale view and a 1.25 zoom, the cheapest zoom recipe |
| `TTAConfig(shift=4)`                   | 4     | the image moved by 0, 4, 8 and 12 pixels of a 16-pixel patch    |
| `TTAConfig(shift=2, zoom=(1.25, 1.5))` | 4     | two shifts and two zooms                                        |
| `TTAConfig(zoom=())`                   | 1     | the plain prediction                                            |

How `shift` and `zoom` combine:

- `shift > 1` with `zoom` omitted suppresses the default zooms.

- `shift=1`, given explicitly, retains the two zooms.

- `zoom=()` with the default shift gives plain prediction.

- **Cost:** every view adds a row on a padded canvas. Larger zooms can increase canvas size and cost per row.

- **Batching:** on CUDA, views with the same canvas size can share a forward pass. On MPS and CPU each view is its own pass, so latency grows about linearly with the view count.

- **Fusion:** detections are visited highest score first, and each joins the group of its class whose running mean box it overlaps most, with IoU above 0.6 and no other detection of its view in it; otherwise it starts a group. The fused box is the mean box, and the fused score is the sum of the matched scores divided by the number of views, so a view that missed the object counts as 0.

    `threshold` applies to the fused score, and only a detection above it may start a group; the others still count in the groups they join. Fused scores sit a little lower than single-view ones, so choose the threshold with TTA on. Segmentation masks keep the pixels that at least half of the matched masks cover.

- **Limits:** keypoint models, an `inference()` snapshot and exported runtimes refuse several views before any image is read, because they fix their resolution or batch size.

- **Related:** the [Detection page](inference/detection.md#steadier-scores-with-test-time-augmentation) shows a shift-only recipe on a fine-tuned dataset and how it changes the keep-or-drop decision.

## How the Views Become a Batch

A call to `predict` takes one image or a list of images, and every image gets its own views. On CUDA the views of one canvas size go through the network together, so the views are rows of a batch.

![CUDA grouping for the earlier default zoom recipe of 0.85, 1.25 and 1.5 on RF-DETR Small. The native-scale and 0.85 views share a 544-pixel canvas. The 1.25 and 1.5 views use 640- and 768-pixel canvases. One input produces groups of 2, 1 and 1 rows and one fused result. Eight inputs produce groups of 16, 8 and 8 rows before any splitting, and eight fused results.](../assets/tta/tta-views-batch.svg){ loading=lazy }

- **One image per call:** the four views of the earlier default recipe on RF-DETR Small form three canvas groups. The 544-pixel group has two rows. The 640- and 768-pixel groups each have one row.

- **Several images per call:** each group has the number of input images times its view count. The forward pixel budget limits how many whole views of a shape can run together. Every forward still carries at least one view of every input, so that view alone can exceed the budget. Segmentation also retains mapped mask logits until fusion.

- **Not CUDA:** on MPS and CPU each view is its own forward pass, and a batch of images is processed view by view.

- **Why not fewer canvases:** putting the 1.25 view on the 1.5 canvas, which for one image makes two forward passes instead of three, made a call 5.4 to 16.5 percent longer on a Tesla T4 for Nano, Small, Medium and Large at 1, 2, 4 and 8 images.

    On an A100 it made a call 2.4 to 25.7 percent shorter where it saved a pass and 10.5 to 13.1 percent longer where it did not, and changed box AP on val2017 by -0.19 to +0.01 points, while one canvas for all four views lost 0.23 to 1.03 points there. The current grouping was kept, and neither variant was measured on the RTX PRO 6000.

- **Why two latency settings below:** a server may send one image at a time, where the views fill the batch, or collect several images, where the batch is already full before the views are added. The shift-sweep tables and figures show both as the time per image; the L4 table in [Zoom Range Across Sizes on an L4](#zoom-range-across-sizes-on-an-l4) is the time of the whole call.

## What Was Measured

A sweep over every released detection size, from Atto to 2XLarge, on all 5000 COCO val2017 images, with the plain prediction as the baseline.

- **Accuracy:** box AP at confidence threshold 0.001, scored through `RFDETRInference.predict` and the stored predictions. The images are also split into 5 interleaved folds. The gain of a recipe over the plain prediction is paired, scored on the same images, and its error is the fold-to-fold standard error, so a gain well inside it is not a gain.

- **Latency:** the median of 50 calls after 10 warm-up calls at threshold 0.5, in milliseconds, for two call shapes:

    - `predict` with one image.
    - `predict` with a list of eight images.

    The benchmark passed predecoded RGB images with `include_source_image=False`. The default `True` copies each source image into the result metadata. A call covers preprocessing, the forward pass, mapping back and fusing. The eight-image time is divided by 8, so both settings are the time per image.

- **Fusion version:** the shift sweep, ablation, cost breakdown, memory and steadiness figures measured on the RTX PRO 6000 (see [Run Details](#run-details)) come from `rfdetr` 1.13.0 development builds, before the [fusion](#turn-it-on) described above. Apart from the [fusion comparison](#fusion-comparison), they were not measured again with it. The L4 and T4 sections ([Zoom Range Across Sizes on an L4](#zoom-range-across-sizes-on-an-l4), [Zoom Range: Medium on a T4](#zoom-range-medium-on-a-t4)) ran later, on 1.13.2 development builds whose `tta.py` already fuses with the current fusion. The cookbooks install `rfdetr` 1.13.1, which still has the earlier fusion, so a rerun uses it too.

- **Recipes:** the shift sweep covers all nine sizes with 1, 2, 4, 6 and 8 views. The zoom and shift + zoom recipes and the runtime switches were measured for Nano, Small and Large, and the cost breakdown and memory for Atto to 2XLarge.

The [cookbook](../../cookbooks/tta-latency-accuracy/) reruns the shift sweep, the two zoom recipes and both figures on your hardware. The shift plus zoom recipes, the stage timers, memory and the runtime switches come from the extended version of the same notebook at commit `e0131796`.

## Accuracy: What Views Add

Shift views add box AP for every size. The gain is large for the small models, shrinks with size, and has mostly arrived by four views.

| Model   | 1 view | 2 views | 4 views | 6 views | 8 views | Gain at 8 views |
| ------- | ------ | ------- | ------- | ------- | ------- | --------------- |
| Atto    | 30.67  | 33.08   | 33.97   | 34.34   | 34.32   | +3.65 ± 0.14    |
| Femto   | 37.64  | 39.52   | 40.27   | 40.45   | 40.67   | +3.04 ± 0.17    |
| Pico    | 41.65  | 43.01   | 43.81   | 43.98   | 44.08   | +2.42 ± 0.14    |
| Nano    | 48.02  | 49.35   | 50.22   | 50.43   | 50.45   | +2.43 ± 0.10    |
| Small   | 52.82  | 54.17   | 54.68   | 54.80   | 54.94   | +2.12 ± 0.13    |
| Medium  | 54.69  | 55.63   | 56.12   | 56.33   | 56.34   | +1.65 ± 0.05    |
| Large   | 56.56  | 57.42   | 57.78   | 57.82   | 57.87   | +1.31 ± 0.05    |
| XLarge  | 58.69  | 59.57   | 60.02   | 60.06   | 60.20   | +1.51 ± 0.12    |
| 2XLarge | 60.09  | 60.62   | 61.01   | 61.07   | 61.18   | +1.09 ± 0.07    |

Box AP in percent for shift views, with the paired gain over one view and its fold-to-fold standard error.

![Box AP gain over the plain prediction against the number of shift views, one line per model size. The gains generally level off. Atto drops 0.02 AP points from 6 to 8 views. The small models gain about 3 to 3.7 points at 8 views and the large ones about 1 to 1.5. Most of each gain is there by 4 views.](../assets/tta/tta-ap-gain.svg){ loading=lazy }

- **Size:** the gain at eight views falls from +3.65 for Atto to +1.09 for 2XLarge. XLarge sits slightly above the trend.

- **Saturation:** four views give about 84 to 93 percent of the eight-view gain for every size. Going from 4 to 8 adds 0.1 to 0.4 points.

- **Steadiness:** the score of a confident detection moves by a fraction of a point when the object shifts inside a patch. Average score standard deviation across four sub-patch shifts:

    - Atto: 0.097 plain, 0.023 with eight views.
    - Nano: 0.071 plain, 0.018 with eight views.
    - Large: 0.044 plain, 0.012 with eight views.

    For each recipe, the probe selected detections with an unshifted score of at least 0.3, then averaged their score standard deviation on 100 images. For a shifted input, the probe used the highest score among boxes matching the reference class with IoU above 0.6, and used zero for a miss. Each recipe can select a different set of detections. The probe did not count threshold crossings.

## Cost: Latency and Memory

Views cost latency that grows with the model, because a small model is limited by launching its kernels and a large one by its arithmetic. The extra work around the network is small.

| Model   | predict(1 image): 1 view | 4 views | 8 views | 8 views, vs 1 view | predict(8 images): 1 view | 4 views | 8 views |
| ------- | ------------------------ | ------- | ------- | ------------------ | ------------------------- | ------- | ------- |
| Atto    | 5.15                     | 7.76    | 7.39    | 1.4x               | 0.90                      | 2.00    | 3.30    |
| Femto   | 6.51                     | 8.24    | 9.28    | 1.4x               | 1.11                      | 2.47    | 4.37    |
| Pico    | 6.89                     | 8.73    | 10.48   | 1.5x               | 1.26                      | 3.56    | 6.30    |
| Nano    | 5.66                     | 8.63    | 10.59   | 1.9x               | 1.27                      | 3.66    | 6.55    |
| Small   | 6.19                     | 10.74   | 14.84   | 2.4x               | 1.80                      | 5.97    | 10.73   |
| Medium  | 6.80                     | 11.82   | 17.25   | 2.5x               | 2.02                      | 7.13    | 13.53   |
| Large   | 7.86                     | 15.98   | 25.23   | 3.2x               | 2.66                      | 11.99   | 23.19   |
| XLarge  | 10.04                    | 21.76   | 36.29   | 3.6x               | 4.38                      | 16.73   | 32.63   |
| 2XLarge | 11.19                    | 29.96   | 51.77   | 4.6x               | 5.57                      | 25.36   | 49.91   |

Latency per image in milliseconds for shift views on an eager PyTorch predictor. The first four columns are a call with one image, whose views are the batch. The last three are a call with eight images, totaling 8 × V view rows, with time divided by eight.

- **One image in the call:** eight views of Atto cost 1.4 times one view, and eight views of 2XLarge cost 4.6 times. Small models have idle capacity that the extra rows fill.
- **Eight images in the call:** the device is already busy, so the cost per image grows almost with the number of views, 3.7 times for Atto and 9.0 times for 2XLarge at eight views.
- **Zoom costs more per view:** the canvas of a zoomed view is larger. At four views on Nano a call takes 8.6 ms with shifts and 17.1 ms with the zooms of the earlier default recipe, `(0.85, 1.25, 1.5)`.
- **Optimized snapshot:** the historical run measured `model.inference()` at 1.9 to 7.7 ms while repeating one image. Eager timing cycled through distinct images. The cookbook now uses the same image sequence for both.

![Box AP against latency per image, one curve per model size. The left panel is predict with one image with V view rows. The right panel is predict with eight images and 8 × V total view rows, with time divided by eight. Solid curves are 1, 2, 4, 6 and 8 shift views, labelled at 2 and 8. Dashed curves with square markers are the 2-view and 4-view zoom recipes, measured for Nano, Small and Large at one image per call. More views generally increase latency and AP. For one image per call, Atto is faster at 6 views than at 4 and loses 0.02 AP points from 6 to 8.](../assets/tta/tta-ap-latency.svg){ loading=lazy }

**Memory.** The peak extra CUDA memory of one call grows with the rows in flight and stays small. For one image per call it rises from 7 MiB (Atto, 1 view) to 74 MiB at eight views, and from 146 MiB (2XLarge, 1 view) to 1364 MiB at eight views. In the measured shift sweep with eight images per call, peak extra memory leveled off between 0.35 and 1.7 GiB as the scheduler split views across forwards.

**Where the time goes.** At eight views the work around the network is about 2.1 ms per call whatever the model: placing the views 0.17 to 0.20 ms, mapping boxes back 0.47 to 0.50, decoding 0.48 to 0.52 and fusing 0.80 to 0.98. That is 26 percent of an Atto call and 4 percent of a 2XLarge call.

The rest of the cost over plain batching is the larger canvas: V views of one image take 0.2 to 2.0 ms more than a batch of V images up to Medium, and 1.2 to 7.2 ms more for Large to 2XLarge.

## Ablation: Which Views to Use

The same number of views can be shifts, zoomed copies or a mix. The two tabs show the same rows: the accuracy and the latency of one image per call.

=== "AP"

    Box AP in points: the plain row is the absolute AP, every other row is the gain over it.

    | Views | Recipe                | Nano [AP] | Small [AP] | Medium [AP] | Large [AP] |
    | ----- | --------------------- | --------- | ---------- | ----------- | ---------- |
    | 1     | plain                 | 48.02     | 52.82      | 54.69       | 56.56      |
    | 2     | shift                 | +1.33     | +1.35      | +0.94       | +0.86      |
    | 2     | zoom `(1.25,)`        | +2.83     | +2.41      | +1.81       | +1.30      |
    | 4     | shift                 | +2.20     | +1.87      | +1.43       | +1.21      |
    | 4     | zoom, earlier default | +4.02     | +3.11      | +2.58       | +1.96      |
    | 4     | shift + zoom          | +4.28     | +3.46      | +2.73       | +2.05      |
    | 8     | shift                 | +2.43     | +2.12      | +1.65       | +1.31      |
    | 8     | shift + zoom          | +3.97     | +3.15      | +2.59       | +1.95      |

=== "Latency"

    Median time of one call with one image, in milliseconds.

    | Views | Recipe                | Nano [ms] | Small [ms] | Medium [ms] | Large [ms] |
    | ----- | --------------------- | --------- | ---------- | ----------- | ---------- |
    | 1     | plain                 | 5.7       | 6.2        | 6.8         | 7.9        |
    | 2     | shift                 | 7.2       | 8.8        | 9.8         | 11.8       |
    | 2     | zoom `(1.25,)`        | 11.7      | 14.0       | 15.2        | 17.5       |
    | 4     | shift                 | 8.6       | 10.7       | 11.8        | 16.0       |
    | 4     | zoom, earlier default | 17.1      | 21.6       | 25.1        | 30.9       |
    | 4     | shift + zoom          | 16.8      | 21.4       | 25.0        | 30.9       |
    | 8     | shift                 | 10.6      | 14.8       | 17.3        | 25.2       |
    | 8     | shift + zoom          | 23.4      | 29.4       | 35.6        | 44.0       |

The extended run swept Medium with shift views only, so the Medium zoom cells come from the [ablation cookbook](../../cookbooks/tta-ablation-study/) run with `MODEL_SIZE = "Medium"` on the same GPU model, a second Colab instance with a later install of the branch. That run reproduces the Medium shift cells of the main run: gains +0.94, +1.43 and +1.65 in both, plain 6.8 ms in both, and shift latencies of 9.9, 12.2 and 18.3 ms against 9.8, 11.8 and 17.3 ms, up to 6 percent apart.

Standard errors of the paired gains are 0.05 to 0.18 points. The recipes are:

- `zoom=(0.85, 1.25, 1.5)` for the earlier default.

- `shift=2, zoom=(1.25, 1.5)` for shift + zoom.

- `shift=4, zoom=(0.85, 1.15, 1.3, 1.5)` for shift + zoom.

- **Zoom beats shift per view.** At the same view count zoom adds about twice the AP of shifts, +4.02 against +2.20 on Nano at four views. A plausible reason is that a zoomed view shows objects at another scale, while a shift only changes where an object falls inside a patch; this was not tested separately. It is why the default recipe is a zoom recipe.

- **Zoom costs about twice as much.** Four zoom views take 17.1 ms on Nano against 8.6 ms for four shifts, because the canvas is larger. Per millisecond added, shifts buy more AP. At a similar latency zoom is still ahead by 0.05 to 0.4 points: two zoom views on Nano take 11.7 ms for +2.83, and eight shift views take 10.6 ms for +2.43.

- **Mirrored views were tried and dropped.** One mirrored copy added 0.5 to 0.9 points, less than one shifted copy, and mirroring the shifts added 0.0 to 0.4 points over the same number of unmirrored shifts on Nano, Small and Large. The gain was too small for a public option that also splits classes with a left-right meaning (arrows, turn signs).

- **Shift plus zoom is the best four-view recipe, by a little.** It beats the earlier default by 0.09 to 0.35 points at the same latency. The earlier default was the simpler one to state and explain.

- **Zoom-out views add nothing on Medium.** The sweep of single zoom scales gave -0.59 for 0.75, +0.10 for 0.85, +1.27 for 1.1, +1.81 for 1.25 and +2.49 for 1.5, so the 0.85 view of the earlier default costs latency and adds little, and resizing the zoom-out views with antialiasing changed AP by 0.02 or less.

    The gain was still rising at 1.5, which was then the largest scale `TTAConfig` accepted. The later [Medium sweep on a T4](#zoom-range-medium-on-a-t4) measured 1.75 and 2.0, and the gain kept rising (+3.01 and +3.24 against +2.53 at 1.5), so `ZOOM_MAX` is now 2.0.

- **Zoom recipes passed the gate on Medium.** Each beat the same number of shift views by at least 0.3 box AP on every one of folds 1 to 4 (mean +0.83 to +1.41), and raised `RFDETRSegMedium` mask AP by 0.51 to 0.82 over four shift views.

- **More views can lower AP.** Eight shift + zoom views are worse than four on all four sizes (3.97 against 4.28 on Nano, 2.59 against 2.73 on Medium, 1.95 against 2.05 on Large). The fused score is the mean over all views with a missed view counting as 0, so a weak view dilutes a strong one. Stop at four views for zoom recipes.

## Zoom Range Across Sizes on an L4

The same zoom recipes, scored on the full 5000 COCO val2017 images in 5 interleaved folds at threshold 0.001 with one shift, for RF-DETR Nano, Small, Medium and Large. Each cell is box AP in percent, with the gain over the plain prediction in AP points in brackets. The old default is the recipe that was the default through 1.13.2. Large was scored with three recipes only (a dash marks a recipe not run).

| Recipe                            | Views | Nano (AP points gain) | Small (AP points gain) | Medium (AP points gain) | Large (AP points gain) |
| --------------------------------- | ----- | --------------------- | ---------------------- | ----------------------- | ---------------------- |
| plain                             | 1     | 48.03                 | 52.81                  | 54.67                   | 56.56                  |
| `(0.85, 1.25, 1.5)` (old default) | 4     | 52.02 (+3.99)         | 55.91 (+3.10)          | 57.29 (+2.62)           | 58.49 (+1.94)          |
| `(1.5,)`                          | 2     | 51.75 (+3.72)         | 55.82 (+3.01)          | 57.21 (+2.54)           | -                      |
| `(2.0,)`                          | 2     | 52.30 (+4.27)         | 56.51 (+3.70)          | 57.82 (+3.15)           | -                      |
| `(1.25, 1.5)`                     | 3     | 52.42 (+4.39)         | 56.29 (+3.48)          | 57.59 (+2.91)           | -                      |
| `(1.5, 2.0)` (new default)        | 3     | **53.22 (+5.19)**     | **57.07 (+4.26)**      | **58.32 (+3.65)**       | **59.10 (+2.54)**      |

- **The new default is best on every size:** it beats the old default by +1.20 (Nano), +1.16 (Small), +1.03 (Medium) and +0.61 (Large) box AP with one view fewer. The fold-to-fold standard error of each gain over plain is 0.06 to 0.18 AP points.
- **It costs more time per call.** A larger zoom runs on a larger canvas, so one call takes 1.3 to 1.6 times as long as the old default everywhere except Nano at 1 image, where the two are equal.

Median time of the whole `predict` call in milliseconds, not per image: the 8-image rows are the time of one call with eight images. 64 images, 10 warm-up and 50 timed calls, threshold 0.5:

| Model  | Images per call | plain (ms) | old default (ms) | new default (ms) |
| ------ | --------------- | ---------- | ---------------- | ---------------- |
| Nano   | 1               | 17.7       | 57.9             | 56.4             |
| Nano   | 8               | 30.1       | 194.7            | 259.4            |
| Small  | 1               | 18.7       | 62.1             | 83.0             |
| Small  | 8               | 54.0       | 362.0            | 559.3            |
| Medium | 1               | 20.6       | 79.4             | 110.7            |
| Medium | 8               | 75.3       | 518.8            | 766.6            |
| Large  | 1               | 21.3       | 118.0            | 180.0            |
| Large  | 8               | 116.1      | 865.3            | 1388.4           |

Peak CUDA memory allocated during one `predict` call, from `torch.cuda.max_memory_allocated` after a warm-up call, 64-image pool, threshold 0.5. It includes the resident model weights:

| Model  | Images per call | plain (MiB) | old default (MiB) | new default (MiB) |
| ------ | --------------- | ----------- | ----------------- | ----------------- |
| Nano   | 1               | 149         | 192               | 252               |
| Nano   | 8               | 312         | 626               | 908               |
| Small  | 1               | 173         | 247               | 353               |
| Small  | 8               | 456         | 989               | 1516              |
| Medium | 1               | 190         | 283               | 421               |
| Medium | 8               | 550         | 1209              | 1890              |
| Large  | 1               | 218         | 349               | 541               |
| Large  | 8               | 752         | 1631              | 2721              |

- **Memory grows with the larger canvas.** At 8 images per call the new default peaks at 3.6 times the plain call on Large (2721 against 752 MiB) and 2.9 times on Nano (908 against 312 MiB), and at 1.7 times the old default on Large (2721 against 1631 MiB). All values fit an L4's 24 GB with a wide margin.

`RFDETRSegMedium` mask AP over folds 1 to 4 of the same split (1000 images each, mean of the four folds), with the gain over plain in AP points and the fold-to-fold standard error of that gain:

| Recipe                            | Views | Mask AP (%) | Gain (AP points) | Fold SE (AP points) | Box AP (%) |
| --------------------------------- | ----- | ----------- | ---------------- | ------------------- | ---------- |
| plain                             | 1     | 46.19       | 0                | 0                   | 54.76      |
| shift 4                           | 4     | 46.45       | +0.25            | 0.07                | 56.54      |
| `(0.85, 1.25, 1.5)` (old default) | 4     | 47.17       | +0.97            | 0.08                | 57.70      |
| `(1.5, 2.0)` (new default)        | 3     | 47.24       | +1.05            | 0.12                | 58.62      |

- **The new default averaged 0.07 AP points higher on masks and 0.92 points higher on boxes than the old default.** Each fold standard error describes a recipe's gain over plain prediction. Estimating uncertainty in the 0.07-point gap requires the paired differences between the two recipes on each fold. Compared with plain prediction, the new default gained 1.05 mask AP points and 3.86 box AP points.
- `RFDETRSegNano` mask AP over folds 1 to 4 was 41.31 plain, 41.90 for four shifts, 43.28 for the old default and 43.77 for the new default.

Hardware: NVIDIA L4 (Colab) | `rfdetr` 1.13.2 from commit `e04dc38dc` | PyTorch 2.14.1+cu130 | supervision 0.34.0 | faster-coco-eval 1.8.1 | Python not recorded | runs between 2026-12-18 17:46 and 22:57 UTC, resumed after the Colab runtime was reclaimed, so the sizes ran on different L4 instances | the Small plain latency was measured twice (18.7 and 19.4 ms at 1 image, 54.0 and 56.4 ms at 8) and the first run is shown. Large ran later, starting 2026-12-19 08:42 UTC, on another L4 from commit `c232b9a2d` (this branch merged with develop) with supervision 0.34.1 and Python 3.13.18.

The memory rows and the `RFDETRSegMedium` mask rows ran on L4 instances starting 2026-12-19 18:28 and 20:21 UTC (the runtime hung twice earlier, the saved rows were kept and resumed), from commit `a992ac5aa`, with supervision 0.34.1 and Python 3.13.18.

## Zoom Range: Medium on a T4

The first release limited zoom to 1.5, where the gain was still rising. This run raised the limit to 2.0 in the worker only and scored zoom recipes on RF-DETR Medium, on 2500 seeded COCO val2017 images in 5 interleaved folds at threshold 0.001 with one shift. The gain is over the plain prediction on the same images, with the fold-to-fold standard error. The run time is the whole scoring loop at 8 images per call, not the latency of one call.

| Recipe                     | Views | Box AP (%) | Gain (AP points) | Fold SE (AP points) | Run time (s) |
| -------------------------- | ----- | ---------- | ---------------- | ------------------- | ------------ |
| plain                      | 1     | 54.17      | 0                | 0                   | 108          |
| `(0.85, 1.25, 1.5)`        | 4     | 56.88      | +2.72            | 0.15                | 683          |
| `(1.5,)`                   | 2     | 56.69      | +2.53            | 0.06                | 399          |
| `(1.75,)`                  | 2     | 57.18      | +3.01            | 0.18                | 525          |
| `(2.0,)`                   | 2     | 57.40      | +3.24            | 0.22                | 671          |
| `(1.25, 1.5)`              | 3     | 57.16      | +2.99            | 0.16                | 589          |
| `(1.5, 1.75)`              | 3     | 57.81      | +3.65            | 0.18                | 785          |
| `(1.25, 1.5, 1.75)`        | 4     | 57.85      | +3.68            | 0.20                | 953          |
| `(1.5, 2.0)` (new default) | 3     | 57.92      | +3.75            | 0.07                | 920          |

- **Larger zooms pay:** a single zoom gains +2.53 at 1.5, +3.01 at 1.75 and +3.24 at 2.0, with the same sign on every fold.
- **0.85 adds cost, not AP:** `(1.25, 1.5)` with three views beats the four-view recipe that was the default.
- **Cost:** larger zooms run on larger canvases, so the new default takes longer than the old four-view recipe (920 s against 683 s for the scoring loop).
- **Only Medium was measured**, with box AP; mask AP for zoom scales above 1.5 was not.

Hardware: Tesla T4 (Colab) | `rfdetr` 1.13.2 from commit `c8b83a4c6` | PyTorch 2.14.1+cu130 | supervision 0.34.0 | run started 2026-12-18 14:19 UTC.

## Fusion Comparison

The earlier fusion of `rfdetr` 1.13.0 and the current one were run on the same model, recipes and images, changing only the fusion step. The earlier one reproduced the Nano cells of the ablation table above.

| Views | Recipe                | Nano box AP, 1.13.0 | Nano box AP, current | Seg Nano mask AP, 1.13.0 | Seg Nano mask AP, current |
| ----- | --------------------- | ------------------- | -------------------- | ------------------------ | ------------------------- |
| 2     | zoom `(1.25,)`        | 50.85               | 50.86                | 44.17                    | 44.20                     |
| 4     | shift                 | 50.22               | 50.23                | 42.93                    | 42.90                     |
| 4     | zoom, earlier default | 52.04               | 52.02                | 44.48                    | 44.50                     |

AP in points at confidence threshold 0.001: box AP on 5000 COCO val2017 images, mask AP on 1000 of them. The plain prediction, which fuses nothing, scores 48.02 box AP on Nano and 42.54 mask AP on Seg Nano.

- **Box AP:** Nano differs by at most 0.02 points. The fold-to-fold standard error of that difference is 0.02 points or less.
- **Mask AP:** Seg Nano differs by at most 0.04 points. No standard error was computed for it.
- **AP50:** box AP50 of Nano is 0.02 to 0.09 points lower with the current fusion, with no standard error computed.

## Should You Use a Larger Model Instead?

For a single image per call, usually yes. At one image per call and at eight, no smaller model with views is both faster and more accurate than a larger model without them. At one image per call, for example:

- Plain Femto (37.64 AP, 6.5 ms) beats Atto with eight views (34.32 AP, 7.4 ms).
- Plain Small (52.82 AP, 6.2 ms) beats Nano with shift + zoom at four views (52.30 AP, 16.8 ms).
- Plain XLarge (58.69 AP, 10.0 ms) beats Large with the earlier default zooms (58.53 AP, 30.9 ms).

For one image per call, plain Nano (48.02 AP, 5.66 ms) is faster and more accurate than plain Femto and Pico. The other seven plain models form the latency and accuracy frontier up to plain 2XLarge. At eight images per call, all nine plain models lie on the frontier. In both panels, only 2XLarge with shift views extends the frontier beyond plain 2XLarge, reaching 61.18 AP at eight views.

That result was measured on a GPU where a small forward pass is limited by kernel launches, which flatters a larger model. On a GPU limited by arithmetic, or on a CPU, a larger model costs more and the comparison can change; it was not measured here.

## Runtime Switches

RF-DETR already calls `torch.set_float32_matmul_precision("high")` on import. Compared with explicitly setting precision to `"highest"`, the `"high"` setting allowed TF32 matrix multiplies and sped the calls up 1.21 to 1.45 times for Nano, Small and Large, at one and four shift views and at one and eight images per call. Box AP on the first 1000 images changed by at most 0.08 points in either direction (Nano 1 view 50.62 to 50.58, Large 1 view 58.60 to 58.68). cuDNN autotuning (`torch.backends.cudnn.benchmark`) added nothing on top. Check AP on your own data before changing these process-wide settings.

## Conclusions and Suggestions

- **Use TTA when the model size is fixed.** Offline labeling, evaluation, a model already at the largest size, or a case where a score that swings across the threshold is the problem. For a latency-limited service, a larger model gives more AP for the same time.

- **Start with `TTAConfig()`.** The measured recipes:

    - `TTAConfig()`: on an L4 it added 5.19 (Nano), 4.26 (Small), 3.65 (Medium) and 2.54 (Large) points over the plain prediction (see [Zoom Range Across Sizes](#zoom-range-across-sizes-on-an-l4)). It costs more than the earlier four-view recipe on Small, Medium and Large; on Nano at one image per call the two took the same time (56.4 against 57.9 ms). For one image per call a call took 3.2 (Nano) to 8.5 (Large) times as long as the plain call on the L4, against 3.3 to 5.5 times for the old default.
    - `zoom=(0.85, 1.25, 1.5)`, the earlier recipe: added 2.0 to 4.0 points on Nano, Small and Large for 3.0 to 3.9 times the latency of one plain call on the RTX PRO 6000.
    - `TTAConfig(zoom=(1.25,))`: the cheaper step, +1.3 to +2.8 points for 2.1 to 2.3 times the latency of one plain call on the RTX PRO 6000.

- **Measure steadiness at your threshold.** The study reports score spread for detections selected separately by each shift recipe. Measure threshold crossings on matched detections if those crossings affect your use case.

- **Do not go past four views.** Four shift views give about 84 to 93 percent of the eight-view gain, and eight shift + zoom views are worse than four.

- **Re-tune the threshold.** Fused scores are lower than single-view ones. Pick `threshold` with TTA on.

- **Measure on your hardware.** Run the [cookbook](../../cookbooks/tta-latency-accuracy/) with your device, and compare against the next larger model before committing.

## What Is Not Established

- Behavior on a CPU or MPS, where views are not batched. The sweep ran on an RTX PRO 6000, the zoom-range tables on an L4 and a T4, and the canvas comparison on a T4 and an A100.
- The shift sweep, ablation, cost and memory figures of the RTX PRO 6000 run with the current fusion. Their AP outside the [fusion comparison](#fusion-comparison), which covers three recipes of 2 and 4 views on Nano and Seg Nano, comes from an earlier fusion that matched each detection against the highest-scoring member of a group. The L4 and T4 sections used the current fusion.
- Zoom and shift + zoom recipes for XLarge and 2XLarge, and mask AP for segmentation sizes other than Nano and Medium.
- The default recipe `(1.5, 2.0)` for Atto, Femto, Pico, XLarge and 2XLarge, mask AP for zoom scales above 1.5 on segmentation sizes other than Nano and Medium, and scales above 2.0.
- A comparison with the sequential shift implementation that `develop` had before batching, and a padded zero-offset control that separates the effect of the larger canvas from the effect of the shift.
- Accuracy on fine-tuned datasets. All AP numbers are the pretrained COCO checkpoints on COCO val2017.

## Run Details

Hardware: NVIDIA RTX PRO 6000 Blackwell Server Edition (Colab) | `rfdetr` 1.13.0.dev0 at commit `e0131796` | `rfdetr_plus` 1.3.0 | PyTorch 2.14.1+cu130 | supervision 0.32.1 | faster-coco-eval 1.8.1 | Python 3.13.16 | run started 2026-11-24 23:05 UTC | box AP on 5000 COCO val2017 images at threshold 0.001 in 5 folds, latency at threshold 0.5, median of 50 timed calls after 10 warm-up calls, eager PyTorch FP32 path with `RFDETRInference` on the live model.

Medium zoom cells of the ablation table: NVIDIA RTX PRO 6000 Blackwell Server Edition (Colab) | `rfdetr` 1.13.0.dev0 from the `feat/tta-followup` branch, commit not recorded | PyTorch 2.14.1+cu130 | supervision 0.32.2 | faster-coco-eval 1.8.1 | Python 3.13.16 | run started 2026-11-25 21:43 UTC | same protocol as above; the mask AP run on `RFDETRSegMedium` used folds 1 to 4.

Canvas comparison on the T4: Tesla T4 (Colab) | `rfdetr` 1.13.0, commit not recorded | PyTorch 2.14.1+cu130 | supervision 0.32.3 | faster-coco-eval 1.8.1 | Python 3.13.16 | run started 2026-12-04 23:40 UTC | latency only, at threshold 0.5 on 64 COCO val2017 images, median over 3 rounds of the median of 50 timed calls after 10 warm-up calls, eager PyTorch FP32 path with `RFDETRInference` on the live model; the notebook of this comparison is not part of the repository.

Canvas comparison on the A100: NVIDIA A100-SXM4-80GB (Colab) | `rfdetr` 1.13.0, commit not recorded | PyTorch 2.14.1+cu130 | supervision 0.32.3 | faster-coco-eval 1.8.1 | Python 3.13.16 | run started 2026-12-04 16:49 UTC | box AP on 5000 COCO val2017 images at threshold 0.001, latency protocol and notebook status as in the T4 line above.

Fusion comparison: NVIDIA RTX PRO 6000 Blackwell Server Edition (Colab) | `rfdetr` with the current fusion at commit `d173997a`, which reports 1.13.0 | `supervision` `develop` at commit `7983e3be`, which reports 0.32.3 | PyTorch 2.14.1+cu130 | faster-coco-eval 1.8.1 | Python 3.13.16 | run started 2026-12-07 10:08 UTC | threshold 0.001, 5000 box images, 1000 mask images, eager PyTorch FP32 path with `RFDETRInference` on the live model; the notebook of this comparison is not part of the repository.
