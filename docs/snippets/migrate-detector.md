Skip training if you only need COCO classes. For custom classes, install the training dependencies and replace `traffic` with your dataset directory.

```bash
pip install "rfdetr[train]"
```

```python
from rfdetr import RFDETRSmall

if __name__ == "__main__":
    model = RFDETRSmall()
    model.train(dataset_dir="traffic", epochs=20, batch_size=2, output_dir="runs/traffic")
```

To run your [best checkpoint](../../learn/train/index.md#result-checkpoints) in the camera and export examples, replace `model = RFDETRSmall()` with this code.

```python
from rfdetr import RFDETR

model = RFDETR.from_checkpoint("runs/traffic/checkpoint_best_total.pth")
```

## Run a camera feed

For a webcam, video file or RTSP stream, wrap your model in `RFDETRInference`. If Ultralytics is installed in this environment, skip the install command below: Ultralytics already provides OpenCV, which is all that webcams, video files and RTSP streams need (screen capture also needs `mss`, and YouTube needs `yt-dlp`). Otherwise, install the stream dependencies.

```bash
pip install "rfdetr[stream]"
```

```python
from contextlib import closing

from rfdetr import RFDETRInference, RFDETRSmall

model = RFDETRSmall()
predictor = RFDETRInference(model)
with closing(predictor.predict(0, stream=True, threshold=0.5)) as results:
    for detections in results:
        print(detections.data["class_name"].tolist())
```

Replace `0` with the path to a recorded clip to compare both detectors on the same frames. [Streaming](../../learn/inference/videos-and-streams.md) yields one result at a time and releases the capture when you leave the `with` block (a blocked read releases it once the read returns).

## Export and verify the replacement

Build a fresh [ONNX export](../../exports/basics.md). Use the RF-DETR predictor to handle preprocessing and box decoding for the exported model.

```bash
pip install "rfdetr[onnx]"
```

```python
from rfdetr import RFDETRInference, RFDETRSmall

model = RFDETRSmall()
onnx_path = model.export()
predictor = RFDETRInference(onnx_path)
detections = predictor.predict("dog.jpg", threshold=0.5)
print(detections.data["class_name"].tolist())
```

Test on your target device before deployment.

1. Run the same images through native RF-DETR and ONNX. Compare class names, box locations and scores. Include an image with no target objects.
2. Compare both detectors on a held-out split. Tune the confidence threshold for each on validation data first. Check precision and recall for the classes your application uses.
3. Warm up both detectors, then [measure latency](../../learn/speed/index.md) on the same clip at the same batch size. Include preprocessing and box decoding. For live video, also track dropped frames and the delay from capture to result.
