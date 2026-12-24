--8<-- "docs/snippets/migrate-predict.md"

For one image, you get a Supervision `Detections` object. Drop the trailing `[0]` from the prediction call. If you use `sv.Detections.from_ultralytics(result)`, pass `detections` to your tracker or annotator and skip the conversion.

## Update class filters

Keep your box coordinates in pixels as `[x_min, y_min, x_max, y_max]`. Change any filters that use class IDs. With the pretrained COCO weights, the ID for `dog` changes from 16 to 18 and the ID for `person` changes from 0 to 1. You can't add a fixed offset. Filter by name instead.

```python
dogs = detections[detections.data["class_name"] == "dog"]
print(dogs.xyxy)
```

If you read frames with OpenCV, convert BGR to RGB before calling `model.predict()`. You can skip this conversion with the RF-DETR video reader below.

## Reuse your dataset

If you trained YOLO with `data="traffic/data.yaml"`, pass `dataset_dir="traffic"` to RF-DETR. Keep your splits and the zero-based class IDs in your [YOLO labels](../../learn/train/dataset-formats.md#yolo-format). RF-DETR reads only the images directly inside each split's image folder. Move images and labels out of subfolders, and replace a `.txt` image list or a list of folders with one folder per split. Check that `data.yaml` declares `names` (a list or an ID-to-name mapping), that its image paths point inside `traffic/` and that each split has a matching label directory.
