---
description: Deploy fine-tuned RF-DETR detection and segmentation models to Roboflow for cloud inference, edge hardware, and multi-step vision workflows.
---

# Deploy a Trained RF-DETR Model

!!! tip "Key Takeaways"

    - Deploy fine-tuned RF-DETR models to Roboflow with a single `deploy_to_roboflow()` call
    - Supports both detection and segmentation model deployment
    - Roboflow serves deployed models in the cloud, on edge hardware, or on NVIDIA Jetson
    - Run the same fine-tuned checkpoint locally with `RFDETRInference`

You can deploy a fine-tuned RF-DETR model to Roboflow.

Deploying to Roboflow allows you to create multi-step computer vision applications that run both in the cloud and your own hardware.

Install the Roboflow SDK with `pip install "rfdetr[train]"` before deploying your model.

Use `from_checkpoint()` to restore the saved model configuration, including a rectangular training resolution such as `(384, 672)` in `(height, width)` order.

- If an older checkpoint has `args` but lacks `model_config`, pass the original settings to `from_checkpoint()`, including `resolution=Resolution(height=384, width=672)`, or `resolution=(384, 672)` before 1.15.0, for this example.
- If it lacks both, use the original model class and training settings, for example `RFDETRSmall(pretrain_weights="<path/to/checkpoint>", resolution=Resolution(height=384, width=672))`. This restores the weights only. For deployment with the original class names, use a best checkpoint from the same run that includes them.

=== "Object Detection"

    ```python
    from rfdetr import RFDETRSmall

    model = RFDETRSmall.from_checkpoint("<path/to/checkpoint_best_total.pth>")
    model.deploy_to_roboflow(
        workspace="<your-workspace>",
        project_id="<your-project-id>",
        api_key="<YOUR_API_KEY>",
    )
    ```

=== "Image Segmentation"

    ```python
    from rfdetr import RFDETRSegSmall

    model = RFDETRSegSmall.from_checkpoint("<path/to/checkpoint_best_total.pth>")
    model.deploy_to_roboflow(
        workspace="<your-workspace>",
        project_id="<your-project-id>",
        api_key="<YOUR_API_KEY>",
    )
    ```

Above, set your Roboflow Workspace ID, the ID of the project to which you want to upload your model, and your Roboflow API key. By default the model is deployed to the project's latest dataset version; pass `version=<number>` to target a specific one. A project with no generated versions falls back to version `1`, for which the Roboflow SDK raises its usual error.

- [Learn how to find your Workspace and Project ID.](https://docs.roboflow.com/developer/authentication/workspace-and-project-ids)
- [Learn how to find your API key.](https://docs.roboflow.com/developer/authentication/find-your-roboflow-api-key)

Roboflow then serves your model for multi-step computer vision applications in the cloud and on your own hardware, including NVIDIA Jetson.

To run inference on the deployed model in the cloud, follow the [Serverless Cloud API guide](https://docs.roboflow.com/deployment/roboflow-cloud/serverless-api), using your project's model ID and version.

To run the same fine-tuned checkpoint locally, load it with `RFDETRInference`:

```python
from rfdetr import RFDETRInference

predictor = RFDETRInference("<path/to/checkpoint_best_total.pth>")
detections = predictor.predict("https://media.roboflow.com/dog.jpeg", threshold=0.5)
```

See [Run Inference](inference/index.md) for compiled predictors, exported models, and runtime options.
