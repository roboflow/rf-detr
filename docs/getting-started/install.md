---
description: Install RF-DETR via pip, uv, or from source. Set up a development environment for contributing to Roboflow's real-time detection transformer.
---

# Installation

Welcome to RF-DETR! This guide will help you install and set up RF-DETR for your projects. Whether you're a developer looking to contribute or an end-user ready to start using RF-DETR, we've got you covered.

## Installation Methods

RF-DETR supports several installation methods. Choose the option which best fits your workflow.

--8<-- "docs/snippets/license-rfdetr.md"

!!! example "Installation"

    === "pip (recommended)"

        The easiest way to install RF-DETR is using `pip`. This method is recommended for most users.

        ```bash
        pip install rfdetr
        ```

    === "uv"

        If you are using `uv`, you can install RF-DETR using the following command:

        ```bash
        uv pip install rfdetr
        ```

        For `uv` projects, you can also use:

        ```bash
        uv add rfdetr
        ```

    === "Source Archive"

        To install the latest development version of RF-DETR from source without cloning the full repository, run the command below.

        ```bash
        pip install https://github.com/roboflow/rf-detr/archive/refs/heads/develop.zip
        ```

This release requires PyTorch 2.5.0 or newer and TorchVision 0.20.0 or newer. On macOS, the standard PyPI install for this release needs an Apple silicon Python interpreter because PyTorch stopped publishing Intel macOS wheels after 2.2.2.

## Dev Environment

If you plan to contribute to RF-DETR or modify the codebase locally, set up a local development environment using the steps below.

!!! example "Development Setup"

    === "virtualenv"

        ```bash
        # Clone the repository and navigate to the root directory
        git clone --depth 1 -b develop https://github.com/roboflow/rf-detr.git
        cd rf-detr

        # Set up a Python virtual environment with a specific Python version (e.g., 3.11)
        python3.11 -m venv venv

        # Activate the virtual environment
        source venv/bin/activate

        # Upgrade pip
        pip install --upgrade pip

        # Install the package in development mode
        pip install -e "."
        ```

    === "uv"

        ```bash
        # Clone the repository and navigate to the root directory
        git clone --depth 1 -b develop https://github.com/roboflow/rf-detr.git
        cd rf-detr

        # Pin Python version (optional but recommended)
        uv python pin 3.11

        # Sync environment (creates .venv, installs pinned Python, and installs dependencies)
        uv sync

        # Install the package in development mode with the extras used for training and tests.
        # `--all-extras` cannot resolve: some extras conflict (for example `executorch` with `tflite`).
        uv pip install -e ".[train,augment,cli,visual,data]" --group tests
        ```

## Optional Extras

RF-DETR provides several optional extras for additional functionality:

<!-- Keep in sync with `[project.optional-dependencies]` in pyproject.toml. When you add, remove or rename an extra, or change what it installs or where it works (Python version, platform, hardware), update both. -->

| Extra                 | Install command                                         | Purpose                                                                                                                                                                                                                                                             |
| --------------------- | ------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `train`               | `pip install "rfdetr[train]"`                           | Training dependencies (PyTorch Lightning, etc.)                                                                                                                                                                                                                     |
| `cuda`                | `pip install --no-build-isolation "rfdetr[train,cuda]"` | Optional NVIDIA FP8 training; Linux x86-64, CUDA build prerequisites required. See [advanced setup](../learn/train/advanced.md#fp8-training-on-nvidia-cuda).                                                                                                        |
| `loggers`             | `pip install "rfdetr[loggers]"`                         | Experiment tracking (TensorBoard, W&B, MLflow, ClearML)                                                                                                                                                                                                             |
| `onnx`                | `pip install "rfdetr[onnx]"`                            | ONNX export                                                                                                                                                                                                                                                         |
| `tflite`              | `pip install "rfdetr[tflite]"`                          | TFLite export (Python 3.12 only)                                                                                                                                                                                                                                    |
| `litert`              | `pip install "rfdetr[litert]"`                          | LiteRT export (.tflite straight from PyTorch via litert-torch, no ONNX step)                                                                                                                                                                                        |
| `executorch`          | `pip install "rfdetr[executorch]"`                      | ExecuTorch export (.pte)                                                                                                                                                                                                                                            |
| `executorch-tensorrt` | `pip install "rfdetr[executorch-tensorrt]"`             | ExecuTorch export (.pte) with `backend="tensorrt"` for NVIDIA GPUs (Linux, Python 3.11 to 3.14, NVIDIA Ampere or newer GPU; validated on x86-64, aarch64 untested); cannot share an environment with `executorch`                                                   |
| `coreml`              | `pip install "rfdetr[coreml]"`                          | Native CoreML export (.mlpackage; macOS only)                                                                                                                                                                                                                       |
| `tensorrt`            | `pip install "rfdetr[tensorrt]"`                        | TensorRT inference (tensorrt, polygraphy, onnxruntime-gpu, plus onnx and onnxconverter-common to cast the graph to FP16 on TensorRT 11+; pycuda lives in `tensorrt-bench`)                                                                                          |
| `augment`             | `pip install "rfdetr[augment]"`                         | Custom CPU (Albumentations) + GPU (Kornia) augmentations                                                                                                                                                                                                            |
| `lora`                | `pip install "rfdetr[lora]"`                            | LoRA fine-tuning with PEFT, and loading a checkpoint trained with `backbone_lora=True`                                                                                                                                                                              |
| `visual`              | `pip install "rfdetr[visual]"`                          | Visualization utilities (matplotlib, pandas, seaborn)                                                                                                                                                                                                               |
| `cli`                 | `pip install "rfdetr[train,cli]"`                       | CLI with typed argument parsing (jsonargparse); `cli` has no Lightning, so install it together with `train`                                                                                                                                                         |
| `plus`                | `pip install "rfdetr[plus]"`                            | Atto, Femto, Pico (these three need `rfdetr_plus>=1.2.0`), XLarge and 2XLarge detection models ([PML 1.0](https://github.com/roboflow/rf-detr_plus/blob/main/LICENSE): commercial use included on Roboflow; commercial self-hosting requires the Enterprise add-on) |
| `stream`              | `pip install "rfdetr[stream]"`                          | Video, webcam, YouTube and screen sources (OpenCV, mss, yt-dlp)                                                                                                                                                                                                     |
| `data`                | `pip install "rfdetr[data]"`                            | WebDataset streaming reader (`dataset_file="webdataset"`)                                                                                                                                                                                                           |
| `openvino`            | `pip install "rfdetr[openvino]"`                        | OpenVINO export                                                                                                                                                                                                                                                     |
| `coreai`              | `pip install "rfdetr[coreai]"`                          | Core AI export (.aimodel); Python 3.11 to 3.14 on macOS arm64 or Linux x86-64; running the file needs the Core AI runtime of iOS, iPadOS or macOS 27                                                                                                                |
| `tensorrt-bench`      | `pip install "rfdetr[tensorrt-bench]"`                  | `pycuda` for async TensorRT benchmarking; builds from source and needs the CUDA toolkit headers                                                                                                                                                                     |
| `xla`                 | `pip install "rfdetr[train,xla]"`                       | PyTorch/XLA backend for TPU training (a real TPU also needs `torch_xla[tpu]`); Linux x86-64, Python 3.11 to 3.13; pins `torch` 2.9, so it cannot share an environment with `executorch` or `executorch-tensorrt`                                                    |

## Additional Notes

- Ensure you have Python 3.11 or higher installed.
- For development, it is recommended to use a virtual environment to avoid conflicts with other packages.
- **Augmentation extras:**
    - Training uses torchvision-native default augmentations with `pip install "rfdetr[train]"`.
    - Custom Albumentations CPU configs and Kornia GPU augmentation both require `pip install "rfdetr[train,augment]"`.
- **Version limits:**
    - `rfdetr[tensorrt]` installs TensorRT below 11.5 (`tensorrt>=8.6.1,<11.5`).
    - `rfdetr[executorch-tensorrt]` on Linux aarch64 needs glibc 2.39 or newer, because the Torch-TensorRT 2.15 wheels for that architecture are built for `manylinux_2_39`.
- If you encounter any issues during installation, refer to the [troubleshooting](#troubleshooting) section or open an issue on the [GitHub repository](https://github.com/roboflow/rf-detr).

## Troubleshooting

If you encounter any issues during installation, here are some common solutions:

- **Permission Issues**: Use `pip install --user rfdetr` to install the package for your user only.
- **Dependency Conflicts**: Use a virtual environment to isolate the installation.
- **Python Version**: Ensure you are using Python 3.11 or higher.
