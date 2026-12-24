# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for how ``predict()`` prepares images: conversion, range checks, resize and device transfer."""

import io
import struct
import zlib
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import PIL.Image
import PIL.ImageOps
import pytest
import requests
import supervision as sv
import torch
import torchvision.transforms.functional as F  # noqa: N812
from pytest_mock import MockerFixture

from rfdetr import RFDETRInference
from rfdetr._prediction import core, pipelines
from rfdetr._prediction import decode as decode_module
from rfdetr.detr import RFDETR
from tests._exif import move_exif_after_pixels
from tests._markers import _requires_cuda
from tests.inference.helpers import _DummyRFDETR, _FakeResponse, _png_bytes, _record_model_inputs

#: Zero mean and unit std for three channels, what a patched ``_normalization_tensors`` returns.
_UNIT_NORMALIZATION = (torch.zeros(3, 1, 1), torch.ones(3, 1, 1))


def _save_oriented_photo(target: Path | io.BytesIO, image_format: str, orientation: int) -> None:
    """Save a 29 x 17 image whose every pixel differs, tagged with ``orientation`` as a phone tags a turned photo.

    Examples:
        >>> encoded = io.BytesIO()
        >>> _save_oriented_photo(encoded, "PNG", orientation=6)
        >>> with PIL.Image.open(encoded) as image:
        ...     print(image.size, image.getexif()[0x0112])
        (29, 17) 6
    """
    rgb = ((np.arange(17 * 29 * 3).reshape(17, 29, 3) * 37 + 13) % 256).astype(np.uint8)
    exif = PIL.Image.Exif()
    exif[0x0112] = orientation
    PIL.Image.fromarray(rgb).save(target, format=image_format, exif=exif.tobytes())


def _predict_model_inputs(source: Any, include_source_image: bool = False) -> torch.Tensor:
    """Return the one batch the model receives when a fresh dummy model predicts ``source``.

    Args:
        source: Anything ``predict()`` accepts that forms a single batch.
        include_source_image: Whether ``predict()`` also keeps the source image in the detections.

    Returns:
        The model-input batch, ``(batch, 3, resolution, resolution)``.

    Examples:
        >>> _predict_model_inputs(np.zeros((17, 29, 3), dtype=np.uint8)).shape
        torch.Size([1, 3, 28, 28])
    """
    model = _DummyRFDETR()
    model_module = model.model.model
    assert model_module is not None
    model_inputs: list[torch.Tensor] = []
    with model_module.register_forward_pre_hook(_record_model_inputs(model_inputs)):
        model.predict(source, include_source_image=include_source_image)
    assert len(model_inputs) == 1
    return model_inputs[0]


class TestPredictImagePinning:
    """``predict()`` should pin CPU-resident image tensors before an accelerator transfer.

    A pageable-memory ``.to(device)`` copy onto CUDA is meaningfully slower than a pinned-memory one because the CUDA
    driver has to pin the source buffer itself first. But ``_pinned_copy`` only accepts CPU tensors: a caller who
    already placed the input tensor on the model's own accelerator (a legitimate use of the tensor-input path, e.g. to
    skip a host round-trip) must never have that tensor routed through ``_pinned_copy``, and a CPU-only target device
    gets no benefit from pinning at all.
    """

    def test_cpu_tensor_inputs_transfer_pinned_buffers_to_cuda_non_blocking(self, mocker: MockerFixture) -> None:
        """Every CPU input transfers its own pinned buffer to CUDA and reaches the model boundary.

        The pinning call returns a different tensor, so this catches the regression where ``predict()`` pins an input
        but transfers the original pageable tensor instead. CUDA allocation is intercepted so this dispatch contract
        also runs in CPU-only CI; the separate value-parity test exercises the real CUDA transfer.
        """
        model = _DummyRFDETR()
        model.model.device = torch.device("cuda", 0)
        source_tensors = [torch.zeros(3, 48, 64), torch.ones(3, 48, 64)]
        pinned_tensors = [
            torch.full_like(source_tensors[0], 0.25),
            torch.full_like(source_tensors[1], 0.75),
        ]
        transferred_tensors = [
            torch.full_like(source_tensors[0], 0.125),
            torch.full_like(source_tensors[1], 0.875),
        ]
        real_to = torch.Tensor.to
        real_tensor = torch.tensor
        pinned_inputs: list[torch.Tensor] = []
        constructed_tensors: list[torch.Tensor] = []
        cuda_transfer_sources: list[torch.Tensor] = []
        model_inputs: list[torch.Tensor] = []

        def pin_spy(self: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
            """Return the distinct pseudo-pinned buffer paired with a source tensor.

            Examples:
                This test-local closure requires its enclosing tensors.
                >>> pin_spy(source_tensors[0])  # doctest: +SKIP
            """
            if any(self is constructed for constructed in constructed_tensors):
                return self
            source_index = next(
                (index for index, source_tensor in enumerate(source_tensors) if self is source_tensor),
                None,
            )
            assert source_index is not None, "only an original input tensor may be pinned"
            pinned_inputs.append(self)
            return pinned_tensors[source_index]

        def to_spy(self: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
            """Return a distinct pseudo-CUDA buffer for each pinned transfer source.

            Examples:
                This test-local closure requires its enclosing tensors.
                >>> to_spy(pinned_tensors[0], torch.device("cuda"), non_blocking=True)  # doctest: +SKIP
            """
            if any(self is constructed for constructed in constructed_tensors):
                return self
            if args and isinstance(args[0], torch.device) and args[0].type == "cuda":
                cuda_transfer_sources.append(self)
                transfer_index = next(
                    (index for index, pinned_tensor in enumerate(pinned_tensors) if self is pinned_tensor),
                    None,
                )
                if transfer_index is not None:
                    assert kwargs.get("non_blocking") is True
                    return transferred_tensors[transfer_index]
                return self
            return real_to(self, *args, **kwargs)

        def tensor_spy(data: object, **kwargs: object) -> torch.Tensor:
            """Redirect CUDA target-size construction to CPU and remember it, so the image spies let it through.

            Examples:
                This test-local closure requires the captured real tensor constructor.
                >>> tensor_spy([[48, 64]], device=torch.device("cuda"))  # doctest: +SKIP
            """
            device = kwargs.get("device")
            if isinstance(device, torch.device) and device.type == "cuda":
                kwargs["device"] = torch.device("cpu")
            constructed = real_tensor(data, **kwargs)
            constructed_tensors.append(constructed)
            return constructed

        model_module = model.model.model
        assert model_module is not None
        mocker.patch.object(core, "_pinned_copy", pin_spy)
        mocker.patch.object(torch.Tensor, "to", to_spy)
        mocker.patch.object(torch, "tensor", tensor_spy)
        with model_module.register_forward_pre_hook(_record_model_inputs(model_inputs)):
            model.predict(source_tensors)

        assert len(pinned_inputs) == len(source_tensors)
        assert all(pinned_input is source_tensor for pinned_input, source_tensor in zip(pinned_inputs, source_tensors))
        assert len(cuda_transfer_sources) == len(pinned_tensors)
        assert all(
            cuda_transfer_source is pinned_tensor
            for cuda_transfer_source, pinned_tensor in zip(cuda_transfer_sources, pinned_tensors)
        )
        assert len(model_inputs) == 1
        captured_batch = model_inputs[0].cpu()
        expected_batch = torch.stack(
            [
                (
                    torch.full((3, model.model.resolution, model.model.resolution), value)
                    - torch.tensor(model.means)[:, None, None]
                )
                / torch.tensor(model.stds)[:, None, None]
                for value in (0.125, 0.875)
            ]
        )
        torch.testing.assert_close(captured_batch, expected_batch)

    @pytest.mark.gpu
    def test_pinned_non_blocking_transfer_preserves_values(self) -> None:
        """Pinning + non_blocking must not change the transferred values versus a plain, blocking .to()."""
        torch.manual_seed(0)
        source = torch.rand(3, 48, 64)
        device = torch.device("cuda", 0)

        plain = source.to(device)
        pinned = source.pin_memory().to(device, non_blocking=True)
        torch.cuda.synchronize()

        assert torch.equal(plain, pinned)

    def test_target_sizes_reach_cuda_from_pinned_memory_non_blocking(self, mocker: MockerFixture) -> None:
        """The source sizes cross to CUDA from a pinned buffer without waiting, as the images do.

        A pageable copy would make the host wait for the transfer before the forward pass is queued. CUDA allocation is
        intercepted so this runs in CPU-only CI.
        """
        model = _DummyRFDETR()
        model.model.device = torch.device("cuda", 0)
        real_to = torch.Tensor.to
        real_tensor = torch.tensor
        pinned_sizes: list[list[list[int]]] = []
        size_transfers: list[tuple[list[list[int]], object]] = []

        def tensor_spy(data: object, **kwargs: object) -> torch.Tensor:
            """Build tensors meant for CUDA on the CPU instead."""
            if isinstance(kwargs.get("device"), torch.device) and kwargs["device"].type == "cuda":
                kwargs["device"] = torch.device("cpu")
            return real_tensor(data, **kwargs)

        def pin_spy(self: torch.Tensor) -> torch.Tensor:
            """Record pinning the batch's ``(1, 2)`` integer sizes tensor and return it unchanged."""
            if self.dtype == torch.int64 and self.shape == (1, 2):
                pinned_sizes.append(self.tolist())
            return self

        def to_spy(self: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
            """Record CUDA transfers of the batch's sizes tensor and keep every CUDA-bound tensor on the CPU."""
            if args and isinstance(args[0], torch.device) and args[0].type == "cuda":
                if self.dtype == torch.int64 and self.shape == (1, 2):
                    size_transfers.append((self.tolist(), kwargs.get("non_blocking")))
                return self
            return real_to(self, *args, **kwargs)

        mocker.patch.object(torch, "tensor", tensor_spy)
        mocker.patch.object(core, "_pinned_copy", pin_spy)
        mocker.patch.object(torch.Tensor, "to", to_spy)
        model.predict(np.full((17, 29, 3), 127, dtype=np.uint8))

        assert pinned_sizes == [[[17, 29]]]
        assert size_transfers == [([[17, 29]], True)]

    @pytest.mark.gpu
    def test_already_cuda_tensor_input_is_not_pinned(self, mocker: MockerFixture) -> None:
        """A tensor the caller already placed on the accelerator must never be routed through _pinned_copy().

        The batch's source sizes are still built on the CPU and pinned before they cross to CUDA, so the spy records
        every receiver and pins it for real instead of refusing every call.
        """
        model = _DummyRFDETR()
        model.model.device = torch.device("cuda", 0)
        tensor = torch.rand(3, 48, 64, device="cuda")
        real_pin = core._pinned_copy
        pinned_on_cuda: list[bool] = []

        def pin_spy(self: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
            """Record whether the tensor being pinned is on CUDA, then pin it as the real method does.

            Examples:
                This test-local closure requires CUDA and is covered by the enclosing GPU test:
                >>> pin_spy(torch.zeros(3))  # doctest: +SKIP
            """
            pinned_on_cuda.append(self.is_cuda)
            return real_pin(self, *args, **kwargs)

        mocker.patch.object(core, "_pinned_copy", pin_spy)

        model.predict(tensor)  # must not raise: pinning a CUDA tensor would itself raise RuntimeError

        assert not any(pinned_on_cuda)

    def test_cpu_target_device_does_not_pin(self, mocker: MockerFixture) -> None:
        """A CPU-only target device gets no benefit from pinning, so it must be skipped entirely."""
        model = _DummyRFDETR()  # _DummyModel defaults to a CPU device
        tensor = torch.rand(3, 48, 64)
        pin_spy = mocker.patch.object(
            core, "_pinned_copy", side_effect=AssertionError("_pinned_copy() must not be called for a CPU target")
        )

        model.predict(tensor)

        pin_spy.assert_not_called()

    @pytest.mark.gpu
    def test_cuda_tensor_input_to_cpu_model_is_not_non_blocking(self, mocker: MockerFixture) -> None:
        """A tensor already on CUDA moving to a CPU-device model must use a blocking transfer.

        ``non_blocking=True`` only pays off, and is only safe without an explicit sync, when the destination is CUDA —
        matching ``transfer_batch_to_device()`` in ``training/module_data.py``. Here the ``.to()`` call allocates a
        fresh, unpinned CPU tensor as its destination, so an async D2H copy could leave that tensor holding an in-flight
        (partially written) result if read before the copy stream drains.
        """
        model = _DummyRFDETR()  # _DummyModel defaults to a CPU device
        tensor = torch.rand(3, 48, 64, device="cuda")
        real_to = torch.Tensor.to
        captured: list[bool] = []

        def to_spy(self: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
            """Record the ``non_blocking`` flag of every transfer of the CUDA input, then run the real ``.to()``.

            Examples:
                This test-local closure requires CUDA and is covered by the enclosing GPU test:
                >>> to_spy(torch.zeros(3, device="cuda"), "cpu")  # doctest: +SKIP
            """
            if self is tensor:
                captured.append(bool(kwargs.get("non_blocking", False)))
            return real_to(self, *args, **kwargs)

        mocker.patch.object(torch.Tensor, "to", to_spy)

        model.predict(tensor)

        assert captured, "expected predict() to move the image tensor with .to()"
        assert not any(captured), "CUDA tensor -> CPU-model transfer must not set non_blocking=True"


#: A 6 x 5 RGB image whose every byte differs.
_DISTINCT_HWC = np.arange(6 * 5 * 3, dtype=np.uint8).reshape(6, 5, 3)

#: Tensors whose elements fill their memory without gaps, so a plain copy can keep their strides.
_DENSE_IMAGES = [
    pytest.param(torch.from_numpy(_DISTINCT_HWC).permute(2, 0, 1), id="permuted-uint8"),
    pytest.param(torch.from_numpy(_DISTINCT_HWC[:, :, 0].copy())[None], id="grayscale-uint8"),
    pytest.param(torch.linspace(0, 1, 90).reshape(3, 6, 5), id="contiguous-float"),
    pytest.param(torch.linspace(0, 1, 90).reshape(3, 6, 5).requires_grad_(), id="requires-grad"),
    pytest.param(torch.tensor([[17, 29]]), id="target-sizes"),
]

#: Tensors with gaps between their elements or several indices per element, with the strides of a copy without either.
_SPARSE_IMAGES = [
    pytest.param(torch.from_numpy(_DISTINCT_HWC[::2, ::2]).permute(2, 0, 1), (1, 9, 3), id="stepped"),
    pytest.param(torch.from_numpy(_DISTINCT_HWC[1:4, 1:3]).permute(2, 0, 1), (1, 6, 3), id="cropped"),
    pytest.param(torch.arange(5, dtype=torch.uint8).expand(3, 6, 5), (30, 5, 1), id="overlapping"),
]

#: Tensors whose dtype NumPy does not have.
_BFLOAT16_IMAGES = [
    pytest.param(torch.linspace(0, 1, 90, dtype=torch.bfloat16).reshape(3, 6, 5), id="contiguous-bfloat16"),
    pytest.param(torch.ones(5, dtype=torch.bfloat16).expand(3, 6, 5), id="overlapping-bfloat16"),
]


class TestPinnedCopy:
    """``_pinned_copy`` fills a new pinned buffer itself; only a dtype NumPy lacks goes to ``Tensor.pin_memory()``."""

    @pytest.fixture
    def pin_memory(self, mocker: MockerFixture) -> Mock:
        """Let ``torch.empty_like`` ignore ``pin_memory``, which needs CUDA, and stand in for ``Tensor.pin_memory``."""
        empty_like = torch.empty_like
        mocker.patch.object(torch, "empty_like", side_effect=lambda tensor, pin_memory: empty_like(tensor))
        pin_memory = mocker.Mock()
        # A plain function binds to the tensor it is called on, which a mock does not.
        mocker.patch.object(torch.Tensor, "pin_memory", lambda tensor: pin_memory(tensor))
        return pin_memory

    @pytest.mark.parametrize("image", _DENSE_IMAGES)
    def test_dense_image_is_copied_with_its_strides(self, pin_memory: Mock, image: torch.Tensor) -> None:
        """A gap-free image is copied into a new buffer of the same strides, without torch's threaded copy."""
        copied = core._pinned_copy(image)

        assert copied.equal(image) and copied.stride() == image.stride() and copied.data_ptr() != image.data_ptr()
        pin_memory.assert_not_called()

    @pytest.mark.parametrize(("image", "stride"), _SPARSE_IMAGES)
    def test_crop_is_copied_without_its_gaps(
        self, pin_memory: Mock, image: torch.Tensor, stride: tuple[int, int, int]
    ) -> None:
        """A crop, or a view that repeats elements, is copied the same way into a buffer that has room for no more."""
        copied = core._pinned_copy(image)

        assert copied.equal(image) and copied.stride() == stride
        pin_memory.assert_not_called()

    @pytest.mark.parametrize("image", _BFLOAT16_IMAGES)
    def test_dtype_numpy_lacks_uses_pin_memory(self, pin_memory: Mock, image: torch.Tensor) -> None:
        """A bfloat16 tensor is pinned by torch, from a contiguous tensor."""
        assert core._pinned_copy(image) is pin_memory.return_value
        assert [call.args[0].equal(image) and call.args[0].is_contiguous() for call in pin_memory.call_args_list] == [
            True
        ]

    def test_pinned_image_is_used_as_is(self, pin_memory: Mock, mocker: MockerFixture) -> None:
        """An image already in pinned memory crosses to CUDA from there, without a copy."""
        mocker.patch.object(torch.Tensor, "is_pinned", return_value=True)
        image = torch.zeros(3, 6, 5)

        assert core._pinned_copy(image) is image
        pin_memory.assert_not_called()

    @pytest.mark.gpu
    @_requires_cuda
    @pytest.mark.parametrize("image", [*_DENSE_IMAGES, *(case.values[0] for case in _SPARSE_IMAGES), *_BFLOAT16_IMAGES])
    def test_every_layout_is_pinned_with_its_values(self, image: torch.Tensor) -> None:
        """On a CUDA host the result is pinned memory holding the image's values, whatever its layout."""
        copied = core._pinned_copy(image)

        assert copied.is_pinned()
        assert copied.equal(image)

    @pytest.mark.gpu
    @_requires_cuda
    def test_upload_still_queued_keeps_its_buffer(self) -> None:
        """A second image pinned while the first is still waiting to be uploaded does not overwrite it.

        A long kernel holds back the stream, and the first pinned buffer is released before its upload has run: the
        allocator must not hand that memory to the second image.
        """
        first, second = (torch.full((3, 64, 64), value, dtype=torch.uint8) for value in (1, 2))
        torch.cuda._sleep(1 << 28)
        uploaded = core._pinned_copy(first).to("cuda", non_blocking=True)
        core._pinned_copy(second).to("cuda", non_blocking=True)

        assert uploaded.cpu().equal(first)


class TestPredictUint8Conversion:
    """The fused uint8 path must retain torchvision's exact conversion semantics."""

    @pytest.mark.parametrize(
        ("mode", "image_format", "save_options"),
        [
            pytest.param("RGB", "JPEG", {}, id="jpeg-rgb"),
            pytest.param("L", "JPEG", {}, id="jpeg-grayscale"),
            pytest.param("CMYK", "JPEG", {}, id="jpeg-cmyk"),
            pytest.param("RGBA", "PNG", {}, id="png-rgba"),
            pytest.param("P", "PNG", {}, id="png-palette"),
            pytest.param("1", "PNG", {}, id="png-1-bit"),
            # ``bits`` makes Pillow write a 2- or 4-bit palette; the expected pixels are read back from that file.
            pytest.param("P", "PNG", {"bits": 2}, id="png-2-bit-palette"),
            pytest.param("P", "PNG", {"bits": 4}, id="png-4-bit-palette"),
            pytest.param("P", "PNG", {"transparency": 0}, id="png-palette-trns"),
            pytest.param("LA", "PNG", {}, id="png-grayscale-alpha"),
        ],
    )
    def test_local_image_decoder_matches_pillow(
        self, tmp_path: Path, mode: str, image_format: str, save_options: dict[str, int]
    ) -> None:
        """The fast local-file decoder must produce Pillow's exact RGB bytes for supported formats."""
        image_path = tmp_path / f"image.{image_format.lower()}"
        rgb = ((np.arange(17 * 29 * 3).reshape(17, 29, 3) * 37 + 13) % 256).astype(np.uint8)
        image = PIL.Image.fromarray(rgb).convert(mode)
        if mode == "RGBA":
            alpha = ((np.arange(17 * 29).reshape(17, 29) * 19 + 7) % 256).astype(np.uint8)
            image.putalpha(PIL.Image.fromarray(alpha))
        if mode == "CMYK":
            # ``convert("CMYK")`` always writes K=0, which never exercises the black channel of the CMYK-to-RGB step.
            black = ((np.arange(17 * 29).reshape(17, 29) * 19 + 7) % 256).astype(np.uint8)
            image = PIL.Image.merge("CMYK", (*image.split()[:3], PIL.Image.fromarray(black)))
        image.save(image_path, format=image_format, **save_options)
        with PIL.Image.open(image_path) as image:
            expected = np.array(image.convert("RGB"))

        decoded = core._decode_local_image(str(image_path))

        assert decoded is not None
        assert decoded.dtype is torch.uint8
        np.testing.assert_array_equal(decoded.permute(1, 2, 0).numpy(), expected)

    @pytest.mark.parametrize("filename", ["PHOTO.JPG", "PHOTO.JPEG", "PHOTO.PNG"])
    def test_local_image_decoder_accepts_upper_case_extensions(self, tmp_path: Path, filename: str) -> None:
        """Cameras and Windows tools write upper-case extensions, and those files must not lose the native route."""
        image_path = tmp_path / filename
        rgb = ((np.arange(17 * 29 * 3).reshape(17, 29, 3) * 37 + 13) % 256).astype(np.uint8)
        PIL.Image.fromarray(rgb).save(image_path)
        with PIL.Image.open(image_path) as image:
            expected = np.array(image.convert("RGB"))

        decoded = core._decode_local_image(str(image_path))

        assert decoded is not None
        np.testing.assert_array_equal(decoded.permute(1, 2, 0).numpy(), expected)

    @pytest.mark.parametrize("image_format", ["JPEG", "PNG"])
    @pytest.mark.parametrize("gpu_device", [None, pytest.param(torch.device("cuda", 0), id="cuda")])
    def test_local_image_decoder_turns_an_oriented_photo_upright_with_pillow(
        self, tmp_path: Path, image_format: str, gpu_device: torch.device | None
    ) -> None:
        """Torchvision and nvjpeg cannot turn a tagged photo, so Pillow decodes it upright on the worker.

        Only the header is read before that, so this holds without a GPU.
        """
        image_path = tmp_path / f"rotated.{image_format.lower()}"
        _save_oriented_photo(image_path, image_format, orientation=6)
        with PIL.Image.open(image_path) as image:
            expected = np.array(PIL.ImageOps.exif_transpose(image).convert("RGB"))

        decoded = core._decode_local_image(str(image_path), gpu_device)

        assert isinstance(decoded, torch.Tensor)
        assert decoded.dtype == torch.uint8
        np.testing.assert_array_equal(decoded.permute(1, 2, 0).numpy(), expected)

    @pytest.mark.parametrize("include_source_image", [False, True])
    @pytest.mark.parametrize("orientation", [3, 6, 8])
    @pytest.mark.parametrize("image_format", ["JPEG", "PNG"])
    def test_predict_turns_an_oriented_local_photo_upright(
        self, tmp_path: Path, image_format: str, orientation: int, include_source_image: bool
    ) -> None:
        """A tagged file predicts on the upright photo, the frame the training readers and labels use.

        The model must receive the batch of the upright pixels, with or without the source image kept; the source image
        copy alone being turned would leave the prediction in the stored frame.
        """
        image_path = tmp_path / f"rotated.{image_format.lower()}"
        _save_oriented_photo(image_path, image_format, orientation)
        with PIL.Image.open(image_path) as image:
            expected = np.array(PIL.ImageOps.exif_transpose(image).convert("RGB"))
        expected_input = _predict_model_inputs(expected)
        model = _DummyRFDETR()
        model_module = model.model.model
        assert model_module is not None
        model_inputs: list[torch.Tensor] = []

        with model_module.register_forward_pre_hook(_record_model_inputs(model_inputs)):
            detections = model.predict(str(image_path), include_source_image=include_source_image)

        assert len(model_inputs) == 1
        torch.testing.assert_close(model_inputs[0], expected_input)
        if include_source_image:
            np.testing.assert_array_equal(detections.metadata["source_image"], expected)
        else:
            assert "source_image" not in detections.metadata

    @pytest.mark.parametrize("include_source_image", [False, True])
    def test_predict_turns_only_the_tagged_photos_of_a_mixed_list_upright(
        self, tmp_path: Path, include_source_image: bool
    ) -> None:
        """A list mixing a tagged and an untagged photo turns the tagged one and leaves the other as stored."""
        tagged_path = tmp_path / "tagged.jpg"
        plain_path = tmp_path / "plain.jpg"
        _save_oriented_photo(tagged_path, "JPEG", orientation=6)
        plain_rgb = ((np.arange(17 * 29 * 3).reshape(17, 29, 3) * 11 + 5) % 256).astype(np.uint8)
        PIL.Image.fromarray(plain_rgb).save(plain_path)
        with PIL.Image.open(tagged_path) as tagged, PIL.Image.open(plain_path) as plain:
            expected = [
                np.array(PIL.ImageOps.exif_transpose(tagged).convert("RGB")),
                np.array(PIL.ImageOps.exif_transpose(plain).convert("RGB")),
            ]
        expected_input = _predict_model_inputs(expected)
        model = _DummyRFDETR()
        model_module = model.model.model
        assert model_module is not None
        model_inputs: list[torch.Tensor] = []

        with model_module.register_forward_pre_hook(_record_model_inputs(model_inputs)):
            detections = model.predict([str(tagged_path), str(plain_path)], include_source_image=include_source_image)

        assert expected[0].shape == (29, 17, 3)
        assert expected[1].shape == (17, 29, 3)
        assert len(model_inputs) == 1
        torch.testing.assert_close(model_inputs[0], expected_input)
        assert len(detections) == 2
        for detection, expected_image in zip(detections, expected):
            if include_source_image:
                np.testing.assert_array_equal(detection.metadata["source_image"], expected_image)
            else:
                assert "source_image" not in detection.metadata

    def test_local_image_decoder_turns_a_png_tagged_after_its_pixels_upright(self, tmp_path: Path) -> None:
        """A PNG that stores its eXIf chunk after the pixel data is decoded like one that stores it first."""
        image_path = tmp_path / "rotated.png"
        _save_oriented_photo(image_path, "PNG", orientation=6)
        image_path.write_bytes(move_exif_after_pixels(image_path.read_bytes()))
        with PIL.Image.open(image_path) as image:
            expected = np.array(PIL.ImageOps.exif_transpose(image).convert("RGB"))

        decoded = core._decode_local_image(str(image_path))

        assert isinstance(decoded, torch.Tensor)
        np.testing.assert_array_equal(decoded.permute(1, 2, 0).numpy(), expected)

    def test_predict_turns_a_png_tagged_after_its_pixels_upright(self, tmp_path: Path) -> None:
        """That PNG predicts on the photo as ``ImageOps.exif_transpose`` turns it."""
        image_path = tmp_path / "rotated.png"
        _save_oriented_photo(image_path, "PNG", orientation=6)
        image_path.write_bytes(move_exif_after_pixels(image_path.read_bytes()))
        with PIL.Image.open(image_path) as image:
            expected = np.array(PIL.ImageOps.exif_transpose(image).convert("RGB"))

        detections = _DummyRFDETR().predict(str(image_path), include_source_image=True)

        assert expected.shape == (29, 17, 3)
        np.testing.assert_array_equal(detections.metadata["source_image"], expected)

    def test_predict_turns_an_oriented_url_photo_upright(self, mocker: MockerFixture) -> None:
        """A tagged image fetched from a URL is decoded by rf-detr too, so it is turned the same way."""
        encoded = io.BytesIO()
        _save_oriented_photo(encoded, "JPEG", orientation=6)
        with PIL.Image.open(io.BytesIO(encoded.getvalue())) as image:
            expected = np.array(PIL.ImageOps.exif_transpose(image).convert("RGB"))
        mocker.patch.object(requests, "get", return_value=_FakeResponse(content=encoded.getvalue(), status_code=200))

        detections = _DummyRFDETR().predict("https://example.com/photo.jpg", include_source_image=True)

        np.testing.assert_array_equal(detections.metadata["source_image"], expected)

    def test_predict_keeps_a_pil_image_as_the_caller_passed_it(self, tmp_path: Path) -> None:
        """A PIL image the caller opened is predicted in its own pixel order, which the caller may draw on."""
        image_path = tmp_path / "rotated.jpg"
        _save_oriented_photo(image_path, "JPEG", orientation=6)
        with PIL.Image.open(image_path) as image:
            expected = np.array(image.convert("RGB"))
            detections = _DummyRFDETR().predict(image, include_source_image=True)

        np.testing.assert_array_equal(detections.metadata["source_image"], expected)

    @pytest.mark.parametrize("image_format", ["TIFF", "PNG"])
    def test_local_image_decoder_returns_none_for_pillow_fallback(self, tmp_path: Path, image_format: str) -> None:
        """Inputs outside the measured 8-bit JPEG/PNG envelope must keep the Pillow path."""
        image_path = tmp_path / f"image.{image_format.lower()}"
        if image_format == "PNG":
            image = PIL.Image.fromarray(np.arange(29 * 17, dtype=np.uint16).reshape(17, 29))
        else:
            image = PIL.Image.new("RGB", (29, 17), color=(1, 127, 255))
        image.save(image_path, format=image_format)

        assert core._decode_local_image(str(image_path)) is None

    @pytest.mark.parametrize(
        ("color_type", "channels", "pillow_mode"),
        [
            pytest.param(0, 1, "I;16", id="grayscale"),
            pytest.param(2, 3, "RGB", id="rgb"),
            pytest.param(6, 4, "RGBA", id="rgba"),
        ],
    )
    def test_local_image_decoder_skips_the_native_decode_of_a_16_bit_png(
        self, tmp_path: Path, mocker: MockerFixture, color_type: int, channels: int, pillow_mode: str
    ) -> None:
        """Every 16-bit PNG is recognised from its header, although Pillow reports most of them as 8-bit modes."""
        image_path = tmp_path / "image.png"
        width, height = 29, 17
        # Pillow cannot write a 16-bit RGB or RGBA PNG, so assemble one: signature, IHDR, unfiltered rows, IEND.
        rows = b"".join(b"\x00" + bytes(range(width * channels * 2)) for _ in range(height))
        chunks = (
            (b"IHDR", struct.pack(">IIBBBBB", width, height, 16, color_type, 0, 0, 0)),
            (b"IDAT", zlib.compress(rows)),
            (b"IEND", b""),
        )
        image_path.write_bytes(
            b"\x89PNG\r\n\x1a\n"
            + b"".join(
                struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
                for kind, data in chunks
            )
        )
        with PIL.Image.open(image_path) as header:
            # An 8-bit-looking mode is the reason the bit depth is read from the file rather than from ``header.mode``.
            assert header.mode == pillow_mode
        decode = mocker.patch.object(decode_module, "decode_image")

        assert core._decode_local_image(str(image_path)) is None
        decode.assert_not_called()

    def test_local_image_decoder_rejects_a_decode_that_is_not_uint8(
        self, tmp_path: Path, mocker: MockerFixture
    ) -> None:
        """Whatever the header checks let through, a decode that is not ``uint8`` must fall back to Pillow."""
        image_path = tmp_path / "image.jpg"
        PIL.Image.new("RGB", (29, 17)).save(image_path)
        decode = mocker.patch.object(
            decode_module, "decode_image", return_value=torch.zeros(3, 17, 29, dtype=torch.float32)
        )

        assert core._decode_local_image(str(image_path)) is None
        decode.assert_called_once()

    def test_predict_local_file_uses_pillow_without_torchvision_image_decode(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture
    ) -> None:
        """Once torchvision drops its deprecated image codecs, a local file must still predict through Pillow."""
        image_path = tmp_path / "image.png"
        expected = np.full((17, 29, 3), (1, 127, 255), dtype=np.uint8)
        PIL.Image.fromarray(expected).save(image_path)
        monkeypatch.setattr(decode_module, "_IS_TORCHVISION_IMAGE_DECODE_AVAILABLE", False)
        # ``create=True``: without the codecs the import fails, so the module has no ``decode_image`` to replace.
        decode = mocker.patch.object(decode_module, "decode_image", create=True)

        detections = _DummyRFDETR().predict(str(image_path), include_source_image=True)

        decode.assert_not_called()
        np.testing.assert_array_equal(detections.metadata["source_image"], expected)

    @pytest.mark.parametrize(
        ("filename", "image_format", "animated"),
        [
            pytest.param("animated.png", "PNG", True, id="animated-png"),
            pytest.param("mislabelled.png", "GIF", False, id="gif-named-png"),
        ],
    )
    def test_local_image_decoder_keeps_pillow_for_content_behind_a_supported_name(
        self, tmp_path: Path, filename: str, image_format: str, animated: bool
    ) -> None:
        """A ``.png`` name is not enough: animated PNG and other formats behind it keep the Pillow path."""
        image_path = tmp_path / filename
        frames = [PIL.Image.new("RGB", (29, 17), color=(40 * index, 127, 255)) for index in range(3 if animated else 1)]
        frames[0].save(image_path, format=image_format, save_all=animated, append_images=frames[1:])
        with PIL.Image.open(image_path) as header:
            assert header.format == image_format
            assert getattr(header, "n_frames", 1) == len(frames)

        assert core._decode_local_image(str(image_path)) is None

    @pytest.mark.parametrize("image_format", ["JPEG", "PNG"])
    def test_predict_truncated_local_file_raises_pillow_error(self, tmp_path: Path, image_format: str) -> None:
        """A file the native decoder rejects must still fail with Pillow's error, not a decoder ``RuntimeError``."""
        image_path = tmp_path / f"truncated.{image_format.lower()}"
        rgb = ((np.arange(61 * 83 * 3).reshape(61, 83, 3) * 37 + 13) % 256).astype(np.uint8)
        PIL.Image.fromarray(rgb).save(image_path, format=image_format)
        image_path.write_bytes(image_path.read_bytes()[: image_path.stat().st_size // 2])

        with pytest.raises(OSError, match="truncated"):
            _DummyRFDETR().predict(str(image_path), include_source_image=False)

    @pytest.mark.parametrize("image_format", ["PNG", "JPEG"])
    def test_predict_local_file_preserves_decompression_bomb_guard(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, image_format: str
    ) -> None:
        """The native route must not bypass Pillow's established oversized-image rejection in ``predict()``."""
        image_path = tmp_path / f"image.{image_format.lower()}"
        PIL.Image.new("RGB", (10, 10)).save(image_path, format=image_format)
        # 100 pixels exceed twice the limit, the point where Pillow raises instead of warning.
        monkeypatch.setattr(PIL.Image, "MAX_IMAGE_PIXELS", 40)

        with pytest.raises(PIL.Image.DecompressionBombError):
            _DummyRFDETR().predict(str(image_path), include_source_image=False)

    def test_decompression_bomb_warning_band_still_predicts(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An image between Pillow's limit and twice that limit must warn as Pillow does and still be predicted."""
        image_path = tmp_path / "image.png"
        expected = np.full((10, 10, 3), (1, 127, 255), dtype=np.uint8)
        PIL.Image.fromarray(expected).save(image_path)
        # 100 pixels exceed the limit but not twice the limit, so Pillow warns rather than raises.
        monkeypatch.setattr(PIL.Image, "MAX_IMAGE_PIXELS", 60)

        with pytest.warns(PIL.Image.DecompressionBombWarning):
            detections = _DummyRFDETR().predict(str(image_path), include_source_image=True)

        np.testing.assert_array_equal(detections.metadata["source_image"], expected)

    def test_local_image_decoder_decodes_the_bytes_pillow_validated(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A file replaced after its first read must reach neither Pillow's check nor the native decoder."""
        image_path = tmp_path / "image.png"
        expected = np.full((10, 10, 3), (1, 127, 255), dtype=np.uint8)
        PIL.Image.fromarray(expected).save(image_path)
        oversized_path = tmp_path / "oversized.png"
        PIL.Image.new("RGB", (30, 30)).save(oversized_path)
        # 100 pixels pass the guard, while 900 exceed twice the limit and would be rejected if Pillow saw them.
        monkeypatch.setattr(PIL.Image, "MAX_IMAGE_PIXELS", 400)

        def replace_file_after(function: Any) -> Any:
            """Wrap ``function`` so the first call to finish swaps the file at ``image_path`` for the oversized one.

            Examples:
                This test-local closure requires the enclosing paths.
                >>> replace_file_after(len)  # doctest: +SKIP
            """

            def wrapper(*args: Any, **kwargs: Any) -> Any:
                """Call ``function``, then replace the file if that has not happened yet.

                Examples:
                    This test-local closure requires the enclosing function and paths.
                    >>> wrapper(len, [])  # doctest: +SKIP
                """
                result = function(*args, **kwargs)
                if oversized_path.exists():
                    oversized_path.replace(image_path)
                return result

            return wrapper

        # Whichever of the two reads comes first, the second one sees a different file if it touches the path.
        monkeypatch.setattr(PIL.Image, "open", replace_file_after(PIL.Image.open))
        monkeypatch.setattr(Path, "read_bytes", replace_file_after(Path.read_bytes))

        decoded = core._decode_local_image(str(image_path))

        assert not oversized_path.exists(), "the replacement never happened, so the race was not exercised"
        assert decoded is not None
        np.testing.assert_array_equal(decoded.permute(1, 2, 0).numpy(), expected)

    def test_predict_unidentified_local_file_raises_pillow_error_naming_the_path(self, tmp_path: Path) -> None:
        """A ``.png`` that is not an image must fail with Pillow's error for that path, not for an in-memory buffer."""
        image_path = tmp_path / "notes.png"
        image_path.write_bytes(b"not an image")

        with pytest.raises(PIL.UnidentifiedImageError) as pillow_error:
            PIL.Image.open(str(image_path))

        with pytest.raises(type(pillow_error.value)) as predict_error:
            _DummyRFDETR().predict(str(image_path), include_source_image=False)

        assert str(predict_error.value) == str(pillow_error.value)

    @pytest.mark.parametrize("kind", ["missing", "empty", "directory"])
    def test_predict_unreadable_local_path_raises_the_error_pillow_raises(self, tmp_path: Path, kind: str) -> None:
        """A path the native route cannot read must fail with the exception Pillow raises for that same path."""
        image_path = tmp_path / f"{kind}.png"
        if kind == "empty":
            image_path.write_bytes(b"")
        elif kind == "directory":
            image_path.mkdir()
        with pytest.raises(OSError) as pillow_error:
            PIL.Image.open(str(image_path))

        with pytest.raises(type(pillow_error.value)) as predict_error:
            _DummyRFDETR().predict(str(image_path), include_source_image=False)

        assert str(predict_error.value) == str(pillow_error.value)

    @pytest.mark.parametrize(
        "error",
        [
            pytest.param(AttributeError("image operators are not loaded"), id="missing-image-ops"),
            pytest.param(DeprecationWarning("image codecs are deprecated"), id="deprecation-warning-as-error"),
        ],
    )
    def test_predict_local_file_falls_back_to_pillow_when_native_decode_raises(
        self, tmp_path: Path, mocker: MockerFixture, error: Exception
    ) -> None:
        """A native decode failing with neither ``OSError`` nor ``RuntimeError`` must still leave the file to Pillow.

        torch raises ``AttributeError`` when torchvision's image operators were not loaded, and ``-W error`` turns the
        deprecation warning torchvision 0.29+ emits on every decode into a raised ``DeprecationWarning``.
        """
        image_path = tmp_path / "image.png"
        expected = np.full((17, 29, 3), (1, 127, 255), dtype=np.uint8)
        PIL.Image.fromarray(expected).save(image_path)
        mocker.patch.object(decode_module, "decode_image", side_effect=error)

        detections = _DummyRFDETR().predict(str(image_path), include_source_image=True)

        assert isinstance(detections, sv.Detections)
        np.testing.assert_array_equal(detections.metadata["source_image"], expected)

    @pytest.mark.filterwarnings("error:The image decoding and encoding capabilities of TorchVision:DeprecationWarning")
    def test_local_file_predicts_when_torchvision_deprecation_is_an_error(self, tmp_path: Path) -> None:
        """A suite that turns torchvision's codec deprecation warning into an error must still predict a local file.

        The filter matches only that warning's message, so on torchvision releases that do not emit it the native decode
        runs and the same result is expected.
        """
        image_path = tmp_path / "image.png"
        expected = np.full((17, 29, 3), (1, 127, 255), dtype=np.uint8)
        PIL.Image.fromarray(expected).save(image_path)

        detections = _DummyRFDETR().predict(str(image_path), include_source_image=True)

        assert isinstance(detections, sv.Detections)
        np.testing.assert_array_equal(detections.metadata["source_image"], expected)

    def test_predict_mixed_inputs_keep_each_source_image_in_input_order(self, tmp_path: Path) -> None:
        """A natively decoded file among other input types must not reorder or swap their source images.

        The call mixes every route a string or image can take, each input with its own size and colour, so a result
        attached to the wrong input changes the shape or the pixels.
        """
        native_path = tmp_path / "native.png"
        native_pixels = np.full((11, 21, 3), (10, 20, 30), dtype=np.uint8)
        PIL.Image.fromarray(native_pixels).save(native_path)
        pil_image = PIL.Image.new("RGB", (22, 12), color=(40, 50, 60))
        array = np.full((13, 23, 3), (70, 80, 90), dtype=np.uint8)
        # Ones convert to 255 exactly in the source image, whatever the float rounding of other values.
        tensor = torch.ones(3, 14, 24)
        fallback_path = tmp_path / "fallback.gif"
        PIL.Image.new("RGB", (25, 15), color=(255, 0, 0)).save(fallback_path)
        with PIL.Image.open(fallback_path) as fallback_image:
            fallback_pixels = np.array(fallback_image.convert("RGB"))
        expected = [
            native_pixels,
            np.array(pil_image),
            array,
            np.full((14, 24, 3), 255, dtype=np.uint8),
            fallback_pixels,
        ]

        detections = _DummyRFDETR().predict(
            [str(native_path), pil_image, array, tensor, str(fallback_path)], include_source_image=True
        )

        sources = [result.metadata["source_image"] for result in detections]
        assert [source.shape for source in sources] == [pixels.shape for pixels in expected]
        assert all(np.array_equal(source, pixels) for source, pixels in zip(sources, expected, strict=True))

    @pytest.mark.parametrize("include_source_image", [False, True])
    def test_predict_local_file_uses_fast_decoder(
        self, tmp_path: Path, include_source_image: bool, mocker: MockerFixture
    ) -> None:
        """A supported local file must reach public prediction without a second Pillow decode."""
        image_path = tmp_path / "image.png"
        expected = np.full((17, 29, 3), (1, 127, 255), dtype=np.uint8)
        PIL.Image.fromarray(expected).save(image_path)
        model = _DummyRFDETR()
        decode_spy = mocker.patch("rfdetr._prediction.decode.decode_image", wraps=decode_module.decode_image)
        # Pillow may read the header, but must not decode the pixels the native decoder already returned.
        mocker.patch("PIL.ImageFile.ImageFile.load", side_effect=AssertionError("Pillow decoded the pixels"))

        detections = model.predict(str(image_path), include_source_image=include_source_image)

        decode_spy.assert_called_once()
        assert isinstance(decode_spy.call_args.args[0], torch.Tensor)

        if include_source_image:
            source_image = detections.metadata["source_image"]
            np.testing.assert_array_equal(source_image, expected)
            assert source_image.flags.writeable
            assert source_image.flags.owndata
        else:
            assert "source_image" not in detections.metadata

    @pytest.mark.parametrize("include_source_image", [False, True])
    @pytest.mark.parametrize("image_format", ["PNG", "JPEG"])
    def test_predict_local_file_delivers_the_same_model_batch_as_a_pil_image(
        self, tmp_path: Path, image_format: str, include_source_image: bool
    ) -> None:
        """The model must receive the same normalized batch from a local file as from the PIL image Pillow opens."""
        image_path = tmp_path / f"image.{image_format.lower()}"
        # Every pixel and channel differs, so a flip, a channel swap or an off-by-one changes the batch.
        rgb = ((np.arange(17 * 29 * 3).reshape(17, 29, 3) * 37 + 13) % 256).astype(np.uint8)
        PIL.Image.fromarray(rgb).save(image_path, format=image_format)
        model = _DummyRFDETR()
        model_module = model.model.model
        assert model_module is not None
        model_inputs: list[torch.Tensor] = []

        with model_module.register_forward_pre_hook(_record_model_inputs(model_inputs)):
            model.predict(str(image_path), include_source_image=include_source_image)
            with PIL.Image.open(image_path) as pillow_image:
                model.predict(pillow_image, include_source_image=include_source_image)

        assert len(model_inputs) == 2
        torch.testing.assert_close(model_inputs[0], model_inputs[1])

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
    @pytest.mark.parametrize("grayscale", [False, True])
    def test_converter_is_bit_exact_for_supported_default_dtypes(self, dtype: torch.dtype, grayscale: bool) -> None:
        """Layout/dtype fusion and in-place division produce the same raw floating-point bits."""
        rng = np.random.default_rng(20260821)
        image = rng.integers(0, 256, size=(17, 29, 3), dtype=np.uint8)[:, ::2]
        if grayscale:
            image = image[:, :, 0]
        previous_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(dtype)
            expected = F.to_tensor(image)
            actual = core._uint8_chw_to_float(core._uint8_image_to_chw_view(image), torch.tensor(255, dtype=dtype))
        finally:
            torch.set_default_dtype(previous_dtype)

        assert actual.dtype == expected.dtype
        assert actual.shape == expected.shape
        assert actual.stride() == expected.stride()
        assert actual.contiguous().view(torch.uint8).equal(expected.contiguous().view(torch.uint8))

    @pytest.mark.parametrize(
        "image",
        [
            pytest.param(PIL.Image.new("RGB", (29, 17), color=(1, 127, 255)), id="pil_rgb"),
            pytest.param(np.full((17, 29, 3), 127, dtype=np.uint8), id="numpy_uint8"),
        ],
    )
    @pytest.mark.parametrize("include_source_image", [False, True])
    def test_predict_uses_fused_path_for_uint8_images(
        self, image: object, include_source_image: bool, mocker: MockerFixture
    ) -> None:
        """PIL and valid uint8 NumPy inputs do not fall back to torchvision's allocating path."""
        model = _DummyRFDETR()
        to_tensor_spy = mocker.patch(
            "rfdetr._prediction.core.F.to_tensor",
            side_effect=AssertionError("uint8 input unexpectedly used F.to_tensor"),
        )

        model.predict(image, include_source_image=include_source_image)

        to_tensor_spy.assert_not_called()

    @pytest.mark.parametrize(
        "image",
        [
            pytest.param(np.full((17, 29), 127, dtype=np.uint8), id="numpy_uint8_grayscale"),
            pytest.param(np.full((17, 29, 1), 127, dtype=np.uint8), id="numpy_uint8_single_channel_hwc"),
        ],
    )
    def test_predict_uses_fused_path_for_single_channel_uint8_images(
        self, image: np.ndarray[Any, Any], mocker: MockerFixture
    ) -> None:
        """One-channel uint8 images use the fused converter at the public ``predict()`` boundary."""
        model = _DummyRFDETR()
        model.model_config.num_channels = 1
        model.means = model.means[:1]
        model.stds = model.stds[:1]
        converter_spy = mocker.patch(
            "rfdetr._prediction.core._uint8_image_to_chw_view", wraps=core._uint8_image_to_chw_view
        )
        to_tensor_spy = mocker.patch(
            "rfdetr._prediction.core.F.to_tensor",
            side_effect=AssertionError("uint8 input unexpectedly used F.to_tensor"),
        )

        model.predict(image)

        converter_spy.assert_called_once_with(image)
        to_tensor_spy.assert_not_called()

    def test_converter_matches_torchvision_for_contiguous_single_channel_hwc(self) -> None:
        """A freshly allocated ``(H, W, 1)`` array converts like torchvision's ``to_tensor``.

        Such arrays exercise ``num_channels=1`` models (``ModelConfig.num_channels``, ``config.py``).

        Unlike a channel-sliced view, this array is already C-contiguous on input, which is exactly when torchvision's
        own ``to_tensor`` leaves the size-1 leading dimension's stride un-normalized -- so equivalence is checked on
        every dimension that actually has memory-layout meaning (size > 1), plus dtype/shape/contiguity/raw bits.
        """
        rng = np.random.default_rng(20260821)
        image = rng.integers(0, 256, size=(17, 29, 1), dtype=np.uint8)

        expected = F.to_tensor(image)
        actual = core._uint8_chw_to_float(core._uint8_image_to_chw_view(image), torch.tensor(255.0))

        assert actual.dtype == expected.dtype
        assert actual.shape == expected.shape
        assert actual.is_contiguous() == expected.is_contiguous()
        assert actual.stride()[1:] == expected.stride()[1:]
        assert actual.contiguous().view(torch.uint8).equal(expected.contiguous().view(torch.uint8))

    def test_predict_reuses_pil_source_array_for_conversion(self, mocker: MockerFixture) -> None:
        """Default PIL prediction converts the same NumPy allocation retained as source metadata."""
        model = _DummyRFDETR()
        image = PIL.Image.new("RGB", (29, 17), color=(1, 127, 255))
        converter_spy = mocker.patch(
            "rfdetr._prediction.core._uint8_image_to_chw_view", wraps=core._uint8_image_to_chw_view
        )

        detections = model.predict(image)

        converter_spy.assert_called_once()
        assert converter_spy.call_args.args[0] is detections.metadata["source_image"]

    def test_predict_keeps_original_readonly_numpy_as_tensor_source(self, mocker: MockerFixture) -> None:
        """A read-only NumPy input is converted from the caller's own storage, not from a copy.

        That keeps ``torch.from_numpy``'s not-writable ``UserWarning`` exactly as ``F.to_tensor`` raises it on the same
        array.
        """
        model = _DummyRFDETR()
        image = np.full((17, 29, 3), 127, dtype=np.uint8)
        image.flags.writeable = False
        converter_spy = mocker.patch(
            "rfdetr._prediction.core._uint8_image_to_chw_view", wraps=core._uint8_image_to_chw_view
        )

        with pytest.warns(UserWarning, match="not writable"):
            detections = model.predict(image)

        converter_spy.assert_called_once()
        assert converter_spy.call_args.args[0] is image
        assert detections.metadata["source_image"] is not image
        assert detections.metadata["source_image"].flags.writeable

    def test_deferred_widening_is_bit_exact_for_every_byte_value(self) -> None:
        """The 0-dim divisor keeps IEEE-754 division, which a Python scalar does not on CUDA.

        ``Tensor.div_(255)`` is evaluated on CUDA as a multiplication by ``1/255``; that rounds differently from the
        CPU's division for just under half of all byte values (126 of 256). Since ``predict()`` now widens after the
        transfer, the divisor must be a 0-dim tensor for the accelerator result to stay byte-for-byte equal to
        torchvision's host-side conversion.
        """
        image = np.arange(256, dtype=np.uint8).reshape(16, 16, 1).repeat(3, axis=2)
        chw = core._uint8_image_to_chw_view(image)

        assert core._uint8_chw_to_float(chw, torch.tensor(255.0)).equal(F.to_tensor(image))

    @pytest.mark.gpu
    def test_deferred_widening_is_bit_exact_on_real_cuda(self) -> None:
        """The reciprocal-multiplication gap this fix avoids only manifests on real CUDA hardware.

        ``test_deferred_widening_is_bit_exact_for_every_byte_value`` above proves the divisor swap is correct on
        CPU, where scalar and tensor division already agree bit-for-bit; it cannot exercise the CUDA-specific
        ``Tensor.div_(255)`` reciprocal path this fix replaces. This test runs the same view/pin/transfer/widen
        sequence ``predict()`` uses on a real CUDA device and compares it against the host-computed reference.
        """
        image = np.arange(256, dtype=np.uint8).reshape(16, 16, 1).repeat(3, axis=2)
        expected = F.to_tensor(image)

        chw = core._uint8_image_to_chw_view(image).pin_memory().to("cuda", non_blocking=True)
        scale = torch.tensor(255, device=chw.device, dtype=torch.get_default_dtype())
        actual = core._uint8_chw_to_float(chw, scale).cpu()

        assert actual.equal(expected)

    def test_one_divisor_serves_every_image_of_a_multi_image_call(self) -> None:
        """`predict()` builds the divisor once per call and reuses it for the rest of the batch.

        The in-place division has to consume the freshly widened copy, not the shared divisor, or the second and later
        images of a multi-image call would be scaled by an already-divided value.
        """
        scale = torch.tensor(255, dtype=torch.get_default_dtype())
        dark = np.full((4, 5, 3), 51, dtype=np.uint8)
        bright = np.full((4, 5, 3), 255, dtype=np.uint8)

        first = core._uint8_chw_to_float(core._uint8_image_to_chw_view(dark), scale)
        second = core._uint8_chw_to_float(core._uint8_image_to_chw_view(bright), scale)

        assert first.equal(F.to_tensor(dark))
        assert second.equal(F.to_tensor(bright))
        assert scale.equal(torch.tensor(255, dtype=torch.get_default_dtype()))

    def test_uint8_images_cross_the_device_boundary_unwidened(self, mocker: MockerFixture) -> None:
        """The uint8 CHW view is pinned, then that distinct buffer crosses the CUDA boundary."""
        model = _DummyRFDETR()
        model.model.device = torch.device("cuda", 0)
        real_to = torch.Tensor.to
        real_tensor = torch.tensor
        real_converter = core._uint8_image_to_chw_view
        chw_views: list[torch.Tensor] = []
        constructed_tensors: list[torch.Tensor] = []
        pinned_sources: list[torch.Tensor] = []
        pinned_tensors: list[torch.Tensor] = []
        transfer_sources: list[torch.Tensor] = []
        transfer_non_blocking: list[bool] = []
        transferred_dtypes: list[torch.dtype] = []

        def converter_spy(image: np.ndarray[Any, Any]) -> torch.Tensor:
            """Capture the uint8 CHW view that ``predict()`` prepares for transfer.

            Examples:
                This test-local closure requires its enclosing capture list.
                >>> converter_spy(np.zeros((1, 1, 3), dtype=np.uint8))  # doctest: +SKIP
            """
            chw_view = real_converter(image)
            chw_views.append(chw_view)
            return chw_view

        def pin_memory_spy(self: torch.Tensor) -> torch.Tensor:
            """Return a distinct CPU buffer, simulating ``_pinned_copy`` without CUDA hardware.

            Examples:
                This test-local closure requires its enclosing capture list.
                >>> pin_memory_spy(torch.zeros(3))  # doctest: +SKIP
            """
            if any(self is constructed for constructed in constructed_tensors):
                return self
            pinned_sources.append(self)
            pinned_tensor = self.clone()
            pinned_tensors.append(pinned_tensor)
            return pinned_tensor

        def to_spy(self: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
            """Record the dtype of each simulated CUDA transfer and keep the result on CPU.

            Examples:
                This test-local closure requires its enclosing capture list.
                >>> to_spy(torch.zeros(3), torch.device("cuda"))  # doctest: +SKIP
            """
            if any(self is constructed for constructed in constructed_tensors):
                return self
            if args and isinstance(args[0], torch.device) and args[0].type == "cuda":
                transfer_sources.append(self)
                transfer_non_blocking.append(bool(kwargs.get("non_blocking", False)))
                transferred_dtypes.append(self.dtype)
                return self
            return real_to(self, *args, **kwargs)

        def tensor_spy(data: object, **kwargs: object) -> torch.Tensor:
            """Redirect CUDA target-size construction to CPU and remember it, so the image spies let it through.

            Examples:
                This test-local closure requires the captured real tensor constructor.
                >>> tensor_spy([[48, 64]], device=torch.device("cuda"))  # doctest: +SKIP
            """
            device = kwargs.get("device")
            if isinstance(device, torch.device) and device.type == "cuda":
                kwargs["device"] = torch.device("cpu")
            constructed = real_tensor(data, **kwargs)
            constructed_tensors.append(constructed)
            return constructed

        mocker.patch("rfdetr._prediction.core._uint8_image_to_chw_view", converter_spy)
        mocker.patch.object(core, "_pinned_copy", pin_memory_spy)
        mocker.patch.object(torch.Tensor, "to", to_spy)
        mocker.patch.object(torch, "tensor", tensor_spy)

        model.predict(np.full((17, 29, 3), 127, dtype=np.uint8))

        assert len(chw_views) == 1
        assert chw_views[0].dtype == torch.uint8
        assert len(pinned_sources) == 1
        assert pinned_sources[0] is chw_views[0]
        assert len(pinned_tensors) == 1
        assert pinned_tensors[0] is not chw_views[0]
        assert len(transfer_sources) == 1
        assert transfer_sources[0] is pinned_tensors[0]
        assert transfer_non_blocking == [True]
        assert transferred_dtypes == [torch.uint8]

    def test_predict_keeps_torchvision_fallback_for_float_numpy(self, mocker: MockerFixture) -> None:
        """Non-uint8 NumPy inputs retain torchvision's no-scaling conversion semantics."""
        model = _DummyRFDETR()
        image = np.full((17, 29, 3), 0.5, dtype=np.float32)

        to_tensor_spy = mocker.patch("rfdetr._prediction.core.F.to_tensor", wraps=F.to_tensor)
        model.predict(image)

        to_tensor_spy.assert_called_once_with(image)

    def test_predict_keeps_torchvision_fallback_for_invalid_uint8_numpy_rank(self, mocker: MockerFixture) -> None:
        """A uint8 NumPy input outside the documented 2-D/3-D shape keeps torchvision's validation error."""
        model = _DummyRFDETR()
        image = np.zeros((1, 3, 17, 29), dtype=np.uint8)
        to_tensor_spy = mocker.patch("rfdetr._prediction.core.F.to_tensor", wraps=F.to_tensor)

        with pytest.raises(ValueError, match="2/3 dimensional"):
            model.predict(image)

        to_tensor_spy.assert_called_once_with(image)


class TestPredictNegativeStrideNumpy:
    """``predict()`` must accept NumPy views with negative strides, such as the documented ``frame[:, :, ::-1]``.

    ``torch.from_numpy`` rejects negative strides, and both the fused uint8 conversion and the ``F.to_tensor`` fallback
    go through it. A flipped view must reach the model as exactly the tensor its contiguous copy produces.
    """

    @staticmethod
    def _predict_batch(
        model: RFDETR, image: np.ndarray[Any, Any], include_source_image: bool
    ) -> tuple[torch.Tensor, sv.Detections]:
        """Run ``predict()`` once and return the normalized batch that reached the model, plus the detections.

        Args:
            model: Weight-free model whose ``model.model.model`` is an ``nn.Module``.
            image: The single NumPy image handed to ``predict()``.
            include_source_image: Forwarded to ``predict()``.

        Returns:
            The captured ``(1, C, H, W)`` batch and the returned detections.

        Examples:
            >>> batch, detections = TestPredictNegativeStrideNumpy._predict_batch(
            ...     _DummyRFDETR(), np.zeros((17, 29, 3), dtype=np.uint8), include_source_image=True
            ... )
            >>> tuple(batch.shape[:2]), detections.metadata["source_image"].shape
            ((1, 3), (17, 29, 3))
        """
        batches: list[torch.Tensor] = []

        model_module = model.model.model
        assert model_module is not None
        with model_module.register_forward_pre_hook(_record_model_inputs(batches)):
            detections = model.predict(image, include_source_image=include_source_image)

        assert len(batches) == 1, f"expected one forward call, got {len(batches)}"
        return batches[0], detections

    @pytest.mark.parametrize("include_source_image", [True, False])
    @pytest.mark.parametrize("dtype", [pytest.param(np.uint8, id="uint8"), pytest.param(np.float32, id="float32")])
    def test_negative_stride_view_matches_contiguous_copy(
        self, dtype: type[np.generic], include_source_image: bool
    ) -> None:
        """A negative-stride view feeds the model the same batch, and returns the same source image, as its copy."""
        pixels = np.random.default_rng(20260925).integers(0, 256, size=(17, 29, 3), dtype=np.uint8)
        image = pixels if dtype is np.uint8 else (pixels / 255).astype(dtype)
        view = image[:, :, ::-1]  # the BGR-to-RGB idiom from docs/learn/pretrained.md
        assert any(stride < 0 for stride in view.strides), f"test setup: expected a negative stride, got {view.strides}"
        model = _DummyRFDETR()

        unflipped, _ = self._predict_batch(model, image, include_source_image)
        expected, expected_detections = self._predict_batch(model, np.ascontiguousarray(view), include_source_image)
        actual, actual_detections = self._predict_batch(model, view, include_source_image)

        assert not torch.equal(expected, unflipped), "test setup: the flip must change the model input"
        assert torch.equal(actual, expected), (
            "negative-stride view must reach the model exactly like its contiguous copy"
        )
        if include_source_image:
            np.testing.assert_array_equal(
                actual_detections.metadata["source_image"],
                expected_detections.metadata["source_image"],
                err_msg="source_image must hold the flipped pixels",
            )

    @pytest.mark.parametrize("include_source_image", [True, False])
    @pytest.mark.parametrize("dtype", [pytest.param(np.uint8, id="uint8"), pytest.param(np.float32, id="float32")])
    @pytest.mark.parametrize(
        ("shape", "flip"),
        [
            pytest.param((17, 29, 3), lambda image: image[::-1], id="rows"),
            pytest.param((17, 29, 3), lambda image: image[:, ::-1], id="columns"),
            pytest.param((17, 29, 3), lambda image: image[..., ::-1], id="channels"),
            pytest.param((17, 29, 3), lambda image: image[::-1, ::-1, ::-1], id="all-axes"),
            pytest.param((17, 29, 3), lambda image: image[::-2, ::2], id="mixed-step"),
            # NumPy flags a length-1 axis as contiguous whatever its stride, so ``np.ascontiguousarray`` leaves these.
            pytest.param((1, 29, 3), lambda image: image[::-1], id="size-one-rows"),
            pytest.param((17, 1, 3), lambda image: image[:, ::-1], id="size-one-columns"),
        ],
    )
    def test_flipped_view_matches_its_copy_for_every_axis(
        self,
        dtype: type[np.generic],
        include_source_image: bool,
        shape: tuple[int, int, int],
        flip: Callable[[np.ndarray[Any, Any]], np.ndarray[Any, Any]],
    ) -> None:
        """Flipping any axis, including a length-1 one, reaches the model as exactly its contiguous copy."""
        pixels = np.random.default_rng(20261002).integers(0, 256, size=shape, dtype=np.uint8)
        image = pixels if dtype is np.uint8 else (pixels / 255).astype(dtype)
        view = flip(image)
        assert any(stride < 0 for stride in view.strides), f"test setup: expected a negative stride, got {view.strides}"
        model = _DummyRFDETR()

        expected, expected_detections = self._predict_batch(model, view.copy(), include_source_image)
        actual, actual_detections = self._predict_batch(model, view, include_source_image)

        assert torch.equal(actual, expected), "flipped view must reach the model exactly like its contiguous copy"
        if include_source_image:
            np.testing.assert_array_equal(
                actual_detections.metadata["source_image"],
                expected_detections.metadata["source_image"],
                err_msg="source_image must hold the flipped pixels",
            )

    def test_source_image_of_a_flipped_view_is_an_independent_contiguous_copy(self) -> None:
        """``source_image`` holds the flipped pixels in its own C-contiguous storage, not a view of the caller's
        input."""
        pixels = np.random.default_rng(20261002).integers(0, 256, size=(17, 29, 3), dtype=np.uint8)
        view = pixels[:, :, ::-1]

        _, detections = self._predict_batch(_DummyRFDETR(), view, include_source_image=True)

        source_image = detections.metadata["source_image"]
        assert source_image.flags.c_contiguous
        np.testing.assert_array_equal(source_image, view)
        assert not np.shares_memory(source_image, pixels)

    def test_uint8_view_converts_the_retained_source_image(self, mocker: MockerFixture) -> None:
        """A uint8 negative-stride view is converted from the retained ``source_image``, not copied a second time.

        ``source_image`` is already a positive-stride copy of the view, so conversion reuses it.
        """
        model = _DummyRFDETR()
        view = np.full((17, 29, 3), (1, 127, 255), dtype=np.uint8)[:, :, ::-1]
        converter_spy = mocker.patch(
            "rfdetr._prediction.core._uint8_image_to_chw_view", wraps=core._uint8_image_to_chw_view
        )

        detections = model.predict(view)

        converter_spy.assert_called_once()
        assert converter_spy.call_args.args[0] is detections.metadata["source_image"]

    @pytest.mark.parametrize(
        "image",
        [
            pytest.param(np.zeros((17, 58, 3), dtype=np.uint8)[:, ::2], id="uint8_positive_step"),
            pytest.param(np.zeros((17, 58, 3), dtype=np.float32)[:, ::2], id="float32_positive_step"),
        ],
    )
    def test_non_negative_stride_views_are_converted_without_a_copy(
        self, image: np.ndarray[Any, Any], mocker: MockerFixture
    ) -> None:
        """Positive-step views still hand the caller's own array to the tensor conversion."""
        model = _DummyRFDETR()
        converter_spy = mocker.patch(
            "rfdetr._prediction.core._uint8_image_to_chw_view", wraps=core._uint8_image_to_chw_view
        )
        to_tensor_spy = mocker.patch("rfdetr._prediction.core.F.to_tensor", wraps=F.to_tensor)

        model.predict(image)

        converted = [call.args[0] for call in converter_spy.call_args_list + to_tensor_spy.call_args_list]
        assert len(converted) == 1, f"expected one tensor conversion, got {len(converted)}"
        assert converted[0] is image, "a view torch.from_numpy accepts must not be copied before conversion"


@pytest.fixture
def forbid_range_scan(mocker: MockerFixture) -> None:
    """Make any pixel-range reduction fail the test.

    ``_normalization_tensors`` checks its std with ``Tensor.any()`` whenever its cache is cold, so it is replaced to
    isolate the image-range scans, whatever ran before the test.
    """
    mocker.patch("rfdetr._prediction.core._normalization_tensors", return_value=_UNIT_NORMALIZATION)
    mocker.patch.object(torch.Tensor, "any", side_effect=AssertionError("unexpected range scan"))
    mocker.patch.object(torch.Tensor, "all", side_effect=AssertionError("unexpected range scan"))


class TestPredictPixelRangeValidation:
    """``predict()`` rejects out-of-[0, 1] tensor inputs, although the range check is deferred past the conversion loop.

    The check used to raise inline, per image (see the ``pending_checks`` comment in ``detr.py``).
    """

    def test_raises_for_pixel_value_above_one(self) -> None:
        """A tensor with any pixel above 1 still raises after the range check moved off the hot path."""
        model = _DummyRFDETR()
        img = torch.zeros(3, 8, 8)
        img[0, 0, 0] = 1.5

        with pytest.raises(ValueError, match="pixel values above 1"):
            model.predict(img)

    @pytest.mark.parametrize("as_tensor", [False, True])
    @pytest.mark.parametrize("include_source_image", [False, True])
    def test_nan_pixels_raise_before_forward(self, as_tensor: bool, include_source_image: bool) -> None:
        """NaN pixels raise a range error even when NumPy invalid operations are configured to raise."""
        model = _DummyRFDETR()
        array = np.full((8, 8, 3), 0.5, dtype=np.float32)
        array[0, 0, 0] = np.nan
        image = torch.from_numpy(array).permute(2, 0, 1) if as_tensor else array
        seen: list[torch.Tensor] = []

        with (
            model.model.model.register_forward_pre_hook(_record_model_inputs(seen)),
            np.errstate(invalid="raise"),
            pytest.raises(ValueError, match="NaN"),
        ):
            model.predict(image, include_source_image=include_source_image)

        assert not seen

    def test_valid_images_do_not_raise(self) -> None:
        """A batch of in-range tensors including both endpoints is accepted."""
        model = _DummyRFDETR()
        img = torch.full((3, 8, 8), 0.5)
        img[0, 0, :2] = torch.tensor([0.0, 1.0])

        model.predict([img, img])

    @pytest.mark.parametrize(
        "image",
        [
            pytest.param(PIL.Image.new("F", (8, 8), color=10_000.0), id="pil"),
            pytest.param(np.full((8, 8, 3), 255, dtype=np.uint8), id="uint8_numpy"),
        ],
    )
    @pytest.mark.usefixtures("forbid_range_scan")
    def test_known_valid_converted_image_skips_range_scans(self, image: PIL.Image.Image | np.ndarray[Any, Any]) -> None:
        """PIL conversion and uint8 NumPy scaling already guarantee values in [0, 1]."""
        model = _DummyRFDETR()

        model.predict(image, include_source_image=False)

    @pytest.mark.usefixtures("forbid_range_scan")
    def test_known_valid_url_skips_range_scans(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A successful URL fetch becomes a PIL image and must bypass range scans."""
        model = _DummyRFDETR()

        def fake_get(url: str, **kwargs: object) -> _FakeResponse:
            """Return a valid image response for the URL conversion boundary.

            Examples:
                >>> fake_get("https://example.com/image.png").status_code
                200
            """
            return _FakeResponse(content=_png_bytes(), status_code=200)

        monkeypatch.setattr(requests, "get", fake_get)

        model.predict("https://example.com/image.png", include_source_image=False)

    def test_mixed_known_valid_and_float_numpy_images_still_check_each_image(self) -> None:
        """A known-valid first image must not suppress a later float image's range error."""
        model = _DummyRFDETR()
        known_valid = PIL.Image.new("RGB", (8, 8), color=(255, 255, 255))
        out_of_range = np.full((8, 8, 3), 1.5, dtype=np.float32)

        with pytest.raises(ValueError, match="pixel values above 1"):
            model.predict([known_valid, out_of_range], include_source_image=False)

    @pytest.mark.usefixtures("forbid_range_scan")
    def test_known_valid_file_path_skips_range_scans(self, tmp_path: Path) -> None:
        """A local file path decodes to known-valid ``uint8`` pixels, so it skips the range scan too."""
        img_path = tmp_path / "known_valid.png"
        PIL.Image.new("RGB", (8, 8), color=(255, 255, 255)).save(str(img_path))
        model = _DummyRFDETR()

        model.predict(str(img_path), include_source_image=False)

    def test_mixed_local_file_and_float_numpy_images_still_check_each_image(self, tmp_path: Path) -> None:
        """A natively decoded file must not suppress a later float image's range error."""
        img_path = tmp_path / "known_valid.png"
        PIL.Image.new("RGB", (8, 8), color=(255, 255, 255)).save(str(img_path))
        out_of_range = np.full((8, 8, 3), 1.5, dtype=np.float32)

        with pytest.raises(ValueError, match="pixel values above 1"):
            _DummyRFDETR().predict([str(img_path), out_of_range], include_source_image=False)

    @pytest.mark.usefixtures("forbid_range_scan")
    def test_known_valid_image_skips_range_scans_with_source_image_capture(self) -> None:
        """The scan skip must still apply under ``include_source_image=True``, the public default."""
        model = _DummyRFDETR()
        image = PIL.Image.new("RGB", (8, 8), color=(255, 255, 255))

        model.predict(image)

    @pytest.mark.parametrize(
        ("value", "expected_message"),
        [
            pytest.param(1.5, "pixel values above 1", id="above_one"),
            pytest.param(-0.5, "pixel values below 0", id="below_zero"),
        ],
    )
    def test_float_numpy_image_still_checks_range(self, value: float, expected_message: str) -> None:
        """Floating NumPy input can preserve values outside [0, 1] on either bound, so it still needs validation."""
        model = _DummyRFDETR()
        image = np.full((8, 8, 3), value, dtype=np.float32)

        with pytest.raises(ValueError, match=expected_message):
            model.predict(image, include_source_image=False)

    @pytest.mark.parametrize(
        ("first_image_violation", "second_image_violation", "expected_message"),
        [
            pytest.param(1.5, -0.5, "pixel values above 1", id="first_image_above_wins"),
            pytest.param(-0.5, 1.5, "pixel values below 0", id="first_image_below_wins"),
        ],
    )
    def test_first_offending_image_in_input_order_determines_which_message_raises(
        self, first_image_violation: float, second_image_violation: float, expected_message: str
    ) -> None:
        """The first offending image in input order decides which range error is raised.

        Matches the original inline check's per-image precedence: image 0 is fully checked (both conditions) before
        image 1 is considered at all. This distinguishes it from a buggy "condition-first" implementation that would
        scan every image's "above" violations before any "below" ones and raise "above 1" from image 1 in the second
        case below instead of "below 0" from image 0.
        """
        first_image = torch.zeros(3, 8, 8)
        first_image[0, 0, 0] = first_image_violation
        second_image = torch.zeros(3, 8, 8)
        second_image[0, 0, 0] = second_image_violation
        model = _DummyRFDETR()

        with pytest.raises(ValueError, match=expected_message):
            model.predict([first_image, second_image])

    def test_all_images_are_processed_before_a_later_raise(self, mocker: MockerFixture) -> None:
        """A later, valid image is still converted and transferred when an earlier image makes the call raise.

        Regression pin for the deferred-check design: the original per-image inline raise stopped at the first failing
        image, while every image now has its conversion and transfer queued before any range-check result is forced to
        a Python bool.
        """
        invalid_first = torch.zeros(3, 8, 8)
        invalid_first[0, 0, 0] = 1.5
        valid_second = torch.full((3, 8, 8), 0.5)
        model = _DummyRFDETR()

        real_to = torch.Tensor.to
        transferred: list[bool] = []

        def to_spy(self: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
            """Record whether ``valid_second`` reached its ``.to()`` transfer.

            Examples:
                This test-local closure requires its enclosing tensors.
                >>> to_spy(valid_second, torch.device("cuda"))  # doctest: +SKIP
            """
            if self is valid_second:
                transferred.append(True)
            return real_to(self, *args, **kwargs)

        mocker.patch.object(torch.Tensor, "to", to_spy)

        with pytest.raises(ValueError, match="pixel values above 1"):
            model.predict([invalid_first, valid_second])

        assert transferred, "the later, valid image must still be transferred before the earlier image's error raises"

    @pytest.mark.gpu
    def test_mixed_cpu_and_cuda_tensor_images_are_each_checked_on_their_own_device(self) -> None:
        """Pins the reason ``pending_checks`` keeps one check per image instead of ``torch.stack``-ing them.

        Images in a single ``predict()`` call are not guaranteed to share a device, and stacking a CPU-resident and a
        CUDA-resident check result would raise ``RuntimeError`` instead of validating each on its own device.
        """
        model = _DummyRFDETR()
        model.model.device = torch.device("cuda", 0)
        cpu_valid = torch.full((3, 8, 8), 0.5)
        cuda_invalid = torch.full((3, 8, 8), 0.5, device="cuda")
        cuda_invalid[0, 0, 0] = 1.5

        with pytest.raises(ValueError, match="pixel values above 1"):
            model.predict([cpu_valid, cuda_invalid])

        # And the same mix with no violation must not raise.
        cuda_valid = torch.full((3, 8, 8), 0.5, device="cuda")
        model.predict([cpu_valid, cuda_valid])

    def test_range_violation_raises_before_shape_violation_on_the_same_image(self) -> None:
        """The range error is raised before the shape error for an image that is invalid on both.

        Matches the original inline check's within-image precedence, which raised the range error before ever reaching
        the shape check for that same image.

        Both checks are now deferred past the conversion loop, so this pins that the deferred range check still runs
        first in the post-loop raise order -- a tensor that is invalid on both axes at once must not surface the shape
        message instead.
        """
        model = _DummyRFDETR()
        wrong_channels_and_out_of_range = torch.zeros(4, 8, 8)
        wrong_channels_and_out_of_range[0, 0, 0] = 1.5

        with pytest.raises(ValueError, match="pixel values above 1"):
            model.predict(wrong_channels_and_out_of_range)

    @pytest.mark.parametrize("include_source_image", [False, True])
    def test_non_3d_tensor_raises_shape_error_not_an_unpacking_crash(self, include_source_image: bool) -> None:
        """A 2D tensor must raise the clear "Invalid tensor image shape" error, with or without source-image capture.

        A tensor with no channel dimension at all (not just the wrong channel count) must not crash with an internal
        ``ValueError: not enough values to unpack`` from ``h, w = img_tensor.shape[1:]``, now that the shape-check raise
        is deferred past that unpacking, and must validate before the default source-image conversion.
        """
        model = _DummyRFDETR()
        no_channel_dim = torch.zeros(4, 8)  # (H, W)-shaped, not (C, H, W)

        with pytest.raises(ValueError, match="Invalid tensor image shape"):
            model.predict(no_channel_dim, include_source_image=include_source_image)


class TestPredictShape:
    """Verify that ``predict(shape=...)`` controls the resize target.

    Regression tests for https://github.com/roboflow/rf-detr/issues/682.
    """

    @pytest.mark.parametrize(
        ("shape", "expected_size"),
        [
            pytest.param(None, [28, 28], id="default-resolution"),
            pytest.param((378, 672), [378, 672], id="rectangular"),
            pytest.param((56, 56), [56, 56], id="square-differs-from-resolution"),
            pytest.param((np.int64(378), np.int64(672)), [378, 672], id="numpy_int64"),
            pytest.param((np.int32(378), np.int32(672)), [378, 672], id="numpy_int32"),
            pytest.param((torch.tensor(378), torch.tensor(672)), [378, 672], id="torch_scalar"),
        ],
    )
    def test_resize_target(self, shape: tuple | None, expected_size: list[int], mocker: MockerFixture) -> None:
        """Resize targets the requested ``shape`` (integer-like types included), else ``(resolution, resolution)``.

        Regression test for #682: ``predict()`` must honour ``shape`` instead of falling back to the model resolution,
        and accepts integer-like types (NumPy, torch) through the ``__index__`` protocol.
        """
        model = _DummyRFDETR()
        img = PIL.Image.new("RGB", (100, 80), color=(64, 64, 64))
        mock_resize = mocker.patch("rfdetr._prediction.core.F.resize", wraps=F.resize)

        model.predict(img, shape=shape)  # type: ignore[arg-type]

        assert list(mock_resize.call_args[0][1]) == expected_size

    @pytest.mark.parametrize(
        "bad_shape",
        [
            pytest.param((378, 671), id="width_not_div_14"),  # 671 % 14 != 0
            pytest.param((371, 672), id="height_not_div_14"),  # 371 % 14 != 0
        ],
    )
    def test_shape_not_divisible_by_14_raises(self, bad_shape: tuple[int, int]) -> None:
        """Predict() must reject shapes with dimensions not divisible by 14."""
        model = _DummyRFDETR()
        img = PIL.Image.new("RGB", (100, 80), color=(64, 64, 64))
        with pytest.raises(ValueError, match="divisible by 14"):
            model.predict(img, shape=bad_shape)

    @pytest.mark.parametrize(
        "bad_shape",
        [
            pytest.param((378.0, 672.0), id="float_dims"),
            pytest.param((378,), id="wrong_arity_one_element"),
            pytest.param((378, 672, 3), id="wrong_arity_three_elements"),
            pytest.param((0, 56), id="zero_height"),
            pytest.param((-14, 56), id="negative_height"),
            pytest.param((56, 0), id="zero_width"),
            pytest.param((56, -14), id="negative_width"),
            pytest.param((True, 56), id="bool_height"),
            pytest.param((56, False), id="bool_width"),
        ],
    )
    def test_invalid_shape_raises(self, bad_shape: tuple[int | float | bool, ...]) -> None:
        """Predict() must raise ValueError for invalid shape values."""
        model = _DummyRFDETR()
        img = PIL.Image.new("RGB", (100, 80), color=(64, 64, 64))
        with pytest.raises(ValueError, match="shape"):
            model.predict(img, shape=bad_shape)  # type: ignore[arg-type]


class TestPredictResizeMatchesTrainingInterpolation:
    """Verify ``predict()`` resize matches the training-time interpolation.

    Regression test for https://github.com/roboflow/rf-detr/issues/1203.

    Training/validation uses Albumentations ``Resize`` (cv2 bilinear, no
    antialiasing). torchvision's ``F.resize`` defaults to antialiased
    bilinear, which drifts bbox/confidence values relative to the
    pretrained checkpoints' reference preprocessing. ``predict()`` defaults to
    ``antialias=False`` to preserve that behaviour and export parity, and
    ``antialias=True`` opts in for checkpoints trained with antialiased resizing.
    """

    @pytest.mark.parametrize("use_facade", [False, True])
    @pytest.mark.parametrize(
        ("predict_kwargs", "expected_antialias"),
        [
            pytest.param({}, False, id="default"),
            pytest.param({"antialias": False}, False, id="explicit-off"),
            pytest.param({"antialias": True}, True, id="opt-in"),
        ],
    )
    def test_resize_antialias_flag(
        self, predict_kwargs: dict[str, bool], expected_antialias: bool, use_facade: bool, mocker: MockerFixture
    ) -> None:
        """``predict()`` passes the requested ``antialias`` flag to ``F.resize``; the default is ``False``."""
        native_model = _DummyRFDETR()
        model = RFDETRInference(native_model) if use_facade else native_model
        img = PIL.Image.new("RGB", (100, 80), color=(64, 64, 64))

        mock_resize = mocker.patch("rfdetr._prediction.core.F.resize", wraps=F.resize)
        model.predict(img, **predict_kwargs)

        assert mock_resize.call_args.kwargs.get("antialias") is expected_antialias, (
            "predict() must resize with antialias=False by default (the #1203 contract: the antialias-free "
            "bilinear resize, cv2.INTER_LINEAR, used during training and by exported models) and honour "
            "an explicit antialias request."
        )

    @pytest.mark.parametrize("antialias", [False, True])
    def test_streamed_resize_antialias_flag(self, antialias: bool, mocker: MockerFixture) -> None:
        """Streamed facade prediction resizes each lazy batch with the requested ``antialias`` flag.

        The lazy path predicts batches after the call returns, so it must carry the flag into every batch rather than
        read it once from the call that created the generator.
        """
        predictor = RFDETRInference(_DummyRFDETR())
        img = PIL.Image.new("RGB", (100, 80), color=(64, 64, 64))

        mock_resize = mocker.patch("rfdetr._prediction.core.F.resize", wraps=F.resize)
        list(predictor.predict([img], stream=True, antialias=antialias))

        assert mock_resize.call_args.kwargs.get("antialias") is antialias

    def test_antialias_changes_resize_and_matches_reference(self) -> None:
        """``antialias=True`` feeds the model an antialiased resize that differs from the default one."""
        model = _DummyRFDETR()
        resolution = model.model.resolution
        # A one-pixel checkerboard several times larger than the resolution, where antialiasing visibly averages.
        board = ((np.indices((resolution * 4, resolution * 4)).sum(axis=0) % 2) * 255).astype(np.uint8)
        images = [
            PIL.Image.fromarray(np.stack([board] * 3, axis=-1)),
            PIL.Image.fromarray(np.stack([board[:, : resolution * 3]] * 3, axis=-1)),
        ]
        model_inputs: list[torch.Tensor] = []

        model_module = model.model.model
        assert model_module is not None
        with model_module.register_forward_pre_hook(_record_model_inputs(model_inputs)):
            model.predict(images)
            model.predict(images, antialias=True)

        default_batch, antialiased_batch = model_inputs
        reference = torch.stack(
            [F.resize(F.to_tensor(image), [resolution, resolution], antialias=True) for image in images]
        )
        reference = F.normalize(reference, model.means, model.stds)
        assert not torch.allclose(default_batch, antialiased_batch, atol=1e-3)
        torch.testing.assert_close(antialiased_batch, reference)


class TestPredictMpsAntialiasFallback:
    """``predict()`` resize placement for a model whose device is MPS.

    No MPS hardware is needed: transfers to ``mps`` are recorded and simulated on the CPU, and the torch-version
    predicate that gates the fallback is patched, so both branches run on any installed torch.
    """

    @pytest.mark.parametrize(
        ("antialias", "mps_lacks_kernel", "expected_events", "expected_transfer_shapes"),
        [
            pytest.param(
                True,
                True,
                ["resize", "resize", "mps-transfer", "mps-tensor"],
                [(2, 3, 28, 28)],
                id="antialias-old-torch-resizes-on-cpu",
            ),
            pytest.param(
                True,
                False,
                ["mps-transfer", "mps-transfer", "resize", "resize", "mps-tensor"],
                [(3, 80, 100), (3, 48, 64)],
                id="antialias-new-torch-resizes-on-mps",
            ),
            pytest.param(
                False,
                True,
                ["mps-transfer", "mps-transfer", "resize", "resize", "mps-tensor"],
                [(3, 80, 100), (3, 48, 64)],
                id="no-antialias-resizes-on-mps",
            ),
        ],
    )
    def test_mps_resize_placement(
        self,
        antialias: bool,
        mps_lacks_kernel: bool,
        expected_events: list[str],
        expected_transfer_shapes: list[tuple[int, ...]],
        mocker: MockerFixture,
    ) -> None:
        """Only antialiasing on an MPS-kernel-less torch resizes on CPU, then moves one batch to MPS."""
        model = _DummyRFDETR()
        model.model.device = torch.device("mps")
        # Two sizes so a per-image transfer cannot pass for a single batch transfer.
        images = [
            PIL.Image.new("RGB", (100, 80), color=(64, 64, 64)),
            PIL.Image.new("RGB", (64, 48), color=(32, 32, 32)),
        ]
        real_to = torch.Tensor.to
        real_tensor = torch.tensor
        real_resize = F.resize
        resize_antialias: list[object] = []
        transfer_shapes: list[tuple[int, ...]] = []
        events: list[str] = []

        def to_spy(self: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
            """Record a transfer to ``mps`` and keep the tensor on the CPU.

            Examples:
                This test-local closure requires the captured real ``Tensor.to``.
                >>> to_spy(torch.zeros(1, 3, 4, 4), torch.device("mps"))  # doctest: +SKIP
            """
            target = args[0] if args else kwargs.get("device")
            if isinstance(target, torch.device) and target.type == "mps":
                transfer_shapes.append(tuple(self.shape))
                events.append("mps-transfer")
                return self
            return real_to(self, *args, **kwargs)

        def tensor_spy(data: object, **kwargs: object) -> torch.Tensor:
            """Record a tensor constructed on ``mps`` and build it on the CPU instead.

            Examples:
                This test-local closure requires the captured real ``torch.tensor``.
                >>> tensor_spy([[48, 64]], device=torch.device("mps"))  # doctest: +SKIP
            """
            device = kwargs.get("device")
            if isinstance(device, torch.device) and device.type == "mps":
                events.append("mps-tensor")
                kwargs["device"] = torch.device("cpu")
            return real_tensor(data, **kwargs)

        def resize_spy(tensor: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
            """Record each resize and the ``antialias`` flag it received, then run the real resize.

            Examples:
                This test-local closure requires the captured real ``F.resize``.
                >>> resize_spy(torch.zeros(3, 8, 8), [4, 4], antialias=False).shape  # doctest: +SKIP
                torch.Size([3, 4, 4])
            """
            events.append("resize")
            resize_antialias.append(kwargs.get("antialias"))
            return real_resize(tensor, *args, **kwargs)

        mocker.patch("rfdetr.detr._runtime._move_model_context_to_device")
        mocker.patch("rfdetr._prediction.core._mps_lacks_antialiased_resize", return_value=mps_lacks_kernel)
        mocker.patch.object(torch.Tensor, "to", to_spy)
        mocker.patch.object(torch, "tensor", tensor_spy)
        mocker.patch("rfdetr._prediction.core.F.resize", side_effect=resize_spy)

        model.predict(images, antialias=antialias)

        assert resize_antialias == [antialias, antialias]
        assert events == expected_events
        assert transfer_shapes == expected_transfer_shapes


class TestPredictPatchSize:
    """Predict() patch_size resolution and validation tests."""

    def _make_model_with_config(self, patch_size: int, num_windows: int) -> _DummyRFDETR:
        """Return a _DummyRFDETR whose model_config carries patch_size and num_windows."""
        model = _DummyRFDETR()
        model.model_config = SimpleNamespace(patch_size=patch_size, num_windows=num_windows, num_channels=3)
        return model

    @pytest.mark.parametrize(
        "patch_kwargs", [pytest.param({}, id="from-config"), pytest.param({"patch_size": 16}, id="explicit-matching")]
    )
    def test_patch_size_matching_config_does_not_raise(self, patch_kwargs: dict[str, int]) -> None:
        """Predict() reads patch_size from model_config unless the caller passes the same value explicitly."""
        # patch_size=16, num_windows=2 → block_size=32; shape=(64,64) is valid
        model = self._make_model_with_config(patch_size=16, num_windows=2)
        img = PIL.Image.new("RGB", (100, 80), color=(64, 64, 64))
        # Should not raise — 64 % 32 == 0
        model.predict(img, shape=(64, 64), **patch_kwargs)

    def test_shape_must_be_divisible_by_block_size(self) -> None:
        """Predict() rejects shapes not divisible by patch_size * num_windows."""
        # patch_size=16, num_windows=2 → block_size=32; shape (48, 64) fails (48%32==16)
        model = self._make_model_with_config(patch_size=16, num_windows=2)
        img = PIL.Image.new("RGB", (100, 80), color=(64, 64, 64))
        with pytest.raises(ValueError, match="divisible by 32"):
            model.predict(img, shape=(48, 64))

    @pytest.mark.parametrize("bad_patch_size", [0, -1, True, False])
    def test_invalid_patch_size_raises(self, bad_patch_size: int) -> None:
        """Predict() must raise ValueError when patch_size is not a positive integer."""
        model = _DummyRFDETR()
        img = PIL.Image.new("RGB", (100, 80), color=(64, 64, 64))
        with pytest.raises(ValueError, match="patch_size must be a positive integer"):
            model.predict(img, patch_size=bad_patch_size)  # type: ignore[arg-type]

    def test_patch_size_mismatch_raises(self) -> None:
        """Predict() must raise ValueError when caller's patch_size != model_config.patch_size."""
        # model has patch_size=16; passing patch_size=14 should raise immediately
        model = self._make_model_with_config(patch_size=16, num_windows=1)
        img = PIL.Image.new("RGB", (100, 80), color=(64, 64, 64))
        with pytest.raises(ValueError, match="does not match"):
            model.predict(img, shape=(16, 16), patch_size=14)

    @pytest.mark.parametrize("bad_num_windows", [0, -1, True])
    def test_invalid_num_windows_raises(self, bad_num_windows: int) -> None:
        """Predict() must raise ValueError when model_config.num_windows is not a positive integer."""
        model = self._make_model_with_config(patch_size=14, num_windows=1)
        model.model_config.num_windows = bad_num_windows
        img = PIL.Image.new("RGB", (100, 80), color=(64, 64, 64))
        with pytest.raises(ValueError, match="num_windows must be a positive integer"):
            model.predict(img, shape=(14, 14))

    def test_default_resolution_not_divisible_by_block_size_raises(self) -> None:
        """Predict() with shape=None must raise ValueError when model.resolution % block_size != 0."""
        # patch_size=14, num_windows=1 → block_size=14; set resolution=25 (not divisible)
        model = self._make_model_with_config(patch_size=14, num_windows=1)
        model.model.resolution = 25
        img = PIL.Image.new("RGB", (100, 80), color=(64, 64, 64))
        with pytest.raises(ValueError, match="default resolution"):
            model.predict(img)

    @pytest.mark.parametrize(
        ("resolution", "match"),
        [((28, 25), r"default resolution \(28, 25\)"), ((25, 28), r"default resolution \(25, 28\)")],
    )
    def test_non_square_default_resolution_is_checked_on_both_sides(
        self, resolution: tuple[int, int], match: str
    ) -> None:
        """Predict() with shape=None checks the height and the width of a ``(height, width)`` resolution."""
        model = self._make_model_with_config(patch_size=14, num_windows=1)
        model.model.resolution = resolution
        img = PIL.Image.new("RGB", (100, 80), color=(64, 64, 64))
        with pytest.raises(ValueError, match=match):
            model.predict(img)

    def test_non_square_default_resolution_error_names_the_pair(self) -> None:
        """The error for a ``(height, width)`` default names the whole pair, not only the side that does not divide."""
        # patch_size=16, num_windows=4 → block_size=64; 384 divides, 672 does not (672 % 64 == 32)
        model = self._make_model_with_config(patch_size=16, num_windows=4)
        model.model.resolution = (384, 672)
        img = PIL.Image.new("RGB", (100, 80), color=(64, 64, 64))
        with pytest.raises(ValueError, match=r"default resolution \(384, 672\) is not divisible by block_size=64"):
            model.predict(img)


class TestPredictMissingFourthChannelError:
    """The refusal of an image without a fourth channel names the input without leaking URL credentials."""

    def test_url_error_omits_user_info_query_and_fragment(self, mocker: MockerFixture) -> None:
        """A signed basic-auth URL returning an RGB image is named by scheme, host, port and path only."""
        mocker.patch.object(requests, "get", return_value=_FakeResponse(content=_png_bytes(), status_code=200))
        model = _DummyRFDETR()
        model.model_config.num_channels = 4
        model.means = [*model.means, model.means[0]]
        model.stds = [*model.stds, model.stds[0]]
        url = "https://alice:hunter2@images.example.com:8443/photos/cat.png?signature=s3cr3t#t0ken"

        with pytest.raises(ValueError, match="has no fourth channel") as excinfo:
            model.predict(url)

        message = str(excinfo.value)
        assert message.startswith("https://images.example.com:8443/photos/cat.png has no fourth channel")
        assert not any(secret in message for secret in ("alice", "hunter2", "signature", "s3cr3t", "t0ken"))


def _icns_wrapping_png(mode: str) -> PIL.Image.Image:
    """Return an unloaded ICNS image whose only icon is a 128 x 128 PNG of *mode*.

    Pillow reports every ICNS file as ``RGBA`` on open and takes the mode of the PNG inside only when it loads.

    Examples:
        >>> image = _icns_wrapping_png("LA")
        >>> image.mode
        'RGBA'
        >>> _ = image.load()
        >>> image.mode
        'LA'
    """
    png = io.BytesIO()
    PIL.Image.new(mode, (128, 128)).save(png, format="PNG")
    icon = b"ic07" + struct.pack(">I", 8 + len(png.getvalue())) + png.getvalue()
    return PIL.Image.open(io.BytesIO(b"icns" + struct.pack(">I", 8 + len(icon)) + icon))


class TestPredictModeChangingOnLoad:
    """A four-channel model checks the mode an image has after its pixels load, not the one its header reports."""

    @pytest.fixture
    def model(self) -> _DummyRFDETR:
        """A dummy model that takes four input channels."""
        model = _DummyRFDETR()
        model.model_config.num_channels = 4
        model.means = [*model.means, model.means[0]]
        model.stds = [*model.stds, model.stds[0]]
        return model

    def test_gray_alpha_behind_rgba_header_is_converted(self, model: _DummyRFDETR) -> None:
        """An ICNS file that loads as LA is converted to RGBA instead of failing the shape check."""
        detections = model.predict(_icns_wrapping_png("LA"))

        assert detections.metadata["source_image"].shape == (128, 128, 4)

    def test_rgb_behind_rgba_header_is_refused(self, model: _DummyRFDETR) -> None:
        """An ICNS file that loads as RGB is refused rather than given an invented opaque alpha."""
        with pytest.raises(ValueError, match="has no fourth channel"):
            model.predict(_icns_wrapping_png("RGB"))

    @pytest.mark.parametrize("error_type", [SyntaxError, ValueError])
    def test_decoder_error_on_load_raises_os_error(
        self, model: _DummyRFDETR, mocker: MockerFixture, error_type: type[Exception]
    ) -> None:
        """A decoder error raised while the pixels load surfaces as ``OSError``.

        Pillow reports some corrupt files with ``SyntaxError`` or ``ValueError`` only when it decodes them, and the
        dataset reader turns both into ``OSError``, so prediction raises the same type.
        """
        image = PIL.Image.new("RGBA", (28, 28))
        mocker.patch.object(image, "load", autospec=True, side_effect=error_type("broken pixel data"))

        with pytest.raises(OSError, match="broken pixel data"):
            model.predict(image)


class TestPredictNonRGBAutoConvert:
    """Predict() must silently convert non-RGB PIL images and file paths to RGB.

    Standard detector contract: callers pass images in any PIL mode (L, LA, RGBA, P …) and expect detection results,
    not opaque tensor-shape errors. Tensor inputs with wrong channel count are still the caller's error.
    """

    @pytest.mark.parametrize(
        "pil_mode",
        [
            pytest.param("L", id="grayscale-L"),
            pytest.param("LA", id="grayscale-with-alpha-LA"),
            pytest.param("RGBA", id="rgba"),
            pytest.param("P", id="palette-P"),
            pytest.param("CMYK", id="cmyk"),
        ],
    )
    def test_non_rgb_pil_image_returns_detections(self, pil_mode: str) -> None:
        """PIL images in any mode are auto-converted to RGB and return sv.Detections."""
        img = PIL.Image.new(pil_mode, (28, 28))
        model = _DummyRFDETR()
        detections = model.predict(img)
        assert isinstance(detections, sv.Detections)

    def test_grayscale_file_path_returns_detections(self, tmp_path: Path) -> None:
        """Grayscale image opened from a file path is auto-converted and returns sv.Detections."""
        img_path = tmp_path / "gray.png"
        PIL.Image.new("L", (28, 28)).save(str(img_path))
        model = _DummyRFDETR()
        detections = model.predict(str(img_path))
        assert isinstance(detections, sv.Detections)

    def test_wrong_channel_tensor_still_raises(self) -> None:
        """Tensor inputs with wrong channel count must still raise ValueError with helpful message."""
        # 1-channel tensor — caller is responsible for correct shape
        tensor = torch.rand(1, 28, 28)
        model = _DummyRFDETR()
        with pytest.raises(ValueError, match="PIL Image or a file path"):
            model.predict(tensor)


def _jpeg_file(path: Path, mode: str = "RGB", size: tuple[int, int] = (29, 17), **save_options: Any) -> Path:
    """Write a textured JPEG file in ``mode`` and return its path; ``save_options`` go to Pillow's JPEG writer.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as directory:
        ...     PIL.Image.open(_jpeg_file(Path(directory) / "a.jpg", subsampling=0)).size
        (29, 17)
    """
    width, height = size
    rgb = ((np.arange(height * width * 3).reshape(height, width, 3) * 37 + 13) % 256).astype(np.uint8)
    PIL.Image.fromarray(rgb).convert(mode).save(path, "JPEG", **save_options)
    return path


#: A CUDA device as the read-ahead workers receive it; the CPU tests below never run anything on it.
_CUDA = torch.device("cuda", 0)

#: JPEG files the GPU decodes: chroma subsampling, odd sizes, restart markers and a high quality.
_GPU_JPEGS = [
    pytest.param({"subsampling": 0}, id="4:4:4"),
    pytest.param({"subsampling": 1}, id="4:2:2"),
    pytest.param({"subsampling": 2}, id="4:2:0"),
    pytest.param({"subsampling": 2, "size": (641, 479)}, id="4:2:0-odd-size"),
    pytest.param({"subsampling": 1, "size": (333, 1)}, id="4:2:2-one-row"),
    pytest.param({"subsampling": 2, "restart_marker_blocks": 3}, id="4:2:0-restart-markers"),
    pytest.param({"subsampling": 0, "quality": 100}, id="4:4:4-quality-100"),
]


class TestGpuJpegDecode:
    """On CUDA, read-ahead workers leave suitable JPEG files encoded and the batch decodes them on the GPU.

    The GPU path must give the CPU decoder's exact pixels or not run: a header gate keeps grayscale, CMYK, RGB-coded and
    progressive files on the CPU, and the first file of each kind is compared against the CPU decode.
    """

    @pytest.fixture(autouse=True)
    def _fresh_comparisons(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Start every test with no recorded GPU-versus-CPU comparison."""
        monkeypatch.setattr(decode_module, "_GPU_JPEG_MATCHES", {})

    @pytest.fixture
    def _decode_on_the_current_stream(self, mocker: MockerFixture) -> None:
        """Skip the hop to the decode stream, which needs CUDA, so the CPU tests reach the nvjpeg calls they mock."""
        mocker.patch.object(decode_module, "_decode_on_own_stream", side_effect=decode_module._decode_with_nvjpeg)

    @pytest.mark.parametrize("options", _GPU_JPEGS)
    def test_baseline_colour_jpeg_stays_encoded(self, tmp_path: Path, options: dict[str, Any]) -> None:
        """A baseline YCbCr JPEG is only read and checked by the worker, keeping its chroma subsampling.

        These are the files the batch decodes with nvjpeg; decoding them on the worker would defeat the point.
        """
        path = _jpeg_file(tmp_path / "image.jpg", **options)

        decoded = core._decode_local_image(str(path), _CUDA)

        assert (type(decoded), getattr(decoded, "sampling", None)) == (core._EncodedJpeg, options["subsampling"])

    @pytest.mark.parametrize(
        ("mode", "options"),
        [
            pytest.param("RGB", {"progressive": True}, id="progressive"),
            pytest.param("L", {}, id="grayscale"),
            pytest.param("CMYK", {}, id="cmyk"),
        ],
    )
    def test_other_jpeg_decodes_on_the_worker(self, tmp_path: Path, mode: str, options: dict[str, Any]) -> None:
        """Progressive, grayscale and CMYK files decode on the CPU even when a GPU device is given.

        nvjpeg need not convert their colour the way libjpeg does, so they keep today's pixels.
        """
        path = _jpeg_file(tmp_path / "image.jpg", mode, **options)

        decoded = core._decode_local_image(str(path), _CUDA)

        assert isinstance(decoded, torch.Tensor)

    def test_png_decodes_on_the_worker(self, tmp_path: Path) -> None:
        """A PNG file decodes on the CPU even when a GPU device is given: nvjpeg reads JPEG only."""
        path = tmp_path / "image.png"
        PIL.Image.new("RGB", (8, 6), (1, 2, 3)).save(path)

        decoded = core._decode_local_image(str(path), _CUDA)

        assert isinstance(decoded, torch.Tensor)

    def test_kind_recorded_as_differing_decodes_on_the_worker(self, tmp_path: Path) -> None:
        """Once the GPU gave different pixels for a subsampling on a device, files of that kind decode on the CPU."""
        path = _jpeg_file(tmp_path / "image.jpg", subsampling=2)
        decode_module._GPU_JPEG_MATCHES[(0, 2)] = False

        decoded = core._decode_local_image(str(path), _CUDA)

        assert isinstance(decoded, torch.Tensor)

    def test_read_ahead_hands_the_gpu_device_to_its_workers(self, tmp_path: Path) -> None:
        """``_decode_ahead`` with a GPU device yields entries whose pending result is the encoded file."""
        path = _jpeg_file(tmp_path / "image.jpg")

        with ThreadPoolExecutor(1) as pool:
            (batch,) = pipelines._decode_ahead(iter([[str(path)]]), pool, _CUDA)
            result = batch[0].decoded.result()

        assert isinstance(result, core._EncodedJpeg)

    @pytest.mark.usefixtures("_decode_on_the_current_stream")
    def test_matching_gpu_pixels_are_kept(self, tmp_path: Path, mocker: MockerFixture) -> None:
        """When the first GPU decode of a kind equals the CPU decode, the GPU tensor is used and the match recorded."""
        encoded = core._decode_local_image(str(_jpeg_file(tmp_path / "image.jpg")), _CUDA)
        on_gpu = decode_module._decode_on_cpu(encoded.data)
        mocker.patch.object(decode_module, "decode_jpeg", return_value=[on_gpu])

        images = core._decode_jpegs_on_gpu([encoded], _CUDA)

        assert (images[0] is on_gpu, decode_module._GPU_JPEG_MATCHES) == (True, {(0, 2): True})

    @pytest.mark.usefixtures("_decode_on_the_current_stream")
    def test_differing_gpu_pixels_fall_back_to_the_cpu_decode(self, tmp_path: Path, mocker: MockerFixture) -> None:
        """When the first GPU decode of a kind differs, the CPU pixels are returned and the kind recorded as differing.

        This is the guard for a GPU whose nvjpeg backend rounds differently: predictions keep today's pixels.
        """
        encoded = core._decode_local_image(str(_jpeg_file(tmp_path / "image.jpg")), _CUDA)
        on_cpu = decode_module._decode_on_cpu(encoded.data)
        mocker.patch.object(decode_module, "decode_jpeg", return_value=[on_cpu ^ 1])

        images = core._decode_jpegs_on_gpu([encoded], _CUDA)

        assert (torch.equal(images[0], on_cpu), decode_module._GPU_JPEG_MATCHES) == (True, {(0, 2): False})

    @pytest.mark.usefixtures("_decode_on_the_current_stream")
    def test_nvjpeg_error_decodes_the_batch_on_the_cpu(self, tmp_path: Path, mocker: MockerFixture) -> None:
        """An nvjpeg error decodes every file of the batch on the CPU and keeps later files of those kinds there.

        nvjpeg refuses some corrupt files the CPU decoder tolerates, and a torchvision without nvjpeg refuses all.
        """
        first = core._decode_local_image(str(_jpeg_file(tmp_path / "0.jpg", subsampling=0)), _CUDA)
        second = core._decode_local_image(str(_jpeg_file(tmp_path / "2.jpg", subsampling=2)), _CUDA)
        mocker.patch.object(decode_module, "decode_jpeg", side_effect=RuntimeError("Not compiled with GPU support"))

        images = core._decode_jpegs_on_gpu([first, second], _CUDA)

        assert ([image.dtype for image in images], decode_module._GPU_JPEG_MATCHES) == (
            [torch.uint8, torch.uint8],
            {(0, 0): False, (0, 2): False},
        )

    @pytest.mark.usefixtures("_decode_on_the_current_stream")
    def test_one_refused_file_falls_back_alone(self, tmp_path: Path, mocker: MockerFixture) -> None:
        """A file nvjpeg refuses decodes on the CPU alone; the rest of its batch stays on the GPU path.

        A truncated JPEG makes nvjpeg fail the whole batched call while libjpeg still decodes it, and one such file in a
        large directory must not turn the GPU path off for every later batch.
        """
        good = core._decode_local_image(str(_jpeg_file(tmp_path / "good.jpg", subsampling=0)), _CUDA)
        bad = core._decode_local_image(str(_jpeg_file(tmp_path / "bad.jpg", subsampling=2)), _CUDA)

        def nvjpeg(data: Any, mode: Any, device: torch.device) -> torch.Tensor:
            """Refuse a batched call and the bad file, decode anything else as the CPU decoder does."""
            if isinstance(data, list) or data is bad.data:
                raise RuntimeError("Failed to decode batch")
            return decode_module._decode_on_cpu(data)

        mocker.patch.object(decode_module, "decode_jpeg", side_effect=nvjpeg)

        images = core._decode_jpegs_on_gpu([good, bad], _CUDA)

        assert ([image.dtype for image in images], decode_module._GPU_JPEG_MATCHES) == (
            [torch.uint8, torch.uint8],
            {(0, 0): True},
        )

    def test_non_cuda_batch_does_not_wait_for_its_decodes(self) -> None:
        """Off CUDA, the batch never waits for every decode up front, so each image is prepared as soon as it decodes.

        A pending future that never completes would block this call if it waited.
        """
        pending: Future[torch.Tensor | None] = Future()

        decoded = core._decode_prefetched_jpegs([core._PrefetchedImage("a.jpg", pending)], torch.device("mps"))

        assert decoded == {}

    def test_cuda_batch_decodes_only_its_encoded_files(self, mocker: MockerFixture) -> None:
        """On CUDA, only entries left encoded go to the GPU decoder, keyed by their place in the batch."""
        encoded = core._EncodedJpeg(torch.zeros(4, dtype=torch.uint8), 2)
        done_encoded: Future[Any] = Future()
        done_encoded.set_result(encoded)
        done_decoded: Future[Any] = Future()
        done_decoded.set_result(torch.zeros(3, 2, 2, dtype=torch.uint8))
        on_gpu = torch.ones(3, 2, 2, dtype=torch.uint8)
        gpu_decode = mocker.patch.object(core, "_decode_jpegs_on_gpu", return_value=[on_gpu])
        images = [
            core._PrefetchedImage("a.png", done_decoded),
            np.zeros((2, 2, 3), np.uint8),
            core._PrefetchedImage("b.jpg", done_encoded),
        ]

        decoded = core._decode_prefetched_jpegs(images, _CUDA)

        assert (decoded, gpu_decode.call_args.args) == ({2: on_gpu}, ([encoded], _CUDA))

    @pytest.mark.gpu
    @_requires_cuda
    @pytest.mark.parametrize("options", _GPU_JPEGS)
    def test_gpu_path_gives_the_cpu_pixels(self, tmp_path: Path, options: dict[str, Any]) -> None:
        """The GPU decode path returns the CPU decoder's exact pixels for every kind of JPEG file the gate sends to it.

        nvjpeg itself need not match libjpeg: on a Tesla T4, which has no hardware JPEG decoder, it differed for every
        chroma subsampling. The first-file comparison then sends that kind back to the CPU, so either way the pixels
        reaching preprocessing are the CPU decoder's.
        """
        encoded = core._decode_local_image(str(_jpeg_file(tmp_path / "image.jpg", **options)), _CUDA)

        (decoded,) = core._decode_jpegs_on_gpu([encoded], _CUDA)

        torch.testing.assert_close(decoded.cpu(), decode_module._decode_on_cpu(encoded.data), rtol=0, atol=0)

    @pytest.mark.gpu
    @_requires_cuda
    def test_decode_leaves_memory_the_current_stream_still_reads(self, tmp_path: Path) -> None:
        """The GPU decode does not write into memory the current stream freed while work queued on it still reads it.

        torchvision allocates nvjpeg's output on the caller's stream and writes it from its own stream, which does not
        wait. A tensor of the decoded image's size is freed while a copy of it waits behind a busy stream, as a batch's
        input is freed while its forward pass is still queued; allocated there, the decode overwrote it before the copy
        ran (garbage and NaN in the model input of a CI run).
        """
        encoded = core._decode_local_image(str(_jpeg_file(tmp_path / "image.jpg", size=(64, 48))), _CUDA)
        freed = torch.full((3, 48, 64), 7, dtype=torch.uint8, device=_CUDA)
        torch.cuda._sleep(2_000_000_000)
        copy = freed.clone()
        del freed

        core._decode_jpegs_on_gpu([encoded], _CUDA)

        torch.testing.assert_close(copy.cpu(), torch.full((3, 48, 64), 7, dtype=torch.uint8), rtol=0, atol=0)

    def _directory_inputs(self, root: Path, mocker: MockerFixture, samplings: frozenset[int]) -> list[torch.Tensor]:
        """Predict a directory of JPEG files on CUDA and return the model's input batches.

        The example is skipped: it needs a CUDA device.

        Examples:
            >>> TestGpuJpegDecode()._directory_inputs(root, mocker, frozenset())  # doctest: +SKIP
            [tensor(...), ...]
        """
        mocker.patch.object(decode_module, "_GPU_JPEG_SAMPLINGS", samplings)
        model = _DummyRFDETR()
        model.model.device = _CUDA
        batches: list[torch.Tensor] = []
        model.model.model.register_forward_pre_hook(_record_model_inputs(batches))
        RFDETRInference(model).predict(root, batch=2, include_source_image=False)
        return [batch.cpu() for batch in batches]

    @pytest.fixture
    def jpeg_dir(self, tmp_path: Path) -> Path:
        """Five JPEG files of slightly different sizes, one 4:4:4, one 4:2:2 and three 4:2:0, in sorted order."""
        _jpeg_file(tmp_path / "0.jpg", size=(64, 48), subsampling=0)
        _jpeg_file(tmp_path / "1.jpg", size=(65, 48), subsampling=1)
        _jpeg_file(tmp_path / "2.jpg", size=(66, 48), subsampling=2)
        _jpeg_file(tmp_path / "3.jpg", size=(67, 48), subsampling=2)
        _jpeg_file(tmp_path / "4.jpg", size=(68, 48), subsampling=2)
        return tmp_path

    @pytest.mark.gpu
    @_requires_cuda
    def test_directory_model_inputs_match_the_cpu_decode(self, jpeg_dir: Path, mocker: MockerFixture) -> None:
        """A directory of JPEG files reaches the model with the same input with the GPU decode path on or off.

        Whether nvjpeg keeps a kind depends on the GPU (a Tesla T4 sends every kind back to the CPU), so only the model
        input is asserted, not how many files nvjpeg decoded.
        """
        on_cpu = self._directory_inputs(jpeg_dir, mocker, frozenset())

        on_gpu = self._directory_inputs(jpeg_dir, mocker, frozenset({0, 1, 2}))

        torch.testing.assert_close(on_gpu, on_cpu, rtol=0, atol=0)
