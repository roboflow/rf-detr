# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for the calibration data shared by the static-quantization export paths.

``calibration_batches`` is the single reader behind the TensorRT INT8 export (and the OpenVINO one), so its contract is
exercised here directly rather than only through an export. Covered: which files a directory yields and in what order,
how an image is preprocessed, what a ``.npy`` file or an array must look like, how a ``.npy`` file is read, and the
refusals that keep a mismatched array from failing later inside a runtime.
"""

from __future__ import annotations

import inspect
import logging
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pytest
from PIL import Image

from rfdetr.export._runtime import calibration
from rfdetr.export._runtime.calibration import IMAGE_SUFFIXES, _arrays_from_samples, _image_paths, calibration_batches
from rfdetr.export._runtime.preprocess import IMAGENET_MEAN, IMAGENET_STD, preprocess_to_nchw
from tests.inference.helpers import _DummyRFDETR, _record_model_inputs


def _save_image(path: Path, *, mode: str = "RGB", size: tuple[int, int] = (12, 9), seed: int = 0) -> Path:
    """Write a seeded random image of the given PIL *mode* and ``(width, height)`` *size* to *path*.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     with Image.open(_save_image(Path(tmp) / "a.png", mode="L", size=(5, 3))) as image:
        ...         (image.mode, image.size)
        ('L', (5, 3))
    """
    pixels = np.random.default_rng(seed).integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(pixels, mode="RGB").convert(mode).save(path)
    return path


def _save_npy(path: Path, shape: tuple[int, ...], dtype: type = np.float32) -> Path:
    """Write a seeded random array of *shape* and *dtype* to *path*.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     np.load(_save_npy(Path(tmp) / "a.npy", (2, 3))).shape
        (2, 3)
    """
    np.save(path, np.random.default_rng(0).standard_normal(shape).astype(dtype))
    return path


class TestImagePaths:
    """A calibration directory yields its images sorted by name, capped at ``max_images``."""

    @pytest.fixture
    def directory(self, tmp_path: Path) -> Path:
        """A directory holding ``c.png``, ``a.jpg``, ``b.bmp`` and a text file that is not an image.

        Examples:
            A pytest fixture cannot be called directly.

            >>> directory(tmp_path)  # doctest: +SKIP
        """
        for name in ("c.png", "a.jpg", "b.bmp"):
            _save_image(tmp_path / name)
        (tmp_path / "notes.txt").write_text("not an image")
        return tmp_path

    @pytest.mark.parametrize(
        ("max_images", "expected"),
        [
            pytest.param(1, ["a.jpg"], id="one"),
            pytest.param(2, ["a.jpg", "b.bmp"], id="two"),
            pytest.param(3, ["a.jpg", "b.bmp", "c.png"], id="all"),
            pytest.param(100, ["a.jpg", "b.bmp", "c.png"], id="more-than-there-are"),
        ],
    )
    def test_images_are_sorted_by_name_and_capped(self, directory: Path, max_images: int, expected: list[str]) -> None:
        """Images are listed in name order and capped at max_images.

        A stable choice makes two exports from the same folder calibrate on the same images.
        """
        assert [p.name for p in _image_paths(directory, max_images)] == expected

    @pytest.mark.parametrize("suffix", sorted(IMAGE_SUFFIXES))
    def test_every_supported_suffix_is_read(self, tmp_path: Path, suffix: str) -> None:
        """Every supported image suffix is listed."""
        (tmp_path / f"image{suffix}").write_bytes(b"")
        assert [p.name for p in _image_paths(tmp_path, 5)] == [f"image{suffix}"]

    @pytest.mark.parametrize("name", ["IMAGE.JPG", "image.Png", "image.JPEG"])
    def test_suffix_is_matched_case_insensitively(self, tmp_path: Path, name: str) -> None:
        """Image suffixes are matched case-insensitively."""
        (tmp_path / name).write_bytes(b"")
        assert [p.name for p in _image_paths(tmp_path, 5)] == [name]

    @pytest.mark.parametrize("name", ["notes.txt", "image.gif", "image.tiff", "image", "image.jpg.bak"])
    def test_other_files_are_not_images(self, tmp_path: Path, name: str) -> None:
        """Files without an image suffix are not images, so a directory of them is refused."""
        (tmp_path / name).write_bytes(b"")
        with pytest.raises(ValueError, match="No calibration images found"):
            _image_paths(tmp_path, 5)

    def test_empty_directory_is_refused(self, tmp_path: Path) -> None:
        """A directory with no files is refused, naming the supported suffixes."""
        with pytest.raises(ValueError, match="Supported suffixes"):
            _image_paths(tmp_path, 5)


class TestArraysFromSamples:
    """A preprocessed array is checked against the graph, then split into one single-sample batch per row."""

    @pytest.mark.parametrize(
        "shape",
        [
            pytest.param((3, 8, 8), id="rank-3"),
            pytest.param((8, 8), id="rank-2"),
            pytest.param((1, 1, 3, 8, 8), id="rank-5"),
        ],
    )
    def test_rank_other_than_four_is_refused(self, shape: tuple[int, ...]) -> None:
        """An array whose rank is not four is refused."""
        with pytest.raises(ValueError, match="must be rank 4"):
            list(_arrays_from_samples(np.zeros(shape, np.float32), height=8, width=8, channels=3))

    @pytest.mark.parametrize(("height", "width"), [(8, 6), (6, 8), (16, 16)])
    def test_spatial_mismatch_is_refused(self, height: int, width: int) -> None:
        """An array whose height or width differs from the graph is refused."""
        with pytest.raises(ValueError, match="but the graph expects"):
            list(_arrays_from_samples(np.zeros((1, 3, height, width), np.float32), height=8, width=8, channels=3))

    @pytest.mark.parametrize("channels", [1, 2, 4])
    def test_channel_mismatch_is_refused(self, channels: int) -> None:
        """An array whose channel count differs from the graph is refused."""
        with pytest.raises(ValueError, match=f"has {channels} channel"):
            list(_arrays_from_samples(np.zeros((1, channels, 8, 8), np.float32), height=8, width=8, channels=3))

    def test_empty_array_yields_nothing(self) -> None:
        """An array with no samples yields no batches."""
        assert list(_arrays_from_samples(np.zeros((0, 3, 8, 8), np.float32), height=8, width=8, channels=3)) == []

    @pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
    def test_each_sample_is_a_float32_batch_of_one(self, dtype: type) -> None:
        """Each sample becomes a float32 batch of one with its values preserved."""
        samples = np.random.default_rng(0).standard_normal((3, 3, 4, 4)).astype(dtype)
        batches = list(_arrays_from_samples(samples, height=4, width=4, channels=3))
        assert [(b.shape, b.dtype) for b in batches] == [((1, 3, 4, 4), np.float32)] * 3
        np.testing.assert_array_equal(np.concatenate(batches), samples.astype(np.float32))

    def test_each_unnormalized_sample_is_warned_about(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Raw 0-255 pixels stored as floats calibrate wrong, so every such sample gets its own warning."""
        monkeypatch.setattr(logging.getLogger("rf-detr"), "propagate", True)
        samples = np.random.default_rng(0).uniform(0, 255, (2, 3, 4, 4)).astype(np.float32)
        with caplog.at_level(logging.WARNING, logger="rf-detr"):
            list(_arrays_from_samples(samples, height=4, width=4, channels=3))
        # pytest>=9.1 also attaches caplog to the non-propagating "rf-detr" logger, so with propagation forced on above
        # each record is captured twice, as the same object; dropping repeated objects keeps a warning logged twice.
        assert [record.getMessage().split(" spans")[0] for record in dict.fromkeys(caplog.records)] == [
            "Calibration sample 0",
            "Calibration sample 1",
        ]

    @pytest.mark.filterwarnings("ignore:overflow encountered in cast:RuntimeWarning")
    def test_float64_sample_beyond_float32_range_is_warned_about_and_still_yielded(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A float64 value that overflows float32 becomes inf on conversion, which the range warning reports."""
        monkeypatch.setattr(logging.getLogger("rf-detr"), "propagate", True)
        samples = np.full((1, 3, 4, 4), 1e300, dtype=np.float64)
        with caplog.at_level(logging.WARNING, logger="rf-detr"):
            batches = list(_arrays_from_samples(samples, height=4, width=4, channels=3))
        assert len(batches) == 1
        # Repeated objects are one emission under pytest>=9.1; see test_each_unnormalized_sample_is_warned_about.
        assert [record.getMessage().split(" spans")[0] for record in dict.fromkeys(caplog.records)] == [
            "Calibration sample 0"
        ]

    def test_normalized_extremes_are_not_warned_about(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A black and a white image, normalized as predict() does, reach the range's edges and pass silently."""
        monkeypatch.setattr(logging.getLogger("rf-detr"), "propagate", True)
        mean, std = np.array(IMAGENET_MEAN)[:, None, None], np.array(IMAGENET_STD)[:, None, None]
        samples = ((np.stack([np.zeros((3, 4, 4)), np.ones((3, 4, 4))]) - mean) / std).astype(np.float32)
        with caplog.at_level(logging.WARNING, logger="rf-detr"):
            list(_arrays_from_samples(samples, height=4, width=4, channels=3))
        assert caplog.records == []


class TestPreprocessToNchw:
    """Image preprocessing reports channel mismatches even without a file path."""

    @pytest.mark.parametrize("channels", [4, 5])
    def test_missing_channels_reports_both_counts(self, channels: int) -> None:
        """A model requiring more bands than RGB gets an error naming both counts."""
        with pytest.raises(ValueError, match=rf"3 channels.*num_channels={channels}"):
            preprocess_to_nchw(Image.new("RGB", (8, 8)), height=8, width=8, channels=channels)


class TestCalibrationBatches:
    """``calibration_batches`` accepts a directory, a ``.npy`` path or an array, and refuses what it cannot read."""

    def test_a_non_verbose_pass_logs_no_range_warning(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """``verbose=False`` skips the per-sample range warning that an unnormalized array otherwise gets.

        The TensorRT detection export reads the same array three times; only its first pass should report the samples.
        """
        monkeypatch.setattr(logging.getLogger("rf-detr"), "propagate", True)
        samples = np.random.default_rng(0).uniform(0, 255, (2, 3, 4, 4)).astype(np.float32)
        with caplog.at_level(logging.WARNING, logger="rf-detr"):
            list(calibration_batches(samples, height=4, width=4, verbose=False))
        assert caplog.records == []

    def test_missing_path_is_refused(self, tmp_path: Path) -> None:
        """A calibration path that does not exist is refused."""
        with pytest.raises(ValueError, match="does not exist"):
            next(calibration_batches(tmp_path / "missing", height=8, width=8))

    @pytest.mark.parametrize("name", ["images.npz", "images.txt", "images", "images.jpg"])
    def test_file_that_is_not_a_npy_array_is_refused(self, tmp_path: Path, name: str) -> None:
        """A file that is not a .npy array is refused."""
        (tmp_path / name).write_bytes(b"")
        with pytest.raises(ValueError, match="must be a .npy array"):
            next(calibration_batches(tmp_path / name, height=8, width=8))

    @pytest.mark.parametrize("source", ["array", "npy"])
    @pytest.mark.parametrize(
        ("shape", "message"),
        [
            pytest.param((2, 3, 8), "must be rank 4", id="rank"),
            pytest.param((2, 1, 8, 8), "has 1 channel", id="channels"),
            pytest.param((2, 3, 8, 6), "but the graph expects", id="spatial"),
        ],
    )
    def test_array_that_does_not_match_the_graph_is_refused(
        self, tmp_path: Path, source: str, shape: tuple[int, ...], message: str
    ) -> None:
        """An array that does not match the graph is refused, whether given in memory or as a .npy file."""
        data: Any = _save_npy(tmp_path / "images.npy", shape) if source == "npy" else np.zeros(shape, np.float32)
        with pytest.raises(ValueError, match=message):
            list(calibration_batches(data, height=8, width=8, channels=3))

    @pytest.mark.parametrize("source", ["array", "npy"])
    def test_array_is_passed_through_unchanged(self, tmp_path: Path, source: str) -> None:
        """A valid array reaches the batches unchanged, whether given in memory or as a .npy file."""
        samples = np.random.default_rng(1).standard_normal((3, 3, 8, 8)).astype(np.float32)
        np.save(tmp_path / "images.npy", samples)
        data: Any = tmp_path / "images.npy" if source == "npy" else samples
        batches = list(calibration_batches(data, height=8, width=8))
        np.testing.assert_array_equal(np.concatenate(batches), samples)

    def test_npy_file_reaches_the_samples_memory_mapped(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        """A .npy file is memory-mapped rather than loaded into memory."""
        path = _save_npy(tmp_path / "images.npy", (2, 3, 8, 8))
        spy = mock.Mock(wraps=calibration._arrays_from_samples)
        monkeypatch.setattr(calibration, "_arrays_from_samples", spy)
        assert len(list(calibration_batches(path, height=8, width=8))) == 2
        assert isinstance(spy.call_args.args[0], np.memmap)

    @pytest.mark.parametrize("mode", ["RGB", "RGBA", "L", "P"])
    def test_directory_images_are_preprocessed_as_predict_does(self, tmp_path: Path, mode: str) -> None:
        """Directory images are preprocessed exactly as predict does."""
        path = _save_image(tmp_path / "image.png", mode=mode, size=(20, 14))
        (batch,) = calibration_batches(tmp_path, height=8, width=10)
        with Image.open(path) as image:
            np.testing.assert_array_equal(batch, preprocess_to_nchw(image, height=8, width=10))

    @pytest.mark.parametrize("channels", [1, 3])
    def test_directory_16_bit_png_matches_prediction_tensor(self, tmp_path: Path, channels: int) -> None:
        """Static INT8 directory calibration and prediction feed the same normalized 16-bit ramp to the model."""
        path = tmp_path / "depth.png"
        levels = np.repeat(np.array([0, 257, 32768, 65535], dtype=np.uint16), 7)
        Image.fromarray(np.tile(levels, (28, 1))).save(path)

        model = _DummyRFDETR()
        model.model_config.num_channels = channels
        model.means = model.means[:channels]
        model.stds = model.stds[:channels]
        inputs = []
        with model.model.model.register_forward_pre_hook(_record_model_inputs(inputs)):
            model.predict(path, antialias=False, include_source_image=False)

        (batch,) = calibration_batches(tmp_path, height=28, width=28, channels=channels, verbose=False)
        np.testing.assert_array_equal(batch, inputs[0].numpy())

    @pytest.mark.parametrize("bands", [4, 2])
    def test_directory_stored_alpha_matches_prediction(self, tmp_path: Path, bands: int) -> None:
        """RGBA and grayscale PNGs with alpha give four-channel models the same pixels as prediction."""
        path = tmp_path / "alpha.png"
        pixels = np.random.default_rng(42).integers(0, 256, (36, 40, bands), dtype=np.uint8)
        Image.fromarray(pixels).save(path)

        model = _DummyRFDETR()
        model.model_config.num_channels = 4
        model.means = [*model.means, model.means[0]]
        model.stds = [*model.stds, model.stds[0]]
        inputs = []
        with model.model.model.register_forward_pre_hook(_record_model_inputs(inputs)):
            model.predict(path, antialias=False, include_source_image=False)

        (batch,) = calibration_batches(tmp_path, height=28, width=28, channels=4, verbose=False)
        np.testing.assert_array_equal(batch, inputs[0].numpy())

    @pytest.mark.parametrize("channels", [4, 5])
    def test_directory_names_image_missing_channels(self, tmp_path: Path, channels: int) -> None:
        """An RGB file cannot supply extra channels and the error identifies the file and model requirement."""
        _save_image(tmp_path / "color.png")
        with pytest.raises(ValueError, match=rf"color\.png.*num_channels={channels}"):
            next(calibration_batches(tmp_path, height=8, width=8, channels=channels, verbose=False))

    def test_grayscale_graph_gets_one_channel(self, tmp_path: Path) -> None:
        """A single-channel graph gets one-channel batches."""
        _save_image(tmp_path / "image.png", mode="RGB")
        (batch,) = calibration_batches(tmp_path, height=8, width=8, channels=1)
        assert batch.shape == (1, 1, 8, 8)

    @pytest.mark.parametrize("max_images", [1, 2, 3])
    def test_directory_is_capped_at_max_images(self, tmp_path: Path, max_images: int) -> None:
        """A directory is read up to max_images images."""
        for index in range(3):
            _save_image(tmp_path / f"{index}.png", seed=index)
        assert len(list(calibration_batches(tmp_path, height=8, width=8, max_images=max_images))) == max_images

    def test_images_are_read_one_at_a_time(self, tmp_path: Path) -> None:
        """Images are decoded lazily, one per step."""
        _save_image(tmp_path / "0.png")
        (tmp_path / "1.png").write_bytes(b"not an image")
        batches = calibration_batches(tmp_path, height=8, width=8)
        assert next(batches).shape == (1, 3, 8, 8)  # the unreadable second file is only opened by the next step
        assert inspect.getgeneratorstate(batches) == inspect.GEN_SUSPENDED

    def test_empty_directory_is_refused(self, tmp_path: Path) -> None:
        """An empty directory is refused."""
        with pytest.raises(ValueError, match="No calibration images found"):
            next(calibration_batches(tmp_path, height=8, width=8))
