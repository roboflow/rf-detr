# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for the Kornia GPU augmentation pipeline builder: factories, warnings, defaults and backend resolution.

All tests in this module are CPU-compatible — Kornia operates on CPU tensors identically to GPU tensors, so no
``@pytest.mark.gpu`` is needed.
"""

import logging
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from rfdetr.config import AugmentationBackend
from rfdetr.datasets import kornia_transforms
from rfdetr.datasets._torchvision import RandomHorizontalFlip
from rfdetr.datasets.aug_configs import (
    AUG_AERIAL,
    AUG_AGGRESSIVE,
    AUG_CONSERVATIVE,
    AUG_INDUSTRIAL,
)
from rfdetr.datasets.coco import make_coco_transforms
from rfdetr.datasets.kornia_transforms import (
    KorniaPreResize,
    build_kornia_pipeline,
    resolve_augmentation_backend,
    resolve_backend_for_build,
    split_aug_config_for_gpu,
)
from rfdetr.datasets.transforms import AlbumentationsWrapper, Normalize
from tests._markers import _requires_albumentations, _requires_cuda, _requires_kornia
from tests.datasets.helpers import _logged_messages, _only_child


def _sharpness_sampler_range(transform: torch.nn.Module) -> tuple[float, float]:
    """Read the sampled ``sharpness`` range off a Kornia ``RandomSharpness`` transform.

    This intentionally reads a private Kornia implementation detail (``_param_generator.sampler_dict``) because no
    public equivalent exists: ``RandomSharpness(...).flags`` is empty (verified against the installed Kornia
    version), so the sampled range isn't reachable through any public attribute. If a future Kornia release
    renames or removes ``_param_generator``/``sampler_dict``, this raises a clear, actionable failure instead of a
    raw ``AttributeError``/``KeyError`` deep inside the test body.

    Args:
        transform: A ``kornia.augmentation.RandomSharpness`` instance (or equivalent) built with a sampled range.

    Returns:
        The sampled ``(low, high)`` bounds as floats.
    """
    try:
        sampler = transform._param_generator.sampler_dict["sharpness"]
        return float(sampler.low), float(sampler.high)
    except (AttributeError, KeyError) as exc:
        pytest.fail(
            "Kornia's RandomSharpness no longer exposes the sampled `sharpness` range via the private "
            f"`_param_generator.sampler_dict['sharpness']` path (no public alternative exists): {exc!r}. Update "
            "this helper to match Kornia's new internal parameter-generator shape."
        )


@_requires_kornia
class TestBuildKorniaPipeline:
    """build_kornia_pipeline returns a valid pipeline for every preset and rejects unknown transform keys."""

    @pytest.mark.parametrize(
        "config",
        [
            pytest.param(AUG_CONSERVATIVE, id="conservative"),
            pytest.param(AUG_AGGRESSIVE, id="aggressive"),
            pytest.param(AUG_AERIAL, id="aerial"),
            pytest.param(AUG_INDUSTRIAL, id="industrial"),
        ],
    )
    def test_each_preset_config(self, config):
        """Each named preset builds a pipeline without errors."""
        assert build_kornia_pipeline(config, 560) is not None, "a preset must build a non-None pipeline"

    @pytest.mark.parametrize(
        ("config", "bad_key"),
        [
            pytest.param({"FooBarTransform": {"p": 0.5}}, "FooBarTransform", id="unknown-only"),
            pytest.param(
                {"HorizontalFlip": {"p": 0.5}, "BogusTransform": {"p": 0.3}}, "BogusTransform", id="known-plus-unknown"
            ),
            # Deliberately out of scope: albumentations shifts additively, Kornia scales multiplicatively.
            pytest.param(
                {"HueSaturationValue": {"hue_shift_limit": 20}}, "HueSaturationValue", id="hue-saturation-value"
            ),
        ],
    )
    def test_unsupported_key_raises_value_error_naming_it(self, config, bad_key):
        """A transform key Kornia cannot build raises ValueError that names the offending key."""
        with pytest.raises(ValueError) as exc_info:
            build_kornia_pipeline(config, 560)

        assert bad_key in str(exc_info.value)

    def test_empty_config_returns_pipeline(self):
        """An empty config dict returns a valid (no-op) pipeline, not None."""
        assert build_kornia_pipeline({}, 560) is not None, "Empty config must still return a pipeline object"

    def test_to_gray_builds_random_grayscale(self):
        """``ToGray`` maps onto ``K.RandomGrayscale`` (issue #1227)."""
        pipeline = build_kornia_pipeline({"ToGray": {"p": 0.5}}, 560)
        transform_names = [child.__class__.__name__ for child in pipeline.children()]
        assert "RandomGrayscale" in transform_names

    def test_to_gray_keeps_three_channels_and_greys(self):
        """``ToGray`` matches Albumentations: grayscale content, still three channels."""
        pipeline = build_kornia_pipeline({"ToGray": {"p": 1.0}}, 560)
        image = torch.rand(1, 3, 32, 32)
        boxes = torch.tensor([[[0.0, 0.0, 10.0, 10.0]]])
        out, _ = pipeline(image, boxes)

        assert out.shape == image.shape, "ToGray must preserve the three-channel shape"
        # A greyscale image has identical values across the channel axis.
        assert torch.allclose(out[:, 0], out[:, 1], atol=1e-5)
        assert torch.allclose(out[:, 1], out[:, 2], atol=1e-5)

    @_requires_albumentations
    def test_to_gray_accepted_by_both_backends(self):
        """The same config is readable by the Albumentations backend too (issue #1227).

        ``ToGray`` resolved on Albumentations via ``getattr`` long before it was a Kornia built-in, so a config that
        worked on one backend raised on the other.
        """
        config = {"ToGray": {"p": 0.5}}
        assert build_kornia_pipeline(config, 560) is not None

        wrappers = AlbumentationsWrapper.from_config(config)
        assert len(wrappers) == 1, (
            "from_config(strict=False) silently drops unresolved transforms, so length must be checked"
        )
        built_names = [t.__class__.__name__ for t in wrappers[0].transform.transforms]
        assert "ToGray" in built_names, f"expected a ToGray transform, got {built_names}"

    def test_to_gray_defaults_p_to_point_five_when_omitted(self):
        """Omitting p resolves to 0.5, matching Albumentations (not Kornia's native 0.1 default)."""
        pipeline = build_kornia_pipeline({"ToGray": {}}, 560)
        to_gray = next(child for child in pipeline.children() if child.__class__.__name__ == "RandomGrayscale")
        assert to_gray.p == pytest.approx(0.5)

    def test_to_gray_p_zero_is_a_no_op(self):
        """p=0.0 never applies: forward pass returns the input unchanged."""
        pipeline = build_kornia_pipeline({"ToGray": {"p": 0.0}}, 560)
        image = torch.rand(1, 3, 32, 32)
        boxes = torch.tensor([[[0.0, 0.0, 10.0, 10.0]]])
        out, _ = pipeline(image, boxes)

        assert torch.equal(out, image), "p=0.0 must never apply ToGray"

    def test_to_gray_ignores_method_and_num_output_channels_on_kornia(self):
        """method/num_output_channels have no Kornia equivalent and are currently ignored there.

        Pins the divergence documented on ``_make_to_gray``: Albumentations honors both, Kornia always uses BT.601
        weights and returns 3 channels. If this is ever fixed, this test should be updated to assert the new (parity)
        behavior instead.
        """
        pipeline = build_kornia_pipeline({"ToGray": {"method": "max", "num_output_channels": 1, "p": 1.0}}, 560)
        image = torch.rand(1, 3, 32, 32)
        boxes = torch.tensor([[[0.0, 0.0, 10.0, 10.0]]])
        out, _ = pipeline(image, boxes)

        assert out.shape == image.shape, "num_output_channels=1 is currently ignored -- output stays 3-channel"
        assert torch.allclose(out[:, 0], out[:, 1], atol=1e-5), "method='max' is currently ignored on Kornia"

    @pytest.mark.parametrize(
        "config",
        [
            pytest.param({"GaussianBlur": {"blur_limit": (3, 7), "p": 0.5}}, id="blur_limit-pair"),
            pytest.param({"GaussianBlur": {"sigma": 1.5, "p": 0.5}}, id="sigma-scalar"),
            pytest.param({"GaussianBlur": {"sigma": (1.5,), "p": 0.5}}, id="sigma-1elem-seq"),
            pytest.param({"GaussNoise": {"std_range": 0.05, "p": 0.5}}, id="std_range-scalar"),
        ],
    )
    def test_scalar_or_pair_range_params_build(self, config):
        """Range params accept a scalar or a pair, as Albumentations does.

        ``_make_rotate`` already accepts either form for ``limit``; these builders used to raise a bare ``TypeError``
        from inside Kornia on a config that is valid for the CPU path.
        """
        assert build_kornia_pipeline(config, 560) is not None

    @pytest.mark.parametrize(
        ("blur_limit", "expected"),
        [
            pytest.param(3, (3, 3), id="default-scalar-unchanged"),
            pytest.param((3, 7), (7, 7), id="odd-upper-bound"),
            pytest.param((3, 6), (7, 7), id="even-upper-bound-rounds-up"),
        ],
    )
    def test_blur_limit_resolves_to_odd_kernel(self, blur_limit, expected):
        """A scalar 3 passes through; a ``(min, max)`` ``blur_limit`` takes its upper bound, rounded up to odd."""
        pipeline = build_kornia_pipeline({"GaussianBlur": {"blur_limit": blur_limit, "p": 1.0}}, 560)

        kernel_size = _only_child(pipeline, "RandomGaussianBlur").flags["kernel_size"]
        assert kernel_size == expected
        assert all(isinstance(side, int) for side in kernel_size)

    @patch.object(kornia_transforms.logger, "warning")
    def test_scalar_std_range_is_used_verbatim(self, mock_warning: MagicMock) -> None:
        """A scalar ``std_range`` is used as-is, with no warning emitted."""
        pipeline = kornia_transforms.build_kornia_pipeline({"GaussNoise": {"std_range": 0.05, "p": 1.0}}, 560)

        transform = next(iter(pipeline.children()))
        image = torch.ones(1, 3, 64, 64)
        torch.manual_seed(0)
        assert (transform(image) - image).std() == pytest.approx(0.05, rel=0.03)
        mock_warning.assert_not_called()

    def test_hflip_disabled_for_keypoint_pipeline(self, mocker):
        """Keypoint-mode Kornia augmentation drops hflip transforms with a warning."""
        config = {"HorizontalFlip": {"p": 0.5}, "VerticalFlip": {"p": 0.5}}
        warning = mocker.patch.object(kornia_transforms.logger, "warning")

        pipeline = kornia_transforms.build_kornia_pipeline(config, 560, include_keypoints=True)

        transform_names = [child.__class__.__name__ for child in pipeline.children()]
        assert "RandomHorizontalFlip" not in transform_names
        assert "RandomVerticalFlip" in transform_names
        assert warning.called
        assert "HorizontalFlip" in str(warning.call_args)
        image = torch.zeros(1, 3, 16, 16)
        boxes = torch.tensor([[[1.0, 1.0, 8.0, 8.0]]])
        assert len(pipeline(image, boxes)) == 2

    def test_keypoint_pipeline_rejects_unpaired_flip_index(self) -> None:
        """A malformed joint-pair list fails before the first training batch."""
        with pytest.raises(ValueError) as exc_info:
            build_kornia_pipeline({"HorizontalFlip": {"p": 1.0}}, 16, include_keypoints=True, keypoint_flip_pairs=[0])

        assert "even number" in str(exc_info.value)

    # --- pixel-level transforms added for issue #1252 -------------------

    @pytest.mark.parametrize(
        ("name", "params", "expected"),
        [
            pytest.param("Blur", {"blur_limit": 5}, "RandomBoxBlur", id="blur"),
            pytest.param("Sharpen", {"alpha": (0.2, 0.5)}, "RandomSharpness", id="sharpen"),
            pytest.param("Equalize", {}, "RandomEqualize", id="equalize"),
            pytest.param("CLAHE", {"clip_limit": 4.0}, "RandomLightnessClahe", id="clahe"),
        ],
    )
    def test_pixel_transforms_map_to_kornia(self, name, params, expected):
        """Each documented pixel-level name builds its Kornia counterpart (issue #1252)."""
        pipeline = build_kornia_pipeline({name: params}, 560)
        assert expected in [child.__class__.__name__ for child in pipeline.children()]

    @pytest.mark.parametrize(
        ("name", "params"),
        [
            pytest.param("Blur", {"blur_limit": (3, 7)}, id="blur"),
            pytest.param("Sharpen", {"alpha": (0.2, 0.5)}, id="sharpen"),
            pytest.param("Equalize", {"p": 0.5}, id="equalize"),
            pytest.param("CLAHE", {"clip_limit": 4.0, "tile_grid_size": (8, 8)}, id="clahe"),
        ],
    )
    @_requires_albumentations
    def test_pixel_transforms_accepted_by_both_backends(self, name, params):
        """The same config builds on either backend, which is the gap issue #1252 reports."""
        config = {name: params}
        assert build_kornia_pipeline(config, 560) is not None

        wrappers = AlbumentationsWrapper.from_config(config)
        assert len(wrappers) == 1, (
            "from_config(strict=False) silently drops unresolved transforms, so length must be checked"
        )
        built = [t.__class__.__name__ for t in wrappers[0].transform.transforms]
        assert name in built, f"expected {name}, got {built}"

    @pytest.mark.parametrize(("blur_limit", "expected"), [(5, 5), (4, 5), ((3, 7), 7), ((3, 6), 7), (2, 3)])
    def test_blur_kernel_is_odd_and_at_least_three(self, blur_limit, expected):
        """Blur resolves its kernel the same way GaussianBlur does: odd, >= 3, upper bound of a pair."""
        pipeline = build_kornia_pipeline({"Blur": {"blur_limit": blur_limit}}, 560)
        transform = next(iter(pipeline.children()))
        assert transform.flags["kernel_size"] == (expected, expected)

    @pytest.mark.parametrize(
        ("config", "expected_message"),
        [
            # A non-degenerate pair the user chose explicitly collapses to one kernel, so it must say so.
            pytest.param({"Blur": {"blur_limit": (3, 5)}}, "Blur", id="blur-fixed-kernel"),
            # Lightness has no Kornia equivalent, so dropping it must be announced.
            pytest.param({"Sharpen": {"lightness": (0.5, 1.0)}}, "lightness", id="sharpen-ignored-lightness"),
            # mode/by_channels/mask are albumentations-only.
            pytest.param({"Equalize": {"by_channels": False}}, "by_channels", id="equalize-ignored-by_channels"),
            pytest.param(
                {"Rotate": {"fill": 255}},
                "Kornia augmentation Rotate ignores 'fill'. Use augmentation_backend='albumentations'",
                id="rotate-ignored-fill",
            ),
            pytest.param(
                {"Affine": {"border_mode": 4}},
                "Kornia augmentation Affine ignores 'border_mode'. Use augmentation_backend='albumentations'",
                id="affine-ignored-border",
            ),
        ],
    )
    def test_dropped_or_collapsed_options_warn_with_the_option_name(
        self, caplog: pytest.LogCaptureFixture, config: dict[str, dict[str, Any]], expected_message: str
    ) -> None:
        """A warning about a collapsed range or ignored option identifies what changed in the rendered message."""
        kornia_transforms.build_kornia_pipeline(config, 560)
        assert any(
            expected_message in record.getMessage()
            for record in caplog.records
            if record.name == kornia_transforms.logger.name and record.levelno == logging.WARNING
        )

    @patch.object(kornia_transforms.logger, "warning")
    def test_blur_degenerate_pair_does_not_warn(self, warning: MagicMock):
        """(5, 5) loses nothing, so it should stay quiet."""
        kornia_transforms.build_kornia_pipeline({"Blur": {"blur_limit": (5, 5)}}, 560)
        warning.assert_not_called()

    @patch.object(kornia_transforms.logger, "debug")
    @patch.object(kornia_transforms.logger, "warning")
    def test_blur_library_default_pair_logs_at_debug_not_warning(self, warning: MagicMock, debug: MagicMock):
        """(3, 7) is Albumentations' own Blur default, an expected divergence, so it must stay off WARNING."""
        kornia_transforms.build_kornia_pipeline({"Blur": {"blur_limit": (3, 7)}}, 560)

        warning.assert_not_called()
        assert debug.called
        assert "Blur" in str(debug.call_args)

    @pytest.mark.parametrize(
        "blur_limit",
        [
            pytest.param([], id="empty-sequence"),
            pytest.param((1, 2, 3), id="three-element-sequence"),
        ],
    )
    def test_blur_kernel_rejects_invalid_sequence_length(self, blur_limit):
        """A sequence that is neither a scalar nor a (min, max) pair must raise, not silently misresolve."""
        with pytest.raises(ValueError) as exc_info:
            build_kornia_pipeline({"Blur": {"blur_limit": blur_limit}}, 560)

        assert "Kernel size parameter must be" in str(exc_info.value)

    def test_sharpen_converts_alpha_to_kornias_sharpness_range(self):
        """Albumentations' alpha (0=no-op) becomes Kornia's sharpness (1=no-op): sharpness = 1 + 13 * alpha."""
        pipeline = build_kornia_pipeline({"Sharpen": {"alpha": (0.1, 0.4)}}, 560)
        transform = next(iter(pipeline.children()))
        # Kornia keeps sampled ranges on the parameter generator rather than in `flags`; see
        # `_sharpness_sampler_range` for why this reads a private attribute.
        assert _sharpness_sampler_range(transform) == pytest.approx((2.3, 6.2))

    def test_sharpen_default_alpha_sharpens_not_blurs(self):
        """Regression guard: at the default alpha=(0.2, 0.5), Sharpen must raise edge energy, not lower it.

        Kornia's ``sharpness`` is pivoted at 1.0 (0=blur, 1=no-op, >1=sharpen), Albumentations' ``alpha`` at 0. Passing
        ``alpha`` through unshifted (the pre-fix bug) gives (0.2, 0.5), below the no-op point, so a step edge blurs. The
        fixed mapping resolves to ``sharpness=(3.6, 7.5)``, which sharpens.
        """
        size = 16
        img = torch.full((1, 3, size, size), 0.3)
        img[:, :, :, size // 2 :] = 0.7  # a single sharp step edge down the middle column
        boxes = torch.tensor([[[0.0, 0.0, float(size), float(size)]]], dtype=torch.float32)

        pipeline = build_kornia_pipeline({"Sharpen": {"p": 1.0}}, 560)
        img_out, _ = pipeline(img, boxes)

        def edge_energy(x: torch.Tensor) -> float:
            # Exclude the outer 2-pixel ring: Kornia's sharpness leaves border pixels unchanged (see
            # kornia.enhance.adjust.sharpness), so including them would dilute the interior sharpening signal.
            interior = x[:, :, 2:-2, 2:-2]
            return (torch.diff(interior, dim=-1).abs().mean() + torch.diff(interior, dim=-2).abs().mean()).item()

        assert edge_energy(img_out) > edge_energy(img), (
            "Sharpen at the default alpha=(0.2, 0.5) must increase edge energy (sharpen); an unchanged or lower "
            "value means the pivot-point bug regressed (sharpness range fell back to (0.2, 0.5), which blurs)."
        )

    def test_clahe_maps_both_parameters(self):
        """clip_limit and tile_grid_size map straight onto Kornia's clip_limit and grid_size."""
        pipeline = build_kornia_pipeline({"CLAHE": {"clip_limit": (2.0, 6.0), "tile_grid_size": (4, 4)}}, 560)
        transform = next(iter(pipeline.children()))
        assert tuple(transform.flags["grid_size"]) == (4, 4)
        # Unlike Sharpen's sharpness range, RandomClahe exposes its range on a plain public
        # `clip_limit` attribute (set directly from the constructor arg), so no private access needed.
        assert tuple(transform.clip_limit) == pytest.approx((2.0, 6.0))

    @pytest.mark.parametrize(
        "configured,expected",
        [
            pytest.param(None, (1.0, 4.0), id="default"),
            pytest.param(4.0, (1.0, 4.0), id="scalar-default-value"),
            pytest.param(2.0, (1.0, 2.0), id="scalar"),
            pytest.param((1.0, 4.0), (1.0, 4.0), id="pair"),
            pytest.param((2.0, 6.0), (2.0, 6.0), id="pair-non-default"),
        ],
    )
    def test_clahe_scalar_clip_limit_is_a_range_not_a_fixed_value(
        self, configured: float | tuple[float, float] | None, expected: tuple[float, float]
    ) -> None:
        """Albumentations reads a scalar clip_limit as (1, v), so the GPU path must too.

        Passing it through `_as_range` produced the degenerate (v, v), which pins every sample to maximum contrast
        enhancement while the CPU path varies it. 4.0 is the default on both sides, so that divergence applied with no
        user config at all.
        """
        params = {} if configured is None else {"clip_limit": configured}
        pipeline = build_kornia_pipeline({"CLAHE": params}, 560)
        transform = next(iter(pipeline.children()))

        assert tuple(transform.clip_limit) == pytest.approx(expected)

    @pytest.mark.parametrize(
        "configured",
        [
            4.0,
            2.0,
            pytest.param((2.0, 6.0), id="pair"),
            pytest.param([1.0, 4.0], id="list-pair"),
        ],
    )
    @_requires_albumentations
    def test_clahe_clip_limit_matches_albumentations(
        self, configured: float | tuple[float, float] | list[float]
    ) -> None:
        """The contract stated directly: same config, same range on both backends."""
        import albumentations

        pipeline = build_kornia_pipeline({"CLAHE": {"clip_limit": configured}}, 560)
        transform = next(iter(pipeline.children()))
        cpu = albumentations.CLAHE(clip_limit=configured)

        assert tuple(transform.clip_limit) == pytest.approx(tuple(cpu.clip_limit)), (
            f"backends disagree for clip_limit={configured!r}"
        )

    @pytest.mark.parametrize(
        "configured",
        [
            pytest.param([4.0], id="one-list"),
            pytest.param((4.0,), id="one-tuple"),
            pytest.param((1.0, 2.0, 3.0), id="three"),
        ],
    )
    def test_clahe_rejects_sequences_that_albumentations_rejects(
        self, configured: tuple[float, ...] | list[float]
    ) -> None:
        """A one-element sequence is not a scalar.

        Albumentations validates `clip_limit` as a float or an exact 2-tuple and raises on `[4.0]`. Reading it as a
        scalar here would accept a config the CPU backend refuses, which is the divergence this helper exists to remove.
        """
        with pytest.raises(ValueError) as exc_info:
            build_kornia_pipeline({"CLAHE": {"clip_limit": configured}}, 560)

        assert "2-element" in str(exc_info.value)


@_requires_kornia
class TestRotateFactory:
    """Rotate factory translates limit (scalar or tuple) to K.RandomRotation(degrees=...)."""

    @pytest.mark.parametrize(
        ("limit", "expected"),
        [
            pytest.param(45, (-45.0, 45.0), id="scalar-is-symmetric"),
            pytest.param((90, 90), (90.0, 90.0), id="tuple-is-verbatim"),
        ],
    )
    def test_limit_maps_to_degrees(self, limit, expected):
        """A scalar ``limit`` becomes ``degrees=(-limit, limit)``; a pair is passed through."""
        pipeline = build_kornia_pipeline({"Rotate": {"limit": limit, "p": 1.0}}, 560)

        degrees = _only_child(pipeline, "RandomRotation").flags["degrees"]
        assert (float(degrees[0]), float(degrees[1])) == pytest.approx(expected, abs=0.1)

    def test_flags_include_degrees(self):
        """Rotate factory keeps a legacy degrees entry in Kornia flags for compatibility."""
        pipeline = build_kornia_pipeline({"Rotate": {"limit": 30, "p": 1.0}}, 560)

        assert _only_child(pipeline, "RandomRotation").flags["degrees"] == (-30, 30)


class TestGpuPostprocessFlag:
    """gpu_postprocess flag controls whether aug + normalize appear in CPU pipeline."""

    def test_gpu_postprocess_true_omits_aug_and_normalize_from_train(self):
        """gpu_postprocess=True: train pipeline has no CPU augmentation or Normalize."""
        pipeline_gpu = make_coco_transforms("train", 560, gpu_postprocess=True)
        pipeline_cpu = make_coco_transforms("train", 560, gpu_postprocess=False)

        steps_gpu = pipeline_gpu.transforms
        steps_cpu = pipeline_cpu.transforms

        normalize_gpu = [s for s in steps_gpu if isinstance(s, Normalize)]
        assert len(normalize_gpu) == 0, "gpu_postprocess=True must omit Normalize from train pipeline"

        assert not any(isinstance(s, RandomHorizontalFlip) for s in steps_gpu)
        assert any(isinstance(s, RandomHorizontalFlip) for s in steps_cpu)

    def test_gpu_postprocess_false_includes_aug_and_normalize_from_train(self):
        """gpu_postprocess=False (default): train pipeline includes Normalize."""
        pipeline = make_coco_transforms("train", 560, gpu_postprocess=False)
        steps = pipeline.transforms

        normalize_steps = [s for s in steps if isinstance(s, Normalize)]
        assert len(normalize_steps) > 0, "gpu_postprocess=False must include Normalize in train pipeline"

    def test_val_path_unaffected_by_gpu_postprocess(self):
        """Val pipeline is unchanged regardless of gpu_postprocess value."""
        pipeline_default = make_coco_transforms("val", 560, gpu_postprocess=False)
        pipeline_gpu = make_coco_transforms("val", 560, gpu_postprocess=True)

        # Both should have Normalize (val is never stripped)
        norm_default = [s for s in pipeline_default.transforms if isinstance(s, Normalize)]
        norm_gpu = [s for s in pipeline_gpu.transforms if isinstance(s, Normalize)]

        assert len(norm_default) > 0, "Val pipeline (default) must include Normalize"
        assert len(norm_gpu) > 0, "Val pipeline (gpu_postprocess=True) must include Normalize"

        # Same number of pipeline steps
        assert len(pipeline_default.transforms) == len(pipeline_gpu.transforms), (
            "Val pipeline step count must be identical regardless of gpu_postprocess"
        )


@_requires_kornia
class TestGaussianBlurMinKernel:
    """_make_gaussian_blur enforces kernel_size >= 3 regardless of blur_limit."""

    @pytest.mark.parametrize("blur_limit", [1, 2])
    def test_small_blur_limit_produces_valid_kernel(self, blur_limit):
        """blur_limit below 3 must be clamped so the resulting kernel_size >= 3 (blur_limit=1 once gave (3, 1))."""
        pipeline = build_kornia_pipeline({"GaussianBlur": {"blur_limit": blur_limit, "p": 1.0}}, 560)

        ks = _only_child(pipeline, "RandomGaussianBlur").flags["kernel_size"]
        assert int(ks[0]) >= 3, f"kernel_size[0]={int(ks[0])} must be >= 3"
        assert int(ks[1]) >= 3, f"kernel_size[1]={int(ks[1])} must be >= 3"


@_requires_kornia
class TestKorniaPipelineForwardPass:
    """build_kornia_pipeline output passes through without shape/dtype errors."""

    def test_horizontal_flip_uses_pixel_indices(self) -> None:
        """The raw pipeline flips x to width - 1 - x before RF-DETR converts back to continuous edges."""
        from kornia.constants import DataKey

        pipeline = build_kornia_pipeline({"HorizontalFlip": {"p": 1.0}}, resolution=64)

        batch_size, channels, image_height, image_width = 2, 3, 64, 64
        img = torch.rand(batch_size, channels, image_height, image_width)
        boxes = torch.tensor([[[0.0, 0.0, 32.0, 32.0]], [[10.0, 10.0, 50.0, 50.0]]], dtype=torch.float32)

        img_out, boxes_out = pipeline(img, boxes)

        assert img_out.shape == (batch_size, channels, image_height, image_width), (
            f"Image shape changed: {img_out.shape}"
        )
        assert img_out.dtype == torch.float32
        torch.testing.assert_close(boxes_out, torch.tensor([[[31.0, 0.0, 63.0, 32.0]], [[13.0, 10.0, 53.0, 50.0]]]))
        # Kornia warns only once per process, so check the configured key even if an earlier test built a pipeline.
        if hasattr(DataKey, "BBOX_XYXY_INDEX"):
            assert DataKey.BBOX_XYXY_INDEX in pipeline.data_keys

    def test_handles_empty_boxes(self):
        """Pipeline handles a batch where N_max=0 (no boxes) without error."""
        pipeline = build_kornia_pipeline({"HorizontalFlip": {"p": 1.0}}, resolution=32)

        batch_size, channels, image_height, image_width = 2, 3, 32, 32
        img = torch.rand(batch_size, channels, image_height, image_width)
        # [B, 0, 4] — no boxes
        boxes = torch.zeros(batch_size, 0, 4, dtype=torch.float32)

        img_out, boxes_out = pipeline(img, boxes)

        assert img_out.shape == (batch_size, channels, image_height, image_width)
        assert boxes_out.shape == (batch_size, 0, 4)


@_requires_kornia
class TestKorniaPreResizeMaskPlanes:
    """The pre-resize stage runs at source resolution, so it sends Kornia only the mask planes it needs."""

    def test_detection_target_sends_only_the_placeholder_plane(self, mocker):
        """A detection target with three boxes costs one mask plane, not one full-resolution plane per box."""
        pre_resize = KorniaPreResize({"Rotate": {"limit": 15, "p": 1.0}}, 64, None)
        pipeline = mocker.patch.object(pre_resize, "pipeline", wraps=pre_resize.pipeline)
        image = torch.zeros(3, 60, 80, dtype=torch.uint8)
        boxes = torch.tensor([[10.0, 10.0, 30.0, 30.0], [20.0, 15.0, 50.0, 45.0], [40.0, 20.0, 70.0, 50.0]])

        pre_resize(image, {"boxes": boxes, "labels": torch.zeros(3, dtype=torch.int64)})

        assert pipeline.call_args.args[2].shape == (1, 1, 60, 80)


@_requires_kornia
class TestGaussNoiseParams:
    """GaussNoise reads the Albumentations ranges and samples them for each image."""

    def test_std_is_sampled_for_each_image(self) -> None:
        """The noise strength of the images in a batch covers the range instead of staying at its upper bound."""
        noise = kornia_transforms._make_gauss_noise({"std_range": (0.1, 0.5), "p": 1.0})
        torch.manual_seed(0)

        std = noise(torch.zeros(200, 3, 32, 32)).flatten(1).std(dim=1)

        assert std.min() < 0.12
        assert std.max() > 0.48
        assert std.mean() == pytest.approx(0.3, abs=0.03)

    def test_mean_range_shifts_each_image(self) -> None:
        """The mean of the noise is sampled for each image too."""
        noise = kornia_transforms._make_gauss_noise({"std_range": 0.01, "mean_range": (0.1, 0.5), "p": 1.0})
        torch.manual_seed(0)

        mean = noise(torch.zeros(200, 3, 32, 32)).flatten(1).mean(dim=1)

        assert mean.min() < 0.12
        assert mean.max() > 0.48
        assert mean.mean() == pytest.approx(0.3, abs=0.03)

    @pytest.mark.parametrize(
        ("params", "is_shared"),
        [
            pytest.param({}, False, id="default"),
            pytest.param({"per_channel": True}, False, id="per-channel"),
            pytest.param({"per_channel": False}, True, id="shared"),
        ],
    )
    def test_per_channel(self, params: dict[str, Any], is_shared: bool) -> None:
        """``per_channel=False`` adds the same noise to every channel."""
        noise = kornia_transforms._make_gauss_noise({"std_range": 0.1, "p": 1.0, **params})

        output = noise(torch.zeros(2, 3, 16, 16))

        assert torch.equal(output[:, 0], output[:, 1]) == is_shared

    def test_only_selected_images_change(self) -> None:
        """With ``p`` below one, an image is either left as it is or gets noise of its own strength."""
        noise = kornia_transforms._make_gauss_noise({"std_range": (0.1, 0.5), "p": 0.5})
        torch.manual_seed(0)

        std = noise(torch.zeros(100, 3, 32, 32)).flatten(1).std(dim=1)

        assert 30 < (std == 0).sum() < 70
        assert std[std > 0].min() > 0.09

    def test_pipeline_replays_sampled_noise(self) -> None:
        """The pipeline reuses its recorded pixel noise and leaves box coordinates intact."""
        pipeline = build_kornia_pipeline({"GaussNoise": {"std_range": (0.1, 0.5), "p": 1.0}}, 560)
        images = torch.zeros(2, 3, 16, 16)
        boxes = torch.tensor([[[1.0, 1.0, 8.0, 8.0]]]).repeat(2, 1, 1)

        first, _ = pipeline(images, boxes)
        replayed, replayed_boxes = pipeline(images, boxes, params=pipeline._params)

        assert not torch.equal(first, images)
        torch.testing.assert_close(replayed, first, rtol=0, atol=0)
        torch.testing.assert_close(replayed_boxes, boxes, rtol=0, atol=0)

    @pytest.mark.parametrize(
        "device",
        [
            "cpu",
            pytest.param("cuda", marks=[pytest.mark.gpu, _requires_cuda]),
        ],
    )
    def test_replayed_noise_matches_input_dtype_and_device(self, device: str) -> None:
        """Noise captured in float64 on CPU replays on the new input's dtype and device."""
        noise = kornia_transforms._make_gauss_noise({"std_range": (0.1, 0.5), "mean_range": (0.0, 0.2), "p": 1.0})
        images = torch.zeros(2, 3, 16, 16, dtype=torch.float64)

        captured = noise(images)
        replayed = noise(images.to(device=device, dtype=torch.float32), params=noise._params)

        torch.testing.assert_close(replayed, captured.to(device=device, dtype=torch.float32))

    def test_replay_waits_for_noise_copied_to_cpu(self) -> None:
        """Noise held on another device reaches a CPU input through a blocking copy, so it is complete when read."""
        noise = kornia_transforms._make_gauss_noise({"std_range": 0.1, "p": 1.0})
        unit_noise = MagicMock(spec=torch.Tensor)
        unit_noise.to.return_value = torch.ones(1, 3, 4, 4)
        params = {"unit_noise": unit_noise, "std": torch.tensor([0.1]), "mean": torch.tensor([0.2])}

        output = noise.apply_transform(torch.zeros(1, 3, 4, 4), params, flags={})

        assert not unit_noise.to.call_args.kwargs.get("non_blocking", False)
        torch.testing.assert_close(output, torch.full((1, 3, 4, 4), 0.3))

    @pytest.mark.parametrize(
        ("config", "expected_calls"),
        [
            pytest.param({"std_range": (0.01, 0.05), "per_channel": False}, 0, id="supported"),
            pytest.param({"noise_scale_factor": 1}, 0, id="full-resolution"),
            pytest.param({"noise_scale_factor": 0.5}, 1, id="reduced-resolution"),
        ],
    )
    @patch.object(kornia_transforms.logger, "warning")
    def test_warns_only_for_noise_scale_factor(
        self, mock_warning: MagicMock, config: dict[str, Any], expected_calls: int
    ) -> None:
        """Noise is always drawn at full resolution, so another ``noise_scale_factor`` is reported."""
        kornia_transforms._make_gauss_noise(config)

        assert mock_warning.call_count == expected_calls


@_requires_kornia
class TestToGrayDroppedParamsWarning:
    """_make_to_gray warns when passed method/num_output_channels, which have no Kornia equivalent."""

    @pytest.mark.parametrize(
        ("config", "expected_calls"),
        [
            pytest.param({"method": "max", "p": 0.5}, 1, id="method"),
            pytest.param({"num_output_channels": 1, "p": 0.5}, 1, id="num_output_channels"),
            # Only p set matches the CPU path's default behavior, so nothing is dropped.
            pytest.param({"p": 0.5}, 0, id="p-only"),
        ],
    )
    @patch.object(kornia_transforms.logger, "warning")
    def test_warns_only_when_dropped_params_are_set(self, mock_warning: MagicMock, config, expected_calls):
        """_make_to_gray warns once per build exactly when method/num_output_channels diverge from Kornia's default."""
        kornia_transforms._make_to_gray(config)

        assert mock_warning.call_count == expected_calls


class TestResolveAugmentationBackend:
    """resolve_augmentation_backend maps backend strings to concrete AugmentationBackend members."""

    @pytest.mark.parametrize("value", ["auto", "cpu"])
    @patch.object(AugmentationBackend, "_is_available", lambda self: self is AugmentationBackend.TV)
    def test_falls_back_to_tv_when_no_optional_packages(self, value: str) -> None:
        """'cpu'/'auto' resolve to torchvision when neither Albumentations nor Kornia is installed."""
        assert resolve_augmentation_backend(value, has_cuda=False) == AugmentationBackend.TV

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            pytest.param("kornia", "kornia", id="kornia_passthrough"),
            pytest.param("gpu", "kornia", id="gpu_alias_to_kornia"),
            pytest.param("torchvision", "torchvision", id="torchvision_passthrough"),
            pytest.param("tv", "torchvision", id="tv_alias_to_torchvision"),
        ],
    )
    def test_explicit_backend_passthrough_regardless_of_cuda(self, value: str, expected: str) -> None:
        """Explicit concrete backends and their legacy aliases ('gpu', 'tv') resolve regardless of CUDA."""
        assert resolve_augmentation_backend(value, has_cuda=False) == AugmentationBackend(expected)

    @patch.object(AugmentationBackend, "_is_available", lambda self: True)
    def test_albu_passthrough_when_installed(self) -> None:
        """Explicit legacy 'albu' resolves to ALBU when Albumentations is installed."""
        assert resolve_augmentation_backend("albu", has_cuda=False) == AugmentationBackend.ALBU

    @patch.object(AugmentationBackend, "_is_available", lambda self: self is not AugmentationBackend.ALBU)
    def test_albu_missing_raises_import_error(self) -> None:
        """Explicit 'albu' fails fast with an install hint when Albumentations is not installed."""
        with pytest.raises(ImportError) as exc_info:
            resolve_augmentation_backend("albu", has_cuda=False)

        assert "rfdetr[augment]" in str(exc_info.value)


class TestResolveBackendForBuild:
    """resolve_backend_for_build combines the GPU readiness fail-fast with backend resolution."""

    def test_resolves_concrete_backend_without_cuda(self) -> None:
        """A concrete non-GPU backend resolves without requiring a CUDA device."""
        assert resolve_backend_for_build("torchvision", has_cuda=False) == AugmentationBackend.TV

    def test_gpu_without_cuda_raises_runtime_error(self) -> None:
        """An explicit GPU request fails fast when no CUDA device is available."""
        with pytest.raises(RuntimeError) as exc_info:
            resolve_backend_for_build("gpu", has_cuda=False)

        assert "CUDA" in str(exc_info.value)

    @patch.object(AugmentationBackend, "_is_available", lambda self: self is not AugmentationBackend.KORNIA)
    def test_gpu_without_kornia_raises_import_error(self) -> None:
        """An explicit GPU request with CUDA but no Kornia fails fast with an install hint."""
        with pytest.raises(ImportError) as exc_info:
            resolve_backend_for_build("gpu", has_cuda=True)

        assert "rfdetr[augment]" in str(exc_info.value)


class TestSplitAugConfigForGpu:
    """split_aug_config_for_gpu routes geometric entries to the CPU pre-resize step (#1769).

    A rotation, shear or perspective applied on the GPU after the square resize turns rigidly in the network input, a
    shape no camera produces, so those entries run on the CPU before the resize while flips and pixel-level transforms
    stay on the Kornia GPU pipeline.
    """

    def test_rotate_perspective_and_shift_scale_rotate_run_before_resize(self) -> None:
        """Geometry that displaces corners always runs before the resize."""
        config = {
            "Rotate": {"limit": 45, "p": 0.5},
            "Perspective": {"p": 0.5},
            "ShiftScaleRotate": {"rotate_limit": 15, "p": 0.5},
            "HorizontalFlip": {"p": 0.5},
        }

        pre_resize, gpu = split_aug_config_for_gpu(config)

        assert set(pre_resize) == {"Rotate", "Perspective", "ShiftScaleRotate"}
        assert set(gpu) == {"HorizontalFlip"}

    @pytest.mark.parametrize(
        "params",
        [
            {"rotate": (-15, 15), "p": 1.0},
            {"shear": (-5, 5), "p": 1.0},
            {"translate_px": 4, "p": 1.0},
        ],
    )
    def test_geometry_affine_runs_before_resize(self, params: dict[str, Any]) -> None:
        """An Affine that rotates, shears or shifts by whole pixels runs before the resize.

        A ``translate_px`` offset is in source-image pixels. On the GPU path the same offset would be applied after the
        resize, in resized-image pixels — for an 800-pixel-wide image resized to 576, a fixed 100-pixel shift would be
        72 output pixels on the CPU path but 100 on the GPU path.
        """
        config = {"Affine": params}

        assert split_aug_config_for_gpu(config) == (config, {})

    @pytest.mark.parametrize(
        "params",
        [
            {"scale": (0.9, 1.1), "rotate": (0.0, 0.0), "p": 1.0},
            {"translate_percent": (-0.05, 0.05), "p": 1.0},
        ],
    )
    def test_pure_scale_or_percent_translation_affine_stays_on_gpu(self, params: dict[str, Any]) -> None:
        """An Affine with only scale or a fractional translation stays on the GPU."""
        config = {"Affine": params}

        assert split_aug_config_for_gpu(config) == ({}, config)

    def test_flip_before_rotation_keeps_configured_order(self) -> None:
        """A flip configured before a rotation stays before it on the GPU path.

        The split is a prefix cut, not a partition by key: a partition would run the rotation before the resize and the
        flip after it, reversing the tilt relative to the CPU path, where flips do not commute with rotations.
        """
        config = {"HorizontalFlip": {"p": 1.0}, "Rotate": {"limit": 30, "p": 1.0}}

        assert split_aug_config_for_gpu(config) == (config, {})

    def test_entries_before_last_geometric_entry_run_before_resize(self) -> None:
        """The prefix runs through the last geometric entry, in configured order."""
        config = {
            "ColorJitter": {"p": 0.5},
            "Rotate": {"limit": 30, "p": 1.0},
            "HorizontalFlip": {"p": 0.5},
        }

        pre_resize, gpu = split_aug_config_for_gpu(config)

        assert list(pre_resize) == ["ColorJitter", "Rotate"]
        assert list(gpu) == ["HorizontalFlip"]

    def test_unknown_key_after_rotation_stays_on_gpu(self) -> None:
        """An unknown key inside the prefix stays on the GPU so the pipeline still raises for it."""
        config = {"Rotate": {"limit": 30, "p": 1.0}, "NoSuchTransform": {"p": 1.0}}

        pre_resize, gpu = split_aug_config_for_gpu(config)

        assert set(pre_resize) == {"Rotate"}
        assert set(gpu) == {"NoSuchTransform"}

    def test_reporter_config_splits_rotation_from_flip_and_pixel_transforms(self) -> None:
        """The reporter's aug_config keeps only the flip and brightness/contrast on the GPU."""
        config = {
            "Affine": {"rotate": (-15, 15), "scale": (0.9, 1.1), "translate_percent": (-0.05, 0.05), "p": 1.0},
            "HorizontalFlip": {"p": 0.5},
            "RandomBrightnessContrast": {"p": 0.3},
        }

        pre_resize, gpu = split_aug_config_for_gpu(config)

        assert set(pre_resize) == {"Affine"}
        assert set(gpu) == {"HorizontalFlip", "RandomBrightnessContrast"}

    def test_nothing_moves_when_no_entry_rotates(self) -> None:
        """Without geometric entries the GPU config is returned unchanged."""
        config = {"HorizontalFlip": {"p": 0.5}}

        pre_resize, gpu = split_aug_config_for_gpu(config)

        assert pre_resize == {}
        assert gpu is config

    def test_unknown_keys_stay_on_gpu(self) -> None:
        """Unknown keys stay on the GPU so build_kornia_pipeline still raises for them."""
        pre_resize, gpu = split_aug_config_for_gpu({"NoSuchTransform": {"p": 1.0}})

        assert pre_resize == {}


@_requires_kornia
class TestPerspectiveFactory:
    """`Perspective` on the Kornia backend (issue #1252).

    Perspective preserves output resolution, and the DataModule carries the batch padding mask through the same Kornia
    sequence. Transforms that resize output remain unsupported because this path only transports fixed-size batches.
    """

    @pytest.mark.parametrize(
        "scale",
        [pytest.param((0.05, 0.2), id="range"), 0.2],
    )
    @patch.object(kornia_transforms.logger, "warning")
    def test_distribution_divergence_is_always_reported(self, warn: MagicMock, scale) -> None:
        """The GPU path draws uniformly where the CPU path draws a half-normal, so every config diverges.

        This holds for a scalar too: albumentations reads ``0.2`` as ``sigma`` in ``(0, 0.2)`` and samples
        ``abs(N(0, sigma))``, so even an "exact" request is not the same distribution Kornia produces.
        """
        kornia_transforms.build_kornia_pipeline({"Perspective": {"scale": scale}}, 560)

        messages = _logged_messages(warn)
        assert any("Perspective" in m and "abs(N(0, sigma))" in m for m in messages), messages

    def test_keep_size_false_is_refused_not_ignored(self) -> None:
        """keep_size=False changes the output resolution, which this pipeline cannot express."""
        with pytest.raises(ValueError) as exc_info:
            build_kornia_pipeline({"Perspective": {"keep_size": False}}, 560)

        assert "keep_size=False" in str(exc_info.value)

    def test_padding_mask_follows_the_perspective_warp(self) -> None:
        """Batch padding stays an auxiliary mask under the same Perspective parameters as image and boxes."""
        torch.manual_seed(7)
        image = torch.zeros(1, 3, 64, 64)
        image[:, :, :48, :48] = 1.0
        boxes = torch.tensor([[[4.0, 4.0, 44.0, 44.0]]])
        instance_mask = torch.zeros(1, 1, 64, 64)
        instance_mask[:, :, 12:36, 12:36] = 1.0
        padding_mask = torch.ones(1, 1, 64, 64)
        padding_mask[:, :, :48, :48] = 0.0
        auxiliary_masks = torch.cat((instance_mask, padding_mask), dim=1)

        pipeline = build_kornia_pipeline({"Perspective": {"scale": 0.4, "p": 1.0}}, 560, with_masks=True)
        image_aug, boxes_aug, auxiliary_masks_aug = pipeline(image, boxes, auxiliary_masks)
        instance_mask_aug = auxiliary_masks_aug[:, :1]
        padding_mask_aug = auxiliary_masks_aug[:, 1:]

        assert image_aug.shape == image.shape
        assert boxes_aug.shape == boxes.shape
        assert padding_mask_aug.shape == padding_mask.shape
        assert instance_mask_aug.shape == instance_mask.shape
        assert not torch.equal(padding_mask_aug, padding_mask)
        assert not torch.equal(instance_mask_aug, instance_mask)
        bright_pixels = image_aug[:, 0] > 0.99
        assert not padding_mask_aug[:, 0].to(torch.bool)[bright_pixels].any()

    @pytest.mark.parametrize("name", ["RandomCrop", "CenterCrop", "RandomResizedCrop"])
    def test_crop_names_from_1252_remain_unsupported(self, name) -> None:
        """Guard for the reason Perspective ships alone: the crops resize, so they are still rejected."""
        with pytest.raises(ValueError) as exc_info:
            build_kornia_pipeline({name: {"height": 32, "width": 32}}, 560)

        assert "Unknown augmentation key" in str(exc_info.value)


@_requires_kornia
class TestGaussianDefaultsMatchAlbumentations:
    """Unspecified Gaussian defaults must align to Albumentations bounds while documenting known sampling
    differences."""

    @_requires_albumentations
    def test_blur_sigma_default_matches_albumentations(self):
        """An unspecified sigma must equal albumentations' GaussianBlur sigma_limit default."""
        import albumentations

        cpu_default = tuple(albumentations.GaussianBlur().sigma_limit)
        transform = kornia_transforms._make_gaussian_blur({"blur_limit": 3, "p": 0.3})
        gpu_default = tuple(float(v) for v in transform._param_generator.sigma)

        assert gpu_default == pytest.approx(cpu_default), (
            f"unspecified GaussianBlur sigma is {gpu_default} on the GPU path but "
            f"{cpu_default} on the CPU path, so the same config uses different default sigma bounds"
        )

    @patch.object(AugmentationBackend, "_is_available", lambda self: self is not AugmentationBackend.ALBU)
    def test_blur_uses_kornia_default_when_albu_backend_is_unavailable(self):
        """A GPU-only install keeps Kornia's historic GaussianBlur default."""
        transform = kornia_transforms._make_gaussian_blur({"blur_limit": 3, "p": 0.3})

        assert tuple(float(value) for value in transform._param_generator.sigma) == pytest.approx((0.1, 2.0))

    def test_blur_keeps_explicit_sigma(self):
        """An explicit sigma remains authoritative over backend availability."""
        transform = kornia_transforms._make_gaussian_blur({"blur_limit": 3, "sigma": (1.25, 1.5), "p": 0.3})

        assert tuple(float(value) for value in transform._param_generator.sigma) == pytest.approx((1.25, 1.5))

    @pytest.mark.parametrize(
        ("params", "expected"),
        [
            pytest.param({"sigma_limit": (1.25, 1.5)}, (1.25, 1.5), id="pair"),
            pytest.param({"sigma_limit": 2.0}, (0.0, 2.0), id="scalar-starts-at-zero"),
            pytest.param({"sigma_limit": (1.25, 1.5), "sigma": (4.0, 5.0)}, (1.25, 1.5), id="wins-over-sigma"),
        ],
    )
    def test_blur_reads_the_albumentations_sigma_limit(
        self, params: dict[str, Any], expected: tuple[float, float]
    ) -> None:
        """``sigma_limit`` is the Albumentations name, so a shared config must set the sigma range on Kornia too."""
        transform = kornia_transforms._make_gaussian_blur({"blur_limit": 3, "p": 0.3, **params})

        assert tuple(float(value) for value in transform._param_generator.sigma) == pytest.approx(expected, abs=1e-3)

    def test_blur_with_zero_sigma_limit_leaves_the_image_unchanged(self) -> None:
        """A zero ``sigma_limit`` means no blur instead of the error Kornia raises for a zero sigma."""
        image = torch.rand(1, 3, 16, 16, generator=torch.Generator().manual_seed(0))

        blurred = kornia_transforms._make_gaussian_blur({"sigma_limit": 0, "p": 1.0})(image)

        torch.testing.assert_close(blurred, image)

    @_requires_albumentations
    @pytest.mark.parametrize(
        "blur_limit",
        [
            pytest.param({}, id="unset"),
            pytest.param({"blur_limit": 0}, id="zero"),
            pytest.param({"blur_limit": (0, 0)}, id="zero-pair"),
        ],
    )
    @pytest.mark.parametrize(
        ("sigma", "kernel_size"),
        [
            pytest.param(0.5, 3, id="three-taps"),
            pytest.param(1.0, 7, id="seven-taps"),
            pytest.param(3.0, 21, id="twenty-one-taps"),
        ],
    )
    def test_blur_sigma_limit_matches_albumentations(
        self, sigma: float, kernel_size: int, blur_limit: dict[str, Any]
    ) -> None:
        """Kornia chooses the 2.x kernel size from sigma even when the CPU library is 1.4.x."""
        import albumentations

        params = {"sigma_limit": (sigma, sigma), "p": 1.0, **blur_limit}
        generator = torch.Generator().manual_seed(0)
        image = torch.rand(1, 3, 32, 32, generator=generator)

        # Albumentations 1.4.x and 2.x use different implicit kernel limits. Pin the expected CPU support.
        reference = albumentations.GaussianBlur(
            blur_limit=(kernel_size, kernel_size), sigma_limit=(sigma, sigma), p=1.0
        )
        cpu = reference(image=image[0].permute(1, 2, 0).numpy())["image"]
        gpu = kornia_transforms._make_gaussian_blur(params)(image)

        torch.testing.assert_close(gpu[0], torch.from_numpy(cpu).permute(2, 0, 1), rtol=1e-4, atol=1e-5)

    def test_blur_narrow_sigma_keeps_impulse(self) -> None:
        """A positive sigma below the three-tap cutoff gives an exact one-tap identity."""
        image = torch.zeros(1, 3, 32, 32)
        image[..., 16, 16] = 1.0

        blurred = kornia_transforms._make_gaussian_blur({"sigma_limit": (0.28, 0.28), "blur_limit": 0, "p": 1.0})(image)

        torch.testing.assert_close(blurred, image, rtol=0, atol=0)

    @_requires_albumentations
    def test_blur_sampled_sigma_sets_kernel_per_image(self) -> None:
        """Replaying two sigma draws applies the corresponding width to each image in the batch."""
        import albumentations

        image = torch.rand(2, 3, 32, 32, generator=torch.Generator().manual_seed(7))
        blur = kornia_transforms._make_gaussian_blur({"sigma_limit": (0.5, 3.0), "p": 1.0})
        params = blur.forward_parameters(image.shape)
        params["sigma"] = torch.tensor([0.5, 3.0])
        narrow = albumentations.GaussianBlur(blur_limit=(3, 3), sigma_limit=(0.5, 0.5), p=1.0)
        wide = albumentations.GaussianBlur(blur_limit=(21, 21), sigma_limit=(3.0, 3.0), p=1.0)
        expected = np.stack(
            [
                narrow(image=image[0].permute(1, 2, 0).numpy())["image"],
                wide(image=image[1].permute(1, 2, 0).numpy())["image"],
            ]
        )

        blurred = blur(image, params=params)

        torch.testing.assert_close(blurred, torch.from_numpy(expected).permute(0, 3, 1, 2), rtol=1e-4, atol=1e-5)

    @pytest.mark.parametrize(
        "dtype", [pytest.param(torch.float32, id="float32"), pytest.param(torch.float64, id="float64")]
    )
    def test_blur_kernel_cutoff_uses_sample_precision(self, dtype: torch.dtype) -> None:
        """A sigma just below the next support cutoff uses the same kernel for both image dtypes."""
        # This representable float32 value is below the nine-pixel cutoff, but multiplying by 3.5 in float32 rounds up.
        sigma = 2.5714285373687744
        image = torch.zeros(1, 3, 32, 32, dtype=dtype)
        image[..., 16, 16] = 1.0
        blur = kornia_transforms._make_gaussian_blur({"sigma_limit": (sigma, sigma), "p": 1.0})

        blurred = blur(image)

        assert blurred[0, 0, 16, 24] > 0
        assert blurred[0, 0, 16, 25] == 0

    @_requires_albumentations
    @pytest.mark.parametrize("height", [1, 16, 32])
    def test_blur_large_kernel_matches_cpu_before_resize(self, height: int) -> None:
        """The training prefix reflects the source image even when a kernel extends over its whole height."""
        import albumentations

        image = torch.rand(3, height, 32, generator=torch.Generator().manual_seed(7))
        target = {"boxes": torch.empty(0, 4), "labels": torch.empty(0, dtype=torch.int64)}
        config = {"GaussianBlur": {"sigma_limit": (5.0, 5.0), "p": 1.0}, "Rotate": {"limit": 0, "p": 0.0}}
        prefix, _ = split_aug_config_for_gpu(config)
        reference = albumentations.GaussianBlur(blur_limit=(35, 35), sigma_limit=(5.0, 5.0), p=1.0)
        expected = reference(image=image.permute(1, 2, 0).numpy())["image"]

        blurred, _ = KorniaPreResize(prefix, 384, None)(image, target)

        torch.testing.assert_close(blurred, torch.from_numpy(expected).permute(2, 0, 1), rtol=1e-4, atol=1e-5)

    @_requires_albumentations
    def test_noise_std_default_matches_albumentations(self) -> None:
        """An unspecified std_range must equal albumentations' GaussNoise std_range default."""
        import albumentations

        cpu_default = tuple(albumentations.GaussNoise().std_range)
        transform = kornia_transforms._make_gauss_noise({"p": 1.0})

        assert transform.std_range == pytest.approx(cpu_default)


@_requires_kornia
class TestAffineShearMatchesAlbumentations:
    """Affine preserves shared shear bounds and applies Kornia's shear geometry."""

    @pytest.mark.parametrize("axis", ["shear_x", "shear_y"])
    @pytest.mark.parametrize(
        ("shear", "x_bounds", "y_bounds"),
        [
            pytest.param((-5, 5), (-5.0, 5.0), (-5.0, 5.0), id="pair"),
            pytest.param(4, (4.0, 4.0), (4.0, 4.0), id="scalar"),
            pytest.param({"x": 3, "y": (-7, -2)}, (3.0, 3.0), (-7.0, -2.0), id="per-axis"),
            pytest.param({"x": (-5, 5)}, (-5.0, 5.0), (1.0, 1.0), id="x-only"),
            pytest.param({"y": (-5, 5)}, (1.0, 1.0), (-5.0, 5.0), id="y-only"),
            pytest.param((5, -5), (-5.0, 5.0), (-5.0, 5.0), id="descending-pair"),
            pytest.param({"x": (5, -5), "y": (3, 1)}, (-5.0, 5.0), (1.0, 3.0), id="descending-axes"),
        ],
    )
    def test_shear_samples_declared_axis_bounds(
        self, axis: str, shear: Any, x_bounds: tuple[float, float], y_bounds: tuple[float, float]
    ) -> None:
        """Shared shear settings sample the expected interval on each selected axis."""
        transform = kornia_transforms._make_affine({"shear": shear, "p": 1.0})

        torch.manual_seed(0)
        sampled = transform.forward_parameters(torch.Size([256, 3, 8, 8]))[axis]

        lower, upper = x_bounds if axis == "shear_x" else y_bounds
        edge_tolerance = 0.05 * (upper - lower) + 1e-4
        assert lower - 1e-4 <= float(sampled.min()) <= lower + edge_tolerance
        assert upper - edge_tolerance <= float(sampled.max()) <= upper + 1e-4

    @pytest.mark.parametrize("shear", [pytest.param({}, id="empty"), pytest.param({"z": 10}, id="unknown-axis")])
    def test_shear_mapping_without_an_axis_is_rejected(self, shear: dict[str, Any]) -> None:
        """A ``shear`` mapping with neither ``x`` nor ``y`` is rejected, as Albumentations rejects it."""
        with pytest.raises(ValueError, match='"x" or key "y"'):
            kornia_transforms._make_affine({"shear": shear, "p": 1.0})

    @pytest.mark.parametrize(
        "shear",
        [
            pytest.param((3, 3, -7, -7), id="four-bounds"),
            pytest.param([[3, 3], [-7, -7]], id="nested-bounds"),
            pytest.param(torch.tensor([[3.0, 3.0], [-7.0, -7.0]]), id="tensor-bounds"),
        ],
    )
    def test_pipeline_preserves_native_shear_bounds(self, shear: Any) -> None:
        """Previously accepted Kornia inputs still specify distinct fixed angles for each axis."""
        pipeline = build_kornia_pipeline({"Affine": {"shear": shear, "p": 1.0}}, 32)
        transform: Any = _only_child(pipeline, "RandomAffine")

        params = transform.forward_parameters(torch.Size([1, 3, 32, 32]))

        torch.testing.assert_close(torch.cat((params["shear_x"], params["shear_y"])), torch.tensor([3.0, -7.0]))

    @pytest.mark.parametrize("shear", [4, pytest.param((4, 4), id="fixed-range")])
    def test_pixel_translation_keeps_both_shear_axes(self, shear: int | tuple[int, int]) -> None:
        """The training pre-resize builder combines whole-pixel translation with fixed shear on both axes."""
        config = {"Affine": {"translate_px": 2, "shear": shear, "p": 1.0}}
        transform: Any = _only_child(KorniaPreResize(config, 32, None).pipeline, "PixelTranslatedGeneralAffine")

        params = transform.forward_parameters(torch.Size([1, 3, 32, 32]))

        torch.testing.assert_close(torch.cat((params["shear_x"], params["shear_y"])), torch.tensor([4.0, 4.0]))

    @pytest.mark.parametrize(
        ("shear", "expected"),
        [
            pytest.param(0, ((1, 0), (0, 1)), id="zero"),
            pytest.param({"x": 45, "y": 0}, ((1, -1), (0, 1)), id="positive-x"),
            pytest.param({"x": 0, "y": -45}, ((1, 0), (1, 1)), id="negative-y"),
            pytest.param({"x": 45, "y": -45}, ((1, -1), (1, 0)), id="both-axes"),
        ],
    )
    def test_forward_matrix_applies_signed_shear(
        self, shear: int | dict[str, int], expected: tuple[tuple[int, int], tuple[int, int]]
    ) -> None:
        """Applying Affine uses the requested shear directions in Kornia's ordered composition."""
        transform = kornia_transforms._make_affine({"shear": shear, "p": 1.0})

        transform(torch.zeros((1, 3, 32, 32)))

        torch.testing.assert_close(transform.transform_matrix[0, :2, :2], torch.tensor(expected, dtype=torch.float32))


@_requires_kornia
@_requires_albumentations
class TestColorJitterMatchesAlbumentations:
    """``ColorJitter`` must produce the same image on the Kornia backend as on the Albumentations backend."""

    @pytest.mark.parametrize(
        "factors",
        [
            pytest.param({"brightness": (1.3, 1.3)}, id="brightness"),
            pytest.param({"contrast": (1.3, 1.3)}, id="contrast"),
            pytest.param({"saturation": (1.3, 1.3)}, id="saturation"),
            pytest.param({"hue": (0.1, 0.1)}, id="hue"),
        ],
    )
    def test_fixed_factor_matches_albumentations(self, factors: dict[str, tuple[float, float]]) -> None:
        """A fixed factor gives the Albumentations image: brightness scales, it does not shift."""
        import albumentations

        params = {"brightness": (1.0, 1.0), "contrast": (1.0, 1.0), "saturation": (1.0, 1.0), "hue": (0.0, 0.0)}
        params.update(factors)
        generator = torch.Generator().manual_seed(0)
        image = torch.rand(1, 3, 16, 16, generator=generator) * 0.6 + 0.1

        cpu = albumentations.ColorJitter(p=1.0, **params)(image=image[0].permute(1, 2, 0).numpy())["image"]
        gpu = kornia_transforms._make_color_jitter({**params, "p": 1.0})(image)

        torch.testing.assert_close(gpu[0], torch.from_numpy(cpu).permute(2, 0, 1), rtol=1e-4, atol=1e-5)

    @pytest.mark.parametrize(
        "params",
        [pytest.param({}, id="no-factors"), pytest.param({"brightness": (0.5, 0.6)}, id="brightness-only")],
    )
    def test_unset_factors_use_the_albumentations_defaults(self, params: dict[str, tuple[float, float]]) -> None:
        """A factor left out of the config samples from the Albumentations default range, not from no change."""
        import albumentations

        cpu = albumentations.ColorJitter(p=1.0, **params)
        gpu = kornia_transforms._make_color_jitter({**params, "p": 1.0})

        for name in ("brightness", "contrast", "saturation", "hue"):
            assert tuple(getattr(gpu, name)) == pytest.approx(tuple(getattr(cpu, name))), name

    @pytest.mark.parametrize("num_channels", [1, 4])
    def test_default_saturation_and_hue_are_skipped_without_three_channels(self, num_channels: int) -> None:
        """Saturation and hue need RGB, so their defaults must not stop a model with another channel count."""
        image = torch.rand(2, num_channels, 16, 16, generator=torch.Generator().manual_seed(0))
        transform = kornia_transforms._make_color_jitter({"brightness": (0.5, 0.5), "contrast": 0, "p": 1.0})

        torch.testing.assert_close(transform(image), image * 0.5)

    def test_zero_factors_leave_the_image_unchanged(self) -> None:
        """Explicit zeros still switch every factor off."""
        image = torch.rand(1, 3, 16, 16, generator=torch.Generator().manual_seed(0))
        transform = kornia_transforms._make_color_jitter(
            {"brightness": 0, "contrast": 0, "saturation": 0, "hue": 0, "p": 1.0}
        )

        torch.testing.assert_close(transform(image), image, rtol=0, atol=1e-5)


@_requires_kornia
class TestColorJitterDefaults:
    """The Kornia pipeline applies ColorJitter defaults to the expected images."""

    @pytest.mark.parametrize("num_channels", [1, 4])
    @pytest.mark.parametrize("explicit_rgb_factors", [False, True])
    def test_default_non_rgb_contrast_uses_per_image_mean(self, num_channels: int, explicit_rgb_factors: bool) -> None:
        """A bright batch peer cannot change a constant image through the default contrast factor."""
        rgb_factors = {"saturation": 0, "hue": 0} if explicit_rgb_factors else {}
        config = {"ColorJitter": {"brightness": 0, "p": 1.0, **rgb_factors}}
        pipeline = build_kornia_pipeline(config, resolution=16)
        constant = torch.full((num_channels, 16, 16), 0.25)
        spatial_gradient = torch.linspace(0.6, 0.9, 256).reshape(1, 16, 16)
        channel_offsets = torch.linspace(0, 0.06, num_channels).reshape(num_channels, 1, 1)
        gradient = spatial_gradient + channel_offsets
        images = torch.stack((constant, gradient))
        boxes = torch.tensor([[[1.0, 1.0, 8.0, 8.0]]]).repeat(2, 1, 1)

        torch.manual_seed(0)
        augmented, _ = pipeline(images, boxes)

        torch.testing.assert_close(augmented[0], constant)
        assert not torch.allclose(augmented[1], gradient)
        contrast = (augmented[1, 0, -1, -1] - augmented[1, 0, 0, 0]) / (gradient[0, -1, -1] - gradient[0, 0, 0])
        mean = gradient.mean()
        torch.testing.assert_close(augmented[1], mean + contrast * (gradient - mean))

    @pytest.mark.parametrize(
        ("factor", "limits"),
        [pytest.param("saturation", (0.8, 1.2), id="saturation"), pytest.param("hue", (-0.5, 0.5), id="hue")],
    )
    def test_omitted_rgb_factor_matches_explicit_range(self, factor: str, limits: tuple[float, float]) -> None:
        """An omitted RGB factor changes pixels as the same explicitly configured range does."""
        params = dict(brightness=0, contrast=0, saturation=0, hue=0, p=1.0)
        del params[factor]
        image = torch.tensor([0.6, 0.4, 0.15]).reshape(1, 3, 1, 1).expand(1, 3, 16, 16).contiguous()
        boxes = torch.tensor([[[1.0, 1.0, 8.0, 8.0]]])
        omitted = build_kornia_pipeline({"ColorJitter": params}, resolution=16)
        explicit = build_kornia_pipeline({"ColorJitter": {**params, factor: limits}}, resolution=16)

        torch.manual_seed(0)
        omitted_output, _ = omitted(image, boxes)
        torch.manual_seed(0)
        explicit_output, _ = explicit(image, boxes)

        assert not torch.allclose(omitted_output, image)
        torch.testing.assert_close(omitted_output, explicit_output)

    def test_zero_probability_disables_omitted_factors(self) -> None:
        """Omitted factors leave pixels unchanged when the transform probability is zero."""
        pipeline = build_kornia_pipeline({"ColorJitter": {"p": 0.0}}, resolution=16)
        image = torch.tensor([0.6, 0.4, 0.15]).reshape(1, 3, 1, 1).expand(1, 3, 16, 16).contiguous()
        boxes = torch.tensor([[[1.0, 1.0, 8.0, 8.0]]])

        augmented, _ = pipeline(image, boxes)

        torch.testing.assert_close(augmented, image)


@_requires_kornia
class TestRandomBrightnessContrastMatchesAlbumentations:
    """``RandomBrightnessContrast`` limits are deltas around 0 on the Kornia backend, as on the Albumentations one."""

    @_requires_albumentations
    @pytest.mark.parametrize(
        "limits",
        [
            pytest.param({"brightness_limit": (0.1, 0.1)}, id="brighter"),
            pytest.param({"brightness_limit": (-0.1, -0.1)}, id="darker"),
            pytest.param({"brightness_limit": (1.1, 1.1)}, id="saturate-white"),
            pytest.param({"brightness_limit": (-1.1, -1.1)}, id="saturate-black"),
            pytest.param({"contrast_limit": (0.1, 0.1)}, id="more-contrast"),
            pytest.param({"contrast_limit": (-0.1, -0.1)}, id="less-contrast"),
        ],
    )
    def test_fixed_limit_matches_albumentations(self, limits: dict[str, tuple[float, float]]) -> None:
        """A fixed limit gives the Albumentations image instead of a nearly black one."""
        import albumentations

        params = {"brightness_limit": (0.0, 0.0), "contrast_limit": (0.0, 0.0)}
        params.update(limits)
        generator = torch.Generator().manual_seed(0)
        image = torch.rand(1, 3, 16, 16, generator=generator) * 0.6 + 0.2

        cpu = albumentations.RandomBrightnessContrast(p=1.0, **params)(image=image[0].permute(1, 2, 0).numpy())["image"]
        gpu = kornia_transforms._make_random_brightness_contrast({**params, "p": 1.0})(image)

        torch.testing.assert_close(gpu[0], torch.from_numpy(cpu).permute(2, 0, 1), rtol=1e-4, atol=1e-5)

    @pytest.mark.parametrize("factor", ["brightness_factor", "contrast_factor"])
    @pytest.mark.parametrize(
        ("limit", "lower", "upper"),
        [
            pytest.param((0.1, 0.3), 1.1, 1.3, id="tuple"),
            pytest.param([0.1, 0.3], 1.1, 1.3, id="list"),
            pytest.param(np.array([0.1, 0.3]), 1.1, 1.3, id="array"),
            pytest.param((-1, 1), 0.0, 2.0, id="full-range"),
            pytest.param(0.2, 0.8, 1.2, id="scalar"),
            pytest.param(np.float32(0.2), 0.8, 1.2, id="numpy-scalar"),
        ],
    )
    def test_limit_samples_factors_around_one(self, factor: str, limit: Any, lower: float, upper: float) -> None:
        """Each accepted form of a limit samples Kornia factors from the whole interval ``1 + limit``."""
        config = {"RandomBrightnessContrast": {"brightness_limit": limit, "contrast_limit": limit, "p": 1.0}}
        transform: Any = _only_child(build_kornia_pipeline(config, 32), "ColorJiggle")

        torch.manual_seed(0)
        sampled = transform.forward_parameters(torch.Size([256, 3, 8, 8]))[factor]

        edge_tolerance = 0.05 * (upper - lower)
        assert lower - 1e-4 <= float(sampled.min()) <= lower + edge_tolerance
        assert upper - edge_tolerance <= float(sampled.max()) <= upper + 1e-4

    @pytest.mark.parametrize(
        ("limit", "pixel"),
        [
            pytest.param((0.5, 1.5), 0.0, id="brighten-black"),
            pytest.param((-1.5, -0.5), 1.0, id="darken-white"),
        ],
    )
    def test_wide_brightness_range_samples_before_saturation(self, limit: tuple[float, float], pixel: float) -> None:
        """A wide brightness range preserves the share of in-range samples that saturate."""
        config = {"RandomBrightnessContrast": {"brightness_limit": limit, "contrast_limit": 0.0, "p": 1.0}}
        pipeline = build_kornia_pipeline(config, 32)
        torch.manual_seed(0)
        images = torch.full((512, 3, 8, 8), pixel)
        boxes = torch.tensor([[[1.0, 1.0, 6.0, 6.0]]]).expand(512, -1, -1).clone()

        augmented, _ = pipeline(images, boxes)
        # Taking the magnitude makes brightening and darkening share the same saturation thresholds.
        change = (augmented[:, 0, 0, 0] - pixel).abs()

        assert 0.4 < (change == 1.0).float().mean().item() < 0.6
        assert 0.15 < (change < 0.75).float().mean().item() < 0.35

    @pytest.mark.parametrize("delta", [-1.5, 1.5])
    def test_wide_brightness_draw_reaches_pixel_transform(self, delta: float) -> None:
        """A brightness delta beyond one reaches Kornia unclipped, which output pixels alone do not always show."""
        transform = kornia_transforms._make_random_brightness_contrast(
            {"brightness_limit": (delta, delta), "contrast_limit": 0.0, "p": 1.0}
        )

        sampled = transform.forward_parameters(torch.Size([1, 3, 8, 8]))["brightness_factor"]

        torch.testing.assert_close(sampled, torch.tensor([1.0 + delta]))


@_requires_kornia
@_requires_albumentations
class TestSharpenMatchesAlbumentations:
    """``Sharpen`` must sharpen as strongly on the Kornia backend as on the Albumentations backend."""

    @pytest.mark.parametrize("alpha", [0.0, 0.1, 0.2, 0.5, 1.0])
    def test_fixed_alpha_matches_albumentations(self, alpha: float) -> None:
        """A fixed alpha at lightness 1 gives the Albumentations image away from the border."""
        import albumentations

        generator = torch.Generator().manual_seed(0)
        image = torch.rand(1, 3, 16, 16, generator=generator) * 0.2 + 0.4

        sharpen = albumentations.Sharpen(alpha=(alpha, alpha), lightness=(1.0, 1.0), p=1.0)
        cpu = torch.from_numpy(sharpen(image=image[0].permute(1, 2, 0).numpy())["image"]).permute(2, 0, 1)
        gpu = kornia_transforms._make_sharpen({"alpha": (alpha, alpha), "p": 1.0})(image)[0]

        # Kornia leaves the one-pixel border unchanged, while Albumentations pads the image and sharpens it.
        torch.testing.assert_close(gpu[:, 1:-1, 1:-1], cpu[:, 1:-1, 1:-1], rtol=1e-4, atol=1e-5)


@_requires_kornia
class TestClaheMatchesAlbumentations:
    """CLAHE equalizes the lightness of each image with a strength of its own, as on the Albumentations backend."""

    @staticmethod
    def _colorful_image() -> np.ndarray:
        """Return a 64x64 RGB uint8 image whose red, green and blue channels have different histograms.

        Examples:
            >>> image = TestClaheMatchesAlbumentations._colorful_image()
            >>> image.shape, image.dtype.name
            ((64, 64, 3), 'uint8')
        """
        rows, columns = np.meshgrid(np.linspace(0, 1, 64), np.linspace(0, 1, 64), indexing="ij")
        channels = (0.35 + 0.4 * columns, 0.3 + 0.2 * rows, 0.45 + 0.1 * np.sin(9 * rows * columns))
        return (np.stack(channels, axis=-1) * 255).round().astype(np.uint8)

    @pytest.mark.parametrize("clip_limit", [1.0, 2.0, 4.0])
    @pytest.mark.parametrize("channels", [1, 3])
    @_requires_albumentations
    def test_output_matches_albumentations(self, clip_limit: float, channels: int) -> None:
        """A fixed clip limit gives the Albumentations image, for RGB and for grayscale input."""
        import albumentations

        image = self._colorful_image()[..., :channels]
        params = {"clip_limit": (clip_limit, clip_limit), "tile_grid_size": (4, 4), "p": 1.0}
        expected = albumentations.CLAHE(**params)(image=image)["image"].astype(np.float32) / 255

        batch = torch.from_numpy(image).permute(2, 0, 1)[None].float() / 255
        output = kornia_transforms._make_clahe(params)(batch)[0].permute(1, 2, 0).numpy()

        assert np.abs(output - expected).mean() < 0.01

    def test_gray_pixels_stay_gray_next_to_colored_ones(self) -> None:
        """Equalizing an image that is half gray and half colored leaves the gray half without a color cast."""
        batch = torch.from_numpy(self._colorful_image()).permute(2, 0, 1)[None].float() / 255
        batch[..., :32] = batch[:, :1, :, :32]
        clahe = kornia_transforms._make_clahe({"clip_limit": (4.0, 4.0), "tile_grid_size": (2, 2), "p": 1.0})

        gray_half = clahe(batch)[..., :32]

        assert (gray_half.amax(dim=1) - gray_half.amin(dim=1)).max() < 0.01

    @pytest.mark.parametrize("channels", [1, 3, 4])
    def test_values_outside_the_image_range_are_clipped_first(self, channels: int) -> None:
        """Noise that pushes pixels below 0 or above 1 gives the same result as the clipped image."""
        generator = torch.Generator().manual_seed(0)
        noisy = 0.5 + 0.4 * torch.randn(2, channels, 64, 64, generator=generator)
        clahe = kornia_transforms._make_clahe({"clip_limit": (4.0, 4.0), "tile_grid_size": (4, 4), "p": 1.0})

        torch.testing.assert_close(clahe(noisy), clahe(noisy.clamp(0, 1)))

    def test_each_image_gets_its_own_clip_limit(self) -> None:
        """Every image of a batch is equalized with the clip limit sampled for it, not with the first one."""
        image = torch.from_numpy(self._colorful_image()).permute(2, 0, 1)[None].float() / 255
        clahe = kornia_transforms._make_clahe({"clip_limit": (1.0, 8.0), "tile_grid_size": (4, 4), "p": 1.0})
        torch.manual_seed(0)

        output = clahe(image.repeat(4, 1, 1, 1))

        for row, clip_limit in zip(output, clahe._params["clip_limit_factor"].tolist(), strict=True):
            fixed = {"clip_limit": (clip_limit, clip_limit), "tile_grid_size": (4, 4), "p": 1.0}
            torch.testing.assert_close(row, kornia_transforms._make_clahe(fixed)(image)[0])
        assert not torch.allclose(output[0], output[1])

    def test_unselected_images_stay_unchanged_and_replay_repeats_the_draw(self) -> None:
        """With ``p`` below one, skipped images are untouched and replayed parameters give the same batch."""
        images = torch.from_numpy(self._colorful_image()).permute(2, 0, 1)[None].float().repeat(16, 1, 1, 1) / 255
        clahe = kornia_transforms._make_clahe({"clip_limit": (1.0, 8.0), "tile_grid_size": (4, 4), "p": 0.5})
        torch.manual_seed(0)

        output = clahe(images)

        selected = clahe._params["batch_prob"].bool()
        assert 0 < selected.sum() < len(images)
        assert torch.equal(output[~selected], images[~selected])
        torch.testing.assert_close(clahe(images, params=clahe._params), output)

    def test_other_channel_counts_equalize_each_channel(self) -> None:
        """A four-channel image has no lightness, so each channel is equalized on its own."""
        rgb = torch.from_numpy(self._colorful_image()).permute(2, 0, 1)[None].float() / 255
        images = torch.cat([rgb, rgb[:, :1]], dim=1)
        clahe = kornia_transforms._make_clahe({"clip_limit": (4.0, 4.0), "tile_grid_size": (4, 4), "p": 1.0})

        output = clahe(images)

        torch.testing.assert_close(output[:, :1], clahe(images[:, :1]))
        torch.testing.assert_close(output[:, 3], output[:, 0])
