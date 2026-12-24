# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for PostProcess box clamping behaviour."""

import weakref

import pytest
import torch
import torch.nn.functional as F  # noqa: N812
from pytest_mock import MockerFixture

from rfdetr.models import postprocess
from rfdetr.models.postprocess import PostProcess
from rfdetr.utilities import box_ops
from tests._markers import _cuda_marks, _requires_cuda, _requires_torch_xla


def _cyclic_mask_case(
    num_queries: int,
    num_select: int,
    mask_hw: int = 8,
    size: int = 64,
    device: str | torch.device = "cpu",
    target_device: str | torch.device | None = None,
) -> tuple[torch.Tensor, ...]:
    """Return ``_postprocess_masks`` arguments for one image whose top-k cycles through the queries.

    Args:
        num_queries: Number of mask-head queries.
        num_select: Number of selected detections; query ``i % num_queries`` is picked for detection ``i``.
        mask_hw: Side of the square native mask-head resolution.
        size: Side of the square target image size.
        device: Device of every tensor except possibly ``target_sizes``.
        target_device: Device of ``target_sizes``; defaults to ``device``.

    Returns:
        ``(out_masks, scores, labels, boxes, topk_boxes, target_sizes)``.

    Examples:
        >>> out_masks, _, _, _, topk_boxes, target_sizes = _cyclic_mask_case(4, 6)
        >>> out_masks.shape, topk_boxes.tolist(), target_sizes.tolist()
        (torch.Size([1, 4, 8, 8]), [[0, 1, 2, 3, 0, 1]], [[64, 64]])
    """
    target_device = device if target_device is None else target_device
    out_masks = torch.randn(1, num_queries, mask_hw, mask_hw, device=device)
    scores = torch.rand(1, num_select, device=device)
    labels = torch.zeros(1, num_select, dtype=torch.long, device=device)
    boxes = torch.zeros(1, num_select, 4, device=device)
    topk_boxes = (torch.arange(num_select) % num_queries).unsqueeze(0).to(device)
    target_sizes = torch.tensor([[size, size]], device=target_device)
    return out_masks, scores, labels, boxes, topk_boxes, target_sizes


def _chunked_upsampled_masks(out_masks: torch.Tensor, topk_boxes: torch.Tensor, size: int) -> torch.Tensor:
    """Return the selected masks resized chunk by chunk to ``size`` x ``size`` and thresholded at 0 (reference result).

    Examples:
        >>> _chunked_upsampled_masks(torch.ones(1, 2, 4, 4), torch.tensor([[0, 1, 0]]), 8).shape
        torch.Size([3, 1, 8, 8])
    """
    selected = out_masks[0].index_select(0, topk_boxes[0])
    chunk = postprocess._MASK_CHUNK
    return torch.cat(
        [
            F.interpolate(
                selected[start : start + chunk].unsqueeze(1), size=(size, size), mode="bilinear", align_corners=False
            )
            > 0.0
            for start in range(0, selected.shape[0], chunk)
        ],
        dim=0,
    )


class TestGatherAndScaleBoxes:
    """Tests for :meth:`PostProcess._gather_and_scale_boxes`."""

    @pytest.fixture
    def duplicate_query_boxes(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return in-bounds ``(out_bbox, topk_boxes, target_sizes)`` selecting query 2 twice, then query 1.

        All boxes are in-bounds, so clamping is a no-op and the gather is an exact row copy.

        Examples:
            Pytest fixtures cannot be called directly outside fixture injection.

            >>> TestGatherAndScaleBoxes.duplicate_query_boxes(None)  # doctest: +SKIP
        """
        out_bbox = torch.tensor(
            [
                [
                    [0.20, 0.30, 0.10, 0.10],
                    [0.50, 0.50, 0.20, 0.20],
                    [0.70, 0.40, 0.15, 0.25],
                ]
            ]
        )  # (B=1, Q=3, 4)
        topk_boxes = torch.tensor([[2, 2, 1]])  # query 2 selected twice, then query 1 (out of order)
        target_sizes = torch.tensor([[480, 640]])  # (h, w)
        return out_bbox, topk_boxes, target_sizes

    def test_clamps_boxes_to_image_bounds(self):
        """Boxes that extrapolate beyond [0, 1] in normalized space are clamped to pixel-space image dimensions after
        scaling."""
        # cxcywh normalized: [0] negative x1/y1 after scale (-25.6, -19.2), [1] x2/y2 overflow (665.6, 499.2),
        # [2] in-bounds control.
        out_bbox = torch.tensor(
            [
                [
                    [0.01, 0.01, 0.10, 0.10],
                    [0.99, 0.99, 0.10, 0.10],
                    [0.50, 0.50, 0.20, 0.20],
                ]
            ]
        )  # shape (B=1, Q=3, 4)

        topk_boxes = torch.tensor([[0, 1, 2]])  # select all three
        target_sizes = torch.tensor([[480, 640]])  # (h, w)

        boxes = PostProcess._gather_and_scale_boxes(out_bbox, topk_boxes, target_sizes)

        img_h, img_w = 480, 640

        # All coords must be >= 0
        assert (boxes >= 0).all(), f"Negative coords present: {boxes[boxes < 0]}"
        # x1, x2 must be <= image width
        assert (boxes[..., 0] <= img_w).all()
        assert (boxes[..., 2] <= img_w).all()
        # y1, y2 must be <= image height
        assert (boxes[..., 1] <= img_h).all()
        assert (boxes[..., 3] <= img_h).all()

        # Exact clamped values — a bounds-only check cannot catch a clamp returning e.g. 1.0 instead of 0.0
        assert boxes[0, 0, 0].item() == pytest.approx(0.0), "x1 of underflowing box must clamp to 0"
        assert boxes[0, 0, 1].item() == pytest.approx(0.0), "y1 of underflowing box must clamp to 0"
        assert boxes[0, 1, 2].item() == pytest.approx(640.0), "x2 of overflowing box must clamp to img_w"
        assert boxes[0, 1, 3].item() == pytest.approx(480.0), "y2 of overflowing box must clamp to img_h"

    def test_in_bounds_boxes_unchanged(self):
        """Boxes already within image bounds are not altered by clamping."""
        out_bbox = torch.tensor(
            [
                [
                    [0.30, 0.30, 0.20, 0.20],
                    [0.70, 0.60, 0.30, 0.40],
                ]
            ]
        )

        topk_boxes = torch.tensor([[0, 1]])
        target_sizes = torch.tensor([[480, 640]])

        boxes = PostProcess._gather_and_scale_boxes(out_bbox, topk_boxes, target_sizes)

        # Manually computed expected values (no clamping needed)
        expected = torch.tensor(
            [
                [
                    [128.0, 96.0, 256.0, 192.0],  # cx=0.30,cy=0.30,w=0.20,h=0.20
                    [352.0, 192.0, 544.0, 384.0],  # cx=0.70,cy=0.60,w=0.30,h=0.40
                ]
            ]
        )

        assert torch.allclose(boxes, expected, atol=1e-4), (
            f"In-bounds boxes were altered.\nExpected:\n{expected}\nGot:\n{boxes}"
        )

    def test_multiple_images_in_batch(self):
        """Clamping works correctly across a batch of mixed image sizes."""
        out_bbox = torch.tensor(
            [
                [
                    [0.01, 0.50, 0.10, 0.20],  # image 0: negative x1
                ],
                [
                    [0.99, 0.50, 0.10, 0.20],  # image 1: x2 overflow
                ],
            ]
        )

        topk_boxes = torch.tensor([[0], [0]])
        target_sizes = torch.tensor(
            [
                [300, 400],  # image 0: 400×300
                [600, 800],  # image 1: 800×600
            ]
        )

        boxes = PostProcess._gather_and_scale_boxes(out_bbox, topk_boxes, target_sizes)

        # Per-image upper bounds for (x1, y1, x2, y2): (img_w, img_h, img_w, img_h)
        upper = torch.tensor([[[400.0, 300.0, 400.0, 300.0]], [[800.0, 600.0, 800.0, 600.0]]])
        assert (boxes >= 0).all(), f"Negative coords present: {boxes[boxes < 0]}"
        assert (boxes <= upper).all(), f"Coords exceed their own image size.\nBounds:\n{upper}\nGot:\n{boxes}"

    def test_gathers_duplicate_and_out_of_order_indices(self, duplicate_query_boxes):
        """Top-k can pick the same query under two classes; each pick must reproduce that query's exact scaled box.

        The box gather selects whole rows by query index, so duplicated and out-of-order indices must copy the source
        box verbatim for every occurrence. Mirrors the TRT-benchmark twin on the shipped PostProcess path.
        """
        out_bbox, topk_boxes, target_sizes = duplicate_query_boxes

        boxes = PostProcess._gather_and_scale_boxes(out_bbox, topk_boxes, target_sizes)

        # Expected computed independently from raw input, not by re-invoking the function under test.
        scale = torch.tensor([640.0, 480.0, 640.0, 480.0])
        expected = box_ops.box_cxcywh_to_xyxy(out_bbox[0]) * scale
        assert torch.equal(boxes[0, 0], expected[2])
        assert torch.equal(boxes[0, 1], expected[2])
        assert torch.equal(boxes[0, 2], expected[1])

    @pytest.mark.gpu
    @_requires_cuda
    def test_cuda_matches_cpu_for_duplicated_indices(self, duplicate_query_boxes):
        """Box selection is an arithmetic-free row copy, so CUDA must reproduce the CPU result bit-for-bit even with
        duplicated and out-of-order indices."""
        out_bbox, topk_boxes, target_sizes = duplicate_query_boxes

        cpu_boxes = PostProcess._gather_and_scale_boxes(out_bbox, topk_boxes, target_sizes)
        cuda_boxes = PostProcess._gather_and_scale_boxes(out_bbox.cuda(), topk_boxes.cuda(), target_sizes.cuda())

        assert torch.equal(cpu_boxes, cuda_boxes.cpu())


class TestPostProcessForward:
    """Integration tests for :meth:`PostProcess.forward`."""

    @pytest.mark.parametrize(
        ("dtype", "width"),
        [
            pytest.param(torch.float16, 1.5, id="float16"),
            pytest.param(torch.bfloat16, 12.0, id="bfloat16"),
            pytest.param(torch.float32, 12.0, id="float32"),
            pytest.param(torch.float64, 12.0, id="float64"),
        ],
    )
    @pytest.mark.parametrize("score_threshold", [None, 0.5])
    def test_small_boxes_keep_their_width_in_pixel_space(
        self, dtype: torch.dtype, width: float, score_threshold: float | None
    ) -> None:
        """Decode exactly representable narrow boxes on a 4K frame without collapsing their width."""
        outputs = {
            "pred_logits": torch.tensor([[[2.0]]], dtype=dtype),
            "pred_boxes": torch.tensor([[[0.875, 0.5, width / 4096, 0.125]]], dtype=dtype),
        }
        target_sizes = torch.tensor([[2160, 4096]])

        actual = PostProcess(num_select=1)(outputs, target_sizes, score_threshold=score_threshold)[0]["boxes"]

        # The pixel center is (3584, 1080) and the height is 270 px. Every normalized input is exact in its dtype.
        expected_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        expected = torch.tensor([[3584 - width / 2, 945, 3584 + width / 2, 1215]], dtype=expected_dtype)
        torch.testing.assert_close(actual.to(expected_dtype), expected, rtol=0, atol=0)
        assert actual.dtype == expected_dtype

    @pytest.mark.parametrize("head", ["boxes", "masks", "keypoints"])
    def test_rows_carry_their_query_index(self, head: str) -> None:
        """Every result row names the query it came from, the same query select_queries reports for that row."""
        generator = torch.Generator().manual_seed(0)
        outputs = {
            "pred_logits": torch.tensor([[[3.0, 2.0], [1.0, 4.0], [0.0, -1.0]]]),
            "pred_boxes": torch.rand(1, 3, 4, generator=generator),
        }
        post_process = PostProcess(num_select=4)
        if head == "masks":
            outputs["pred_masks"] = torch.randn(1, 3, 4, 4, generator=generator)
        if head == "keypoints":
            outputs["pred_keypoints"] = torch.randn(1, 3, 4, 7, generator=generator)
            post_process = PostProcess(num_select=4, num_keypoints_per_class=[2, 2])
        sizes = torch.tensor([[8, 8]])

        queries = post_process.select_queries(outputs, sizes)[3]

        assert post_process(outputs, sizes)[0]["query_indices"].tolist() == queries[0].tolist() == [1, 0, 0, 1]

    def test_clamps_edge_boxes_to_bounds(self):
        """PostProcess.forward returns non-negative in-bounds boxes for edge-hugging predictions."""
        post_process = PostProcess(num_select=2)
        outputs = {
            "pred_logits": torch.tensor([[[10.0, -10.0], [9.0, -10.0]]]),
            "pred_boxes": torch.tensor([[[0.01, 0.01, 0.10, 0.10], [0.99, 0.99, 0.10, 0.10]]]),
        }
        target_sizes = torch.tensor([[480, 640]])
        results = post_process(outputs, target_sizes)
        boxes = results[0]["boxes"]
        assert (boxes >= 0).all(), f"Negative coords present: {boxes[boxes < 0]}"
        assert (boxes[..., 0] <= 640).all(), "x1 exceeds img_w (640)"
        assert (boxes[..., 2] <= 640).all(), "x2 exceeds img_w (640)"
        assert (boxes[..., 1] <= 480).all(), "y1 exceeds img_h (480)"
        assert (boxes[..., 3] <= 480).all(), "y2 exceeds img_h (480)"


class TestPostProcessMasks:
    """Tests for :meth:`PostProcess._postprocess_masks` mask resizing."""

    def test_chunked_upsample_preserves_shape_for_large_k(self):
        """Chunked upsampling of K=64 masks returns full-resolution boolean masks of shape [K, 1, H, W]."""
        args = _cyclic_mask_case(64, 64, mask_hw=16, size=512)

        results = PostProcess._postprocess_masks(*args)

        masks = results[0]["masks"]
        assert masks.shape == (64, 1, 512, 512)
        assert masks.dtype == torch.bool

    def test_native_resolution_skips_upsample_when_flag_false(self):
        """upsample_masks_to_image_size=False returns masks at native mask-head resolution instead of target_sizes (opt-
        in validation-cost reduction, see TrainConfig.eval_masks_head_resolution)."""
        args = _cyclic_mask_case(8, 8, mask_hw=16, size=512)

        results = PostProcess._postprocess_masks(*args, upsample_masks_to_image_size=False)

        masks = results[0]["masks"]
        assert masks.shape == (8, 1, 16, 16)
        assert masks.dtype == torch.bool

    def test_native_resolution_thresholds_at_zero_same_as_upsampled_path(self):
        """Native-resolution masks apply the same logit > 0.0 threshold as the upsampled path."""
        out_masks = torch.tensor([[[[5.0, -5.0], [-1.0, 1.0]]]])  # [B=1, Q=1, Hm=2, Wm=2]
        scores = torch.tensor([[0.9]])
        labels = torch.zeros(1, 1, dtype=torch.long)
        boxes = torch.zeros(1, 1, 4)
        topk_boxes = torch.tensor([[0]])
        target_sizes = torch.tensor([[100, 100]])

        results = PostProcess._postprocess_masks(
            out_masks, scores, labels, boxes, topk_boxes, target_sizes, upsample_masks_to_image_size=False
        )

        expected = torch.tensor([[True, False], [False, True]])
        assert torch.equal(results[0]["masks"].squeeze(1)[0], expected)

    @pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_cuda_marks)])
    @pytest.mark.parametrize(
        ("batch", "upsample", "expected_calls"),
        [
            pytest.param(4, True, [(4, 2)], id="upsampled-batch"),
            pytest.param(4, False, [], id="native-resolution"),
            pytest.param(0, True, [], id="empty-upsampled-batch"),
        ],
    )
    def test_target_sizes_are_read_once_per_upsampled_batch(
        self, mocker, device: str, batch: int, upsample: bool, expected_calls: list[tuple[int, ...]]
    ) -> None:
        """A non-empty upsampled batch reads all target sizes together; other paths do not read them.

        On CUDA this is the device-to-host synchronization collapsed from one per image to one per batch.
        """
        out_masks = torch.randn(batch, 1, 2, 2, device=device)
        scores = torch.ones(batch, 1, device=device)
        labels = torch.zeros(batch, 1, dtype=torch.long, device=device)
        boxes = torch.zeros(batch, 1, 4, device=device)
        topk_boxes = torch.zeros(batch, 1, dtype=torch.long, device=device)
        target_sizes = torch.full((batch, 2), 8, dtype=torch.long, device=device)
        calls: list[tuple[int, ...]] = []
        original_tolist = torch.Tensor.tolist

        def tracked_tolist(tensor: torch.Tensor) -> object:
            """Record the tensor shape passed to ``tolist`` before delegating to PyTorch."""
            calls.append(tuple(tensor.shape))
            return original_tolist(tensor)

        mocker.patch.object(torch.Tensor, "tolist", tracked_tolist)

        PostProcess._postprocess_masks(
            out_masks, scores, labels, boxes, topk_boxes, target_sizes, upsample_masks_to_image_size=upsample
        )

        assert calls == expected_calls

    def test_upsampled_batch_pairs_non_square_target_sizes_with_their_mask_rows(self) -> None:
        """Each image keeps its own non-square target size and mask geometry after batched size conversion.

        This prevents a regression where ``target_sizes.tolist()`` is batched but the resulting rows are swapped or
        height/width are transposed before per-image interpolation.
        """
        out_masks = torch.tensor(
            [
                [[[5.0, -5.0, -5.0], [5.0, -5.0, -5.0]]],
                [[[-5.0, -5.0, 5.0], [-5.0, -5.0, 5.0]]],
            ]
        )
        scores = torch.tensor([[0.9], [0.8]])
        labels = torch.tensor([[1], [2]])
        boxes = torch.zeros(2, 1, 4)
        topk_boxes = torch.zeros(2, 1, dtype=torch.long)
        target_sizes = torch.tensor([[4, 9], [9, 4]])  # (H, W): landscape, then portrait

        results = PostProcess._postprocess_masks(out_masks, scores, labels, boxes, topk_boxes, target_sizes)

        expected_masks = [
            F.interpolate(out_masks[0, 0][None, None], size=(4, 9), mode="bilinear", align_corners=False) > 0.0,
            F.interpolate(out_masks[1, 0][None, None], size=(9, 4), mode="bilinear", align_corners=False) > 0.0,
        ]
        assert results[0]["masks"].shape == (1, 1, 4, 9)
        assert results[1]["masks"].shape == (1, 1, 9, 4)
        assert torch.equal(results[0]["masks"], expected_masks[0])
        assert torch.equal(results[1]["masks"], expected_masks[1])

    def test_duplicate_query_selection_repeats_the_same_mask_rows(self):
        """Top-k can pick the same query under two classes; each pick must yield that query's exact mask.

        The mask gather selects whole planes by query index, so duplicated and out-of-order indices must reproduce the
        source plane verbatim for every occurrence.
        """
        out_masks = torch.randn(1, 4, 8, 8)
        scores = torch.rand(1, 3)
        labels = torch.tensor([[0, 1, 0]])
        boxes = torch.zeros(1, 3, 4)
        topk_boxes = torch.tensor([[2, 2, 1]])  # query 2 selected twice (two classes), then query 1
        target_sizes = torch.tensor([[256, 256]])

        results = PostProcess._postprocess_masks(
            out_masks, scores, labels, boxes, topk_boxes, target_sizes, upsample_masks_to_image_size=False
        )

        masks = results[0]["masks"].squeeze(1)
        expected = out_masks[0] > 0.0
        assert torch.equal(masks[0], expected[2])
        assert torch.equal(masks[1], expected[2])
        assert torch.equal(masks[2], expected[1])

    def test_duplicate_query_selection_repeats_upsampled_masks_across_chunk_boundary(self):
        """With upsampling on (production default), duplicated query indices must yield identical resized masks even
        when the two occurrences fall in different _MASK_CHUNK interpolation chunks.

        The gather runs once before the chunked resize, so a duplicate straddling the 32-row chunk boundary exercises
        that the per-chunk interpolation stays row-independent and reproduces the source plane for every occurrence.
        """
        num_queries, num_select = 4, 48  # > _MASK_CHUNK (32) so the resize loop spans two chunks
        out_masks = torch.randn(1, num_queries, 8, 8)
        idx = [0] * num_select
        idx[0] = 2  # query 2 in chunk 0
        idx[40] = 2  # same query in chunk 1 (straddles the 32-row boundary)
        topk_boxes = torch.tensor([idx])
        scores = torch.rand(1, num_select)
        labels = torch.zeros(1, num_select, dtype=torch.long)
        boxes = torch.zeros(1, num_select, 4)
        target_sizes = torch.tensor([[64, 64]])

        results = PostProcess._postprocess_masks(
            out_masks, scores, labels, boxes, topk_boxes, target_sizes, upsample_masks_to_image_size=True
        )

        masks = results[0]["masks"]  # [K, 1, 64, 64] bool
        assert masks.shape == (num_select, 1, 64, 64)
        # Independent reference: resize query 2's source plane the same way the production path does.
        expected = (
            F.interpolate(out_masks[0, 2][None, None], size=(64, 64), mode="bilinear", align_corners=False) > 0.0
        )[0]
        assert torch.equal(masks[0], masks[40])  # both occurrences identical across the chunk boundary
        assert torch.equal(masks[0], expected)  # and each maps to the correct source query, not query 0

    @pytest.mark.parametrize(
        ("device", "num_select"),
        [
            pytest.param("cpu", 48),
            # Five chunks reach the preallocated CUDA branch; low-K CUDA selections keep the list/concat path.
            pytest.param("cuda", 160, marks=_cuda_marks),
        ],
    )
    def test_upsample_writes_chunks_into_preallocated_result_without_final_cat(
        self, mocker, device: str, num_select: int
    ) -> None:
        """Upsampling must preserve exact chunked interpolation while avoiding a full-size bool concat."""
        args = _cyclic_mask_case(4, num_select, device=device)
        expected = _chunked_upsampled_masks(args[0], args[4], 64)
        mocker.patch.object(
            torch,
            "cat",
            side_effect=AssertionError("mask upsampling must write into the preallocated result without torch.cat"),
        )

        result = PostProcess._postprocess_masks(*args, upsample_masks_to_image_size=True)[0]["masks"]

        assert torch.equal(result, expected)

    def test_upsample_drops_previous_chunk_buffer_before_next_chunk_is_built(self, monkeypatch):
        """The `del interpolated` after each `torch.gt` must free the transient chunk buffer before the next chunk's
        `F.interpolate` call starts, not merely by the time the loop reassigns the variable.

        Without the `del`, the previous chunk stays referenced by the loop variable for the full duration of the next
        `F.interpolate` call, so two chunks are briefly alive at once -- the same double-buffering this whole
        preallocation is meant to avoid, just smaller and confined to one loop iteration.
        """
        args = _cyclic_mask_case(4, 96)  # 3 chunks of 32, so the guard is exercised across two boundaries
        previous_chunk_ref = None
        real_interpolate = F.interpolate

        def _tracking_interpolate(*args: object, **kwargs: object) -> torch.Tensor:
            """Track interpolation output and require the previous chunk to be released before the next call.

            Examples:
                >>> callable(_tracking_interpolate)
                True
            """
            nonlocal previous_chunk_ref
            if previous_chunk_ref is not None:
                assert previous_chunk_ref() is None, (
                    "the previous chunk's buffer is still alive when the next chunk's F.interpolate starts"
                )
            result = real_interpolate(*args, **kwargs)
            previous_chunk_ref = weakref.ref(result)
            return result

        monkeypatch.setattr(postprocess.F, "interpolate", _tracking_interpolate)

        PostProcess._postprocess_masks(*args, upsample_masks_to_image_size=True)

    @pytest.mark.gpu
    @_requires_cuda
    def test_upsample_on_cuda_uses_legacy_path_for_low_k_memory_regression(self, mocker):
        """Low-K CUDA selections retain the lower-peak list/concat strategy."""
        args = _cyclic_mask_case(4, 100, device="cuda")  # four chunks cover shipped SegNano/SegSmall defaults
        cat = mocker.patch("torch.cat", wraps=torch.cat)

        result = PostProcess._postprocess_masks(*args, upsample_masks_to_image_size=True)[0]["masks"]

        assert cat.call_count == 1
        assert result.shape == (100, 1, 64, 64)

    @pytest.mark.xla
    @_requires_torch_xla
    def test_upsample_on_xla_uses_supported_fallback(self):
        """XLA exercises mask postprocessing without dispatching the unverified ``out=`` overload."""
        import torch_xla

        args = _cyclic_mask_case(4, 48, device=torch_xla.device(), target_device="cpu")
        expected = _chunked_upsampled_masks(args[0], args[4], 64)

        result = PostProcess._postprocess_masks(*args, upsample_masks_to_image_size=True)[0]["masks"]

        assert torch.equal(result, expected)

    def test_forward_threads_upsample_flag_from_constructor(self):
        """PostProcess.forward() must respect the constructor's upsample_masks_to_image_size setting."""
        batch, num_queries, mask_h, mask_w = 1, 4, 8, 8
        num_classes = 2
        pp = PostProcess(num_select=4, upsample_masks_to_image_size=False)
        outputs = {
            "pred_logits": torch.randn(batch, num_queries, num_classes),
            "pred_boxes": torch.rand(batch, num_queries, 4),
            "pred_masks": torch.randn(batch, num_queries, mask_h, mask_w),
        }
        target_sizes = torch.tensor([[256, 256]])

        results = pp(outputs, target_sizes)

        assert results[0]["masks"].shape[-2:] == (mask_h, mask_w)

    @staticmethod
    def _mask_case(num_select: int = 16, num_queries: int = 16, mask_hw: int = 8, batch: int = 1):
        """Return (out_masks, scores, labels, boxes, topk_boxes, target_sizes) with known scores.

        Scores descend within each image so a threshold of 0.5 keeps a known prefix, and each image starts lower than
        the previous one so a batch keeps a different number of rows per image.

        Examples:
            >>> out_masks, scores, *_ = TestPostProcessMasks._mask_case(num_select=4, batch=2)
            >>> out_masks.shape, scores.shape
            (torch.Size([2, 16, 8, 8]), torch.Size([2, 4]))
        """
        out_masks = torch.randn(batch, num_queries, mask_hw, mask_hw)
        scores = torch.stack([torch.linspace(0.95 - 0.3 * i, 0.05, num_select) for i in range(batch)])
        labels = torch.zeros(batch, num_select, dtype=torch.long)
        boxes = torch.zeros(batch, num_select, 4)
        topk_boxes = torch.arange(num_select).unsqueeze(0).repeat(batch, 1)
        target_sizes = torch.tensor([[64, 64]]).repeat(batch, 1)
        return out_masks, scores, labels, boxes, topk_boxes, target_sizes

    @pytest.mark.parametrize("threshold", [0.5, 1.0])
    def test_score_threshold_upsamples_only_the_kept_masks(self, mocker, threshold):
        """Masks that the caller's threshold discards must never reach the interpolation.

        The upsample runs at target-image resolution while the kept fraction is small (at ``num_select=100`` a COCO-
        style image keeps a handful), so resizing the discarded rows is work whose result is dropped a few lines later.
        Counting the interpolated rows rather than timing them keeps the test deterministic. A threshold of 1.0 keeps
        nothing and must skip the interpolation altogether rather than resize an empty tensor.

        ``num_select=100`` (> ``_MASK_CHUNK`` = 32) keeps enough rows above 0.5 to span several interpolation chunks,
        so the count also proves the chunked upsample loop stays correct under early filtering.
        """
        args = self._mask_case(num_select=100, num_queries=100)
        expected_kept = int((args[1][0] > threshold).sum())
        interpolate = mocker.patch("rfdetr.models.postprocess.F.interpolate", wraps=F.interpolate)

        results = PostProcess._postprocess_masks(*args, score_threshold=threshold)

        interpolated_rows = sum(c.args[0].shape[0] for c in interpolate.call_args_list)
        assert interpolated_rows == expected_kept, (
            f"interpolated {interpolated_rows} mask rows but only {expected_kept} survive the "
            "caller's threshold; masks below it must be dropped before the resize"
        )
        assert results[0]["masks"].shape[0] == expected_kept

    @pytest.mark.parametrize("upsample", [True, False])
    @pytest.mark.parametrize("threshold", [0.5, 1.0])
    def test_score_threshold_matches_filtering_after_upsampling(self, threshold, upsample):
        """Filtering before the resize must return exactly what filtering after it returns.

        The filter sits above the ``upsample_masks_to_image_size`` branch, so the native-resolution path has to drop the
        same rows as the resized one. A threshold of 1.0 keeps nothing and pins the shape and dtype of the empty result
        on both branches.
        """
        args = self._mask_case()

        filtered_early = PostProcess._postprocess_masks(*args, upsample, score_threshold=threshold)[0]
        full = PostProcess._postprocess_masks(*args, upsample)[0]
        keep = full["scores"] > threshold

        keys = ("scores", "labels", "boxes", "masks")
        torch.testing.assert_close(
            {key: filtered_early[key] for key in keys}, {key: full[key][keep] for key in keys}, rtol=0.0, atol=0.0
        )

    def test_score_threshold_filters_each_image_independently(self):
        """A batch keeps a different number of rows per image, not one count applied to all of them."""
        args = self._mask_case(batch=2)
        scores = args[1]
        threshold = 0.5

        results = PostProcess._postprocess_masks(*args, score_threshold=threshold)

        for i, result in enumerate(results):
            keep = scores[i] > threshold
            assert torch.equal(result["scores"], scores[i][keep])
            assert result["masks"].shape[0] == int(keep.sum())
        assert results[0]["masks"].shape[0] > results[1]["masks"].shape[0], (
            "the second image scores lower and must keep fewer masks; equal counts mean the "
            "threshold was applied batch-wide instead of per image"
        )

    def test_score_threshold_is_ignored_by_the_keypoint_head(self):
        """The keypoint head returns the same thing with and without the argument.

        ``predict()`` passes the threshold for every model, so a head that cannot use it has to ignore it rather than
        fail. The keypoint path rewrites scores after selection (uncertainty fusion), so filtering on the pre-fusion
        scores would not match the caller's own filter.
        """
        outputs = {
            "pred_logits": torch.randn(1, 4, 2),
            "pred_boxes": torch.rand(1, 4, 4),
            # (B, Q, num_keypoint_classes * max_num_keypoints, D) with D >= 7 so precision is emitted.
            "pred_keypoints": torch.randn(1, 4, 6, 7),
        }
        post_process = PostProcess(num_select=4, num_keypoints_per_class=[3, 3])
        target_sizes = torch.tensor([[128, 128]])

        baseline = post_process(outputs, target_sizes)[0]
        with_threshold = post_process(outputs, target_sizes, score_threshold=0.9)[0]

        torch.testing.assert_close(with_threshold, baseline, rtol=0.0, atol=0.0, equal_nan=True)


def _ranked_mask_outputs(kept_per_image: list[int], num_queries: int = 150) -> dict[str, torch.Tensor]:
    """Return CUDA segmentation outputs in which ``kept_per_image[i]`` queries of image ``i`` score above 0.5.

    One more query of each image scores exactly 0.5.

    Args:
        kept_per_image: Number of queries scoring above 0.5 in each image.
        num_queries: Number of queries.

    Examples:
        >>> outputs = _ranked_mask_outputs([2])  # doctest: +SKIP
        >>> # needs a CUDA device
    """
    generator = torch.Generator().manual_seed(0)
    logits = -1.0 - torch.rand(len(kept_per_image), num_queries, 1, generator=generator)
    for image_logits, kept in zip(logits, kept_per_image):
        order = torch.randperm(num_queries, generator=generator)
        image_logits[order[:kept]] *= -1
        image_logits[order[kept]] = 0.0
    return {
        "pred_logits": logits.cuda(),
        "pred_boxes": torch.rand(len(kept_per_image), num_queries, 4, generator=generator).cuda(),
        "pred_masks": torch.randn(len(kept_per_image), num_queries, 12, 12, generator=generator).cuda(),
    }


def test_kept_mask_rows_do_not_use_the_default_device_of_the_process() -> None:
    """The kept rows are compared on their own device, whatever device the process creates tensors on by default."""
    scores, labels = torch.tensor([[0.9, 0.8, 0.1]]), torch.zeros(1, 3, dtype=torch.int64)
    queries, sizes = torch.tensor([[2, 0, 1]]), torch.tensor([[8, 8]])
    masks, boxes = torch.randn(1, 3, 4, 4), torch.rand(1, 3, 4)

    with torch.device("meta"):
        results = PostProcess._postprocess_cuda_masks_above_threshold(masks, scores, labels, boxes, queries, sizes, 0.5)

    assert results[0]["query_indices"].tolist() == [2, 0]
    assert results[0]["masks"].shape == (2, 1, 8, 8)


@pytest.mark.gpu
@_requires_cuda
class TestMasksAboveThresholdOnCuda:
    """With a threshold, CUDA masks are resized before the host knows how many are kept, with the same result."""

    @pytest.mark.parametrize("kept_per_image", [[0], [3], [8], [9], [140], [2, 0, 20]])
    @pytest.mark.parametrize("sizes_on", ["cpu", "cuda"])
    @pytest.mark.parametrize("upsample", [True, False])
    def test_matches_filtering_every_row(self, kept_per_image: list[int], sizes_on: str, upsample: bool) -> None:
        """Few, many or no kept masks, in images of different sizes, equal the rows filtered from the full result."""
        outputs = _ranked_mask_outputs(kept_per_image)
        target_sizes = torch.tensor([[40, 60], [31, 17], [64, 64]][: len(kept_per_image)], device=sizes_on)
        postprocess_masks = PostProcess(num_select=145, upsample_masks_to_image_size=upsample)

        results = postprocess_masks(outputs, target_sizes, score_threshold=0.5)

        full_results = postprocess_masks(outputs, target_sizes.cuda())
        assert [len(result["scores"]) for result in results] == kept_per_image
        for result, full in zip(results, full_results):
            keep = full["scores"] > 0.5
            for key, value in full.items():
                torch.testing.assert_close(result[key].cpu(), value[keep].cpu(), rtol=0.0, atol=0.0)

    @pytest.mark.parametrize(("dtype", "broken_queries"), [(torch.float64, 0), (torch.float32, 2)])
    def test_float64_and_nan_scores_match_filtering_every_row(self, dtype: torch.dtype, broken_queries: int) -> None:
        """Float64 scores keep every bit, and NaN scores, which sort first, do not shift the masks of the kept rows."""
        outputs = _ranked_mask_outputs([4])
        outputs["pred_logits"] = outputs["pred_logits"].to(dtype)
        below = (outputs["pred_logits"][0, :, 0] < 0).nonzero(as_tuple=True)[0]
        outputs["pred_logits"][0, below[:broken_queries]] = float("nan")
        target_sizes = torch.tensor([[40, 60]])
        postprocess_masks = PostProcess(num_select=145)

        result = postprocess_masks(outputs, target_sizes, score_threshold=0.5)[0]

        full = postprocess_masks(outputs, target_sizes)[0]
        keep = full["scores"] > 0.5
        assert len(result["scores"]) == 4
        for key, value in full.items():
            torch.testing.assert_close(result[key].cpu(), value[keep].cpu(), rtol=0.0, atol=0.0)

    @pytest.mark.parametrize("score_threshold", [0.0, 0.5])
    def test_no_selected_row_gives_empty_masks(self, score_threshold: float) -> None:
        """With ``num_select=0`` there is no mask to resize, and each image gets an empty one of its own size."""
        outputs = _ranked_mask_outputs([3])

        result = PostProcess(num_select=0)(outputs, torch.tensor([[40, 60]]), score_threshold=score_threshold)[0]

        assert (result["masks"].shape, result["masks"].dtype) == ((0, 1, 40, 60), torch.bool)

    def test_large_image_resizes_no_mask_it_does_not_keep(self, mocker: MockerFixture) -> None:
        """A 48 megapixel image, whose masks take 183 MiB each in float32, resizes only the one mask that is kept."""
        outputs = _ranked_mask_outputs([1])
        interpolate = mocker.spy(torch.nn.functional, "interpolate")

        result = PostProcess(num_select=100)(outputs, torch.tensor([[6000, 8000]]), score_threshold=0.5)[0]

        assert [call.args[0].shape[0] for call in interpolate.call_args_list] == [1]
        assert result["masks"].shape == (1, 1, 6000, 8000)

    @pytest.mark.parametrize("kept_per_image", [[3, 5], [20, 9]])
    def test_waits_for_the_device_once(self, kept_per_image: list[int]) -> None:
        """Two images with few or many masks each cost one wait: the copy of all their rows to the host."""
        outputs = _ranked_mask_outputs(kept_per_image)
        target_sizes = torch.tensor([[40, 60], [31, 17]])
        postprocess_masks = PostProcess(num_select=100)
        torch.cuda.set_sync_debug_mode("warn")
        try:
            with pytest.warns(UserWarning, match="synchronizing CUDA operation") as waits:
                postprocess_masks(outputs, target_sizes, score_threshold=0.5)
        finally:
            torch.cuda.set_sync_debug_mode("default")

        assert len(waits) == 1


class TestPostProcessBoxScoreThreshold:
    """The box-only path drops the rows a caller's threshold discards, without a full sort, on CPU."""

    @staticmethod
    def _box_outputs(
        batch: int = 2, num_queries: int = 30, num_classes: int = 7, seed: int = 0
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Return box-only model outputs whose logits hold repeated values, so stable tie order matters.

        Examples:
            >>> outputs, sizes = TestPostProcessBoxScoreThreshold._box_outputs(batch=1)
            >>> outputs["pred_logits"].shape, sizes.shape
            (torch.Size([1, 30, 7]), torch.Size([1, 2]))
        """
        generator = torch.Generator().manual_seed(seed)
        # Rounded to one decimal so many query/class pairs share a score.
        logits = (torch.randn(batch, num_queries, num_classes, generator=generator) * 2).round(decimals=1)
        boxes = torch.rand(batch, num_queries, 4, generator=generator)
        sizes = torch.tensor([[480, 640], [360, 500]][:batch] + [[100, 100]] * max(batch - 2, 0))
        return {"pred_logits": logits, "pred_boxes": boxes}, sizes

    @staticmethod
    def _filtered_full_path(
        post_process: PostProcess, outputs: dict[str, torch.Tensor], sizes: torch.Tensor, threshold: float
    ) -> list[dict[str, torch.Tensor]]:
        """Run the full-sort path, then keep the rows above ``threshold`` as ``predict()`` does.

        Examples:
            >>> outputs, sizes = TestPostProcessBoxScoreThreshold._box_outputs(batch=1)
            >>> rows = TestPostProcessBoxScoreThreshold._filtered_full_path(PostProcess(10), outputs, sizes, 1.0)
            >>> rows[0]["scores"].numel()
            0
        """
        results = []
        for result in post_process(outputs, sizes):
            keep = result["scores"] > threshold
            results.append({key: value[keep] for key, value in result.items()})
        return results

    @pytest.mark.parametrize("threshold", [0.0, 0.5, 0.9, 1.0])
    @pytest.mark.parametrize("num_select", [5, 300])
    def test_matches_full_sort_filtered_by_threshold(self, threshold, num_select):
        """Rows, their order and their values equal the full stable sort followed by the caller's filter.

        ``num_select=5`` makes more rows pass than the top-k keeps, so the full sort still decides which survive;
        ``num_select=300`` exceeds the 210 query/class pairs, so every passing row is kept.
        """
        post_process = PostProcess(num_select=num_select)
        outputs, sizes = self._box_outputs()

        expected = self._filtered_full_path(post_process, outputs, sizes, threshold)
        actual = post_process(outputs, sizes, score_threshold=threshold)

        torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)

    def test_each_image_keeps_its_own_rows(self):
        """A batch keeps a different number of rows per image, not one count padded across the batch."""
        post_process = PostProcess(num_select=300)
        outputs, sizes = self._box_outputs()
        outputs["pred_logits"][1] -= 3.0
        expected_counts = (outputs["pred_logits"].sigmoid() > 0.5).flatten(1).sum(dim=1).tolist()

        results = post_process(outputs, sizes, score_threshold=0.5)

        assert [len(result["scores"]) for result in results] == expected_counts
        assert expected_counts[0] > expected_counts[1]

    def test_does_not_sort_every_score_when_few_rows_pass(self, mocker):
        """With fewer passing rows than ``num_select``, only those rows are sorted, not every query/class pair."""
        post_process = PostProcess(num_select=300)
        outputs, sizes = self._box_outputs(batch=1, num_queries=300, num_classes=91)
        argsort = mocker.patch.object(postprocess.torch, "argsort", wraps=torch.argsort)

        result = post_process(outputs, sizes, score_threshold=0.999)[0]

        assert [call.args[0].shape[-1] for call in argsort.call_args_list] == [len(result["scores"])]
