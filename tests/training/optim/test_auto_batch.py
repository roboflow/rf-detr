# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for automatic batch sizing: the shadow-optimizer memory probe and ``resolve_auto_batch_config``."""

import contextlib
import warnings
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch
from pytest_mock import MockerFixture

from rfdetr.config import KeypointTrainConfig, RFDETRBaseConfig, RFDETRKeypointPreviewConfig, TrainConfig
from rfdetr.detr import RFDETR
from rfdetr.detr._training import _prepare_run_config
from rfdetr.models import build_criterion_from_config
from rfdetr.training import auto_batch, build_trainer
from rfdetr.training.auto_batch import AutoBatchResult
from rfdetr.utilities.tensors import NestedTensor
from tests._markers import _requires_cuda


class _TinyModule(torch.nn.Module):
    """A module with one trainable parameter, standing in for both model and criterion in mocked probe searches."""

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.ones(1))


class _WorkingDummyModel(torch.nn.Module):
    """A minimal model whose output is differentiable w.r.t.

    its own parameter.     A full forward+backward+shadow-optimizer-step probe cycle can therefore run without a real
    RF-DETR model.
    """

    def __init__(self) -> None:
        super().__init__()
        self.w = torch.nn.Parameter(torch.ones(3))

    def forward(self, samples, targets):
        """Return a prediction that scales with the number of targets."""
        return {"pred": self.w.sum() * len(targets)}


class _WorkingDummyCriterion(torch.nn.Module):
    """A criterion whose single weighted loss is the square of ``_WorkingDummyModel``'s prediction."""

    def __init__(self) -> None:
        super().__init__()
        self.weight_dict = {"loss_ce": 1.0}

    def forward(self, outputs, targets):
        """Return the squared prediction as the only loss."""
        return {"loss_ce": outputs["pred"] ** 2}


class _PartiallyUsedDummyModel(torch.nn.Module):
    """A model with two trainable parameters where only one participates in the forward pass.

    The other's ``.grad`` stays ``None`` after ``backward()`` -- the scenario ``warn_missing_grads`` exists to report.
    """

    def __init__(self) -> None:
        super().__init__()
        self.used = torch.nn.Parameter(torch.ones(3))
        self.unused = torch.nn.Parameter(torch.ones(2))

    def forward(self, samples, targets):
        """Return a prediction that only depends on ``used``."""
        return {"pred": self.used.sum() * len(targets)}


class _KeypointOutputsModel(torch.nn.Module):
    """Return keypoint outputs from its own parameters, so a probe step reaches the real keypoint matcher and loss.

    Examples:
        >>> model = _KeypointOutputsModel(num_logits=2, num_queries=26, total_keypoints=17)
        >>> samples = NestedTensor(torch.zeros(2, 3, 8, 8), torch.zeros(2, 8, 8, dtype=torch.bool))
        >>> {name: tuple(value.shape) for name, value in model(samples, []).items()}
        {'pred_logits': (2, 26, 2), 'pred_boxes': (2, 26, 4), 'pred_keypoints': (2, 26, 17, 8)}
    """

    def __init__(self, num_logits: int, num_queries: int, total_keypoints: int) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(0)
        self.logits = torch.nn.Parameter(torch.zeros(num_queries, num_logits))
        self.boxes = torch.nn.Parameter(torch.randn(num_queries, 4, generator=generator))
        # Eight values per keypoint, as the keypoint head outputs them; small, so the Gaussian NLL stays finite.
        self.keypoints = torch.nn.Parameter(0.1 * torch.randn(num_queries, total_keypoints, 8, generator=generator))

    def forward(self, samples: NestedTensor, targets: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        """Expand the per-query outputs over the batch in ``samples``."""
        batch_size = samples.tensors.shape[0]
        return {
            "pred_logits": self.logits.expand(batch_size, -1, -1),
            "pred_boxes": self.boxes.sigmoid().expand(batch_size, -1, -1),
            "pred_keypoints": self.keypoints.expand(batch_size, -1, -1, -1),
        }


class _CpuAsCuda(str):
    """A ``str`` subclass equal to ``"cpu"`` whose ``.type`` reports ``"cuda"``.

    ``probe_max_micro_batch`` hard-requires ``device.type == "cuda"`` before it will run at all, but every
    downstream tensor factory call (``torch.randn(..., device=...)`` and friends) accepts any string that names a
    real device -- so this lets a CPU-only test satisfy the guard while every actual tensor op still runs on CPU,
    driving the real search loop without a GPU.

    Examples:
        >>> device = _CpuAsCuda("cpu")
        >>> device.type
        'cuda'
        >>> torch.zeros(1, device=device).device.type
        'cpu'
    """

    @property
    def type(self) -> str:
        """Report ``"cuda"`` regardless of the underlying device string."""
        return "cuda"


class _OomOnStep:
    """A shadow optimizer whose ``step()`` raises a CUDA out-of-memory error."""

    def step(self) -> None:
        """Raise the error CUDA raises when the optimizer state does not fit."""
        raise RuntimeError("CUDA out of memory.")


class _PlacementRecordingModel(torch.nn.Module):
    """A one-parameter model whose ``to()`` records the target device instead of moving there.

    Lets a CPU-only test check which GPU a caller places the model on, ``cuda:1`` included, and whether it is put back.

    Examples:
        >>> model = _PlacementRecordingModel()
        >>> model.to(torch.device("cuda", 1)) is model, model.placements
        (True, [device(type='cuda', index=1)])
    """

    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.placements: list[torch.device] = []

    def to(  # type: ignore[override]
        self, device: torch.device | str, *args: Any, **kwargs: Any
    ) -> "_PlacementRecordingModel":
        """Record ``device`` and stay on the CPU."""
        self.placements.append(torch.device(device))
        return self


def _model_context(device: torch.device | None = None) -> SimpleNamespace:
    """Return a model context on a CUDA device (``cuda`` by default) wrapping a mock model.

    Examples:
        >>> _model_context().device.type, _model_context(torch.device("cuda", 1)).device.index
        ('cuda', 1)
    """
    return SimpleNamespace(device=device or torch.device("cuda"), model=MagicMock())


def _model_config(**overrides: Any) -> SimpleNamespace:
    """Return a model config namespace (64px, 5 classes, segmentation head, no AMP) with ``overrides`` applied.

    Examples:
        >>> config = _model_config(amp=True)
        >>> config.resolution, config.amp, config.segmentation_head
        (64, True, True)
    """
    return SimpleNamespace(**{"resolution": 64, "num_classes": 5, "amp": False, "segmentation_head": True} | overrides)


def _train_config(**overrides: Any) -> SimpleNamespace:
    """Return an automatic-batch train config namespace (target 16, no AMP dtype) with ``overrides`` applied.

    Examples:
        >>> config = _train_config(auto_batch_target_effective=17)
        >>> config.batch_size, config.auto_batch_target_effective, config.amp_dtype
        ('auto', 17, None)
    """
    defaults = {
        "amp_dtype": None,
        "batch_size": "auto",
        "auto_batch_target_effective": 16,
        "lr": 1e-4,
        "weight_decay": 1e-4,
    }
    return SimpleNamespace(**defaults | overrides)


#: A CUDA host with a pre-Ampere T4 at index 0 and an A100 at index 1.
_T4_AT_0_A100_AT_1 = {0: (7, 5), 1: (8, 0)}


def _capability_lookup(capabilities: dict[int, tuple[int, int]]) -> Callable[..., tuple[int, int]]:
    """Return a ``torch.cuda.get_device_capability`` stand-in reading ``capabilities``; ``None`` is the current device.

    Examples:
        >>> lookup = _capability_lookup({0: (7, 5), 1: (8, 0)})
        >>> lookup(), lookup(torch.device("cuda", 1)), lookup(0)
        ((7, 5), (8, 0), (7, 5))
    """

    def device_capability(device: torch.device | int | None = None) -> tuple[int, int]:
        """Return the mocked compute capability of ``device``; ``None`` is the current device, cuda:0."""
        index = device.index if isinstance(device, torch.device) else device
        return capabilities[0 if index is None else index]

    return device_capability


def _probe_max_kwargs(model: torch.nn.Module, criterion: torch.nn.Module, **overrides: Any) -> dict[str, Any]:
    """Return ``probe_max_micro_batch`` keyword arguments for a 64px, 5-class, non-AMP probe on ``cuda``.

    Examples:
        >>> kwargs = _probe_max_kwargs(None, None, resolution=8)
        >>> kwargs["resolution"], kwargs["num_classes"], kwargs["device"].type
        (8, 5, 'cuda')
    """
    kwargs = {
        "model": model,
        "criterion": criterion,
        "resolution": 64,
        "device": torch.device("cuda"),
        "num_classes": 5,
        "amp": False,
    }
    return kwargs | overrides


def _probe_step_kwargs(
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    *,
    shadow_lr: float = 1e-2,
    shadow_weight_decay: float = 0.0,
    **overrides: Any,
) -> dict[str, Any]:
    """Return ``_probe_step`` keyword arguments for one 64px CPU sample, with a fresh shadow optimizer for ``model``.

    Examples:
        >>> kwargs = _probe_step_kwargs(_WorkingDummyModel(), _WorkingDummyCriterion(), micro_batch_size=2)
        >>> kwargs["micro_batch_size"], len(kwargs["shadow_params"]), kwargs["device"].type
        (2, 1, 'cpu')
    """
    trainable_params = list(model.parameters())
    shadow_optimizer, shadow_params = auto_batch._build_shadow_optimizer(
        trainable_params, lr=shadow_lr, weight_decay=shadow_weight_decay
    )
    kwargs = {
        "model": model,
        "criterion": criterion,
        "micro_batch_size": 1,
        "resolution": 64,
        "device": torch.device("cpu"),
        "num_classes": 5,
        "amp": False,
        "trainable_params": trainable_params,
        "shadow_optimizer": shadow_optimizer,
        "shadow_params": shadow_params,
    }
    return kwargs | overrides


def _keypoint_criterion_and_model(
    tmp_path: Path, num_keypoints_per_class: list[int], num_classes: int
) -> tuple[torch.nn.Module, torch.nn.Module]:
    """Return the real keypoint criterion for a schema and a model whose outputs that criterion can score.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     criterion, model = _keypoint_criterion_and_model(Path(tmp), [0, 17], 1)
        >>> list(criterion.num_keypoints_per_class), model.keypoints.shape[1]
        ([0, 17], 34)
    """
    model_config = RFDETRKeypointPreviewConfig(
        num_classes=num_classes,
        num_keypoints_per_class=num_keypoints_per_class,
        pretrain_weights=None,
        device="cpu",
    )
    train_config = KeypointTrainConfig(dataset_dir=str(tmp_path), output_dir=str(tmp_path), tensorboard=False)
    criterion, _ = build_criterion_from_config(model_config, train_config)
    model = _KeypointOutputsModel(
        num_logits=num_classes + 1,
        num_queries=2 * criterion.group_detr,
        total_keypoints=len(num_keypoints_per_class) * max(num_keypoints_per_class),
    )
    return criterion, model


@pytest.fixture
def mock_empty_cache(mocker: MockerFixture) -> MagicMock:
    """Patch ``torch.cuda.empty_cache`` so probe searches run on hosts without CUDA.

    Examples:
        >>> mock_empty_cache(mocker)  # doctest: +SKIP
        # Needs pytest's mocker fixture; cannot run standalone.
    """
    return mocker.patch("rfdetr.training.auto_batch.torch.cuda.empty_cache")


@pytest.fixture
def synthetic_batch(mocker: MockerFixture) -> MagicMock:
    """Patch ``_make_synthetic_batch`` to return one empty target, keeping batch construction out of the probe step.

    Examples:
        >>> synthetic_batch(mocker)  # doctest: +SKIP
        # Needs pytest's mocker fixture; cannot run standalone.
    """
    return mocker.patch("rfdetr.training.auto_batch._make_synthetic_batch", return_value=(MagicMock(), [{}]))


@pytest.fixture
def mock_probe(mocker: MockerFixture) -> MagicMock:
    """Patch the CUDA, criterion and device-name boundaries of ``resolve_auto_batch_config``; return the mocked probe.

    The probe reports a safe micro batch of 5; tests set ``return_value`` when they need another.

    Examples:
        >>> mock_probe(mocker)  # doctest: +SKIP
        # Needs pytest's mocker fixture; cannot run standalone.
    """
    criterion = MagicMock()
    criterion.to.return_value = criterion
    mocker.patch("rfdetr.training.auto_batch.torch.cuda.is_available", return_value=True)
    mocker.patch("rfdetr.training.auto_batch.build_criterion_from_config", return_value=(criterion, None))
    mocker.patch("rfdetr.training.auto_batch.torch.cuda.get_device_name", return_value="Fake GPU")
    return mocker.patch("rfdetr.training.auto_batch.probe_max_micro_batch", return_value=5)


def test_recommend_grad_accum_steps_rounds_up():
    """Gradient accumulation steps round up so the effective batch reaches the target."""
    assert auto_batch.recommend_grad_accum_steps(3, 16) == 6


class TestAutoBatchProbeDevice:
    """``_auto_batch_probe_device`` names the GPU the process trains on, which the probe has to measure."""

    @pytest.mark.parametrize(
        ("accelerator", "devices", "local_rank", "expected_index"),
        [
            ("auto", 1, None, 0),
            ("gpu", [1], None, 1),
            ("auto", "1,", None, 1),
            ("auto", 2, "1", 1),
            ("cuda", "0,2", "1", 2),
            ("auto", 1, "1", 0),
        ],
    )
    @patch("rfdetr.training.auto_batch.torch.cuda.current_device", return_value=0)
    @patch("torch.cuda.device_count", return_value=3)
    @patch("rfdetr.training.auto_batch.torch.cuda.is_available", return_value=True)
    def test_reads_the_devices_entry_at_the_local_rank(
        self,
        _mock_is_available: MagicMock,
        _mock_device_count: MagicMock,
        _mock_current_device: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
        accelerator: str,
        devices: int | str | list[int],
        local_rank: str | None,
        expected_index: int,
    ) -> None:
        """Lightning trains each process on the ``devices`` entry at its local rank, so the probe reads that entry.

        ``[1]`` is what ``RFDETR.train(device="cuda:1")`` forwards, and local rank 1 of ``devices=2`` is the second
        process of a DDP run. A local rank past the selected GPUs falls back to the current device, as before; the
        trainer then rejects that ``devices`` value itself.
        """
        monkeypatch.delenv("SLURM_LOCALID", raising=False)
        if local_rank is None:
            monkeypatch.delenv("LOCAL_RANK", raising=False)
        else:
            monkeypatch.setenv("LOCAL_RANK", local_rank)

        assert auto_batch._auto_batch_probe_device(accelerator, devices) == torch.device("cuda", expected_index)

    @patch("torch.cuda.device_count", return_value=1)
    @patch("pytorch_lightning.accelerators.XLAAccelerator.is_available", return_value=True)
    @patch("torch.cuda.is_available", return_value=True)
    def test_refuses_auto_when_xla_is_available(
        self, _mock_cuda: MagicMock, _mock_xla: MagicMock, _mock_device_count: MagicMock
    ) -> None:
        """Auto selection prioritizes XLA over CUDA and must not probe a different accelerator."""
        with pytest.raises(RuntimeError, match="requires a CUDA device"):
            auto_batch._auto_batch_probe_device("auto", 1)

    @pytest.mark.parametrize(("accelerator", "cuda_available"), [("cpu", True), ("mps", True), ("auto", False)])
    def test_refuses_a_run_that_does_not_train_on_cuda(
        self, mocker: MockerFixture, accelerator: str, cuda_available: bool
    ) -> None:
        """``train(device="cpu", batch_size="auto")`` on a CUDA host must not size a CPU run from a GPU's memory."""
        mocker.patch("rfdetr.training.auto_batch.torch.cuda.is_available", return_value=cuda_available)

        with pytest.raises(RuntimeError, match="requires a CUDA device"):
            auto_batch._auto_batch_probe_device(accelerator, 1)


@pytest.mark.usefixtures("mock_empty_cache")
class TestProbeMaxMicroBatch:
    """``probe_max_micro_batch`` finds the largest micro batch that fits and leaves the caller's modules untouched."""

    @pytest.mark.parametrize(
        ("threshold", "search_kwargs"),
        [
            pytest.param(7, {"max_micro_batch": 32}, id="threshold-7-capped-at-32"),
            pytest.param(4, {}, id="threshold-4-default-cap"),
        ],
    )
    def test_warms_up_then_searches_exponentially_and_by_bisection(
        self, mocker: MockerFixture, threshold: int, search_kwargs: dict[str, int]
    ):
        """The probe returns the largest micro batch the step probe reports as safe, after the batch-1 warm-up.

        Once batch=1 survives both the state-allocating call and the state-resident re-probe, the exponential search
        starts from candidate=2 -- it does not re-probe 1 a third time, and does not skip larger candidates under the
        now-resident state.
        """
        probe = mocker.patch(
            "rfdetr.training.auto_batch._probe_step", side_effect=lambda *args, **kwargs: args[2] <= threshold
        )

        safe = auto_batch.probe_max_micro_batch(
            **_probe_max_kwargs(_TinyModule(), _TinyModule(), safety_margin=1.0, **search_kwargs)
        )

        calls = [call.args[2] for call in probe.call_args_list]
        assert safe == threshold
        assert calls[:2] == [1, 1]
        assert calls.count(1) == 2

    @patch("rfdetr.training.auto_batch._probe_step", return_value=False)
    def test_raises_if_one_is_not_safe(self, _mock_probe_step: MagicMock):
        """The probe raises when even micro_batch_size=1 does not fit."""
        with pytest.raises(RuntimeError, match="micro_batch_size=1"):
            auto_batch.probe_max_micro_batch(**_probe_max_kwargs(_TinyModule(), _TinyModule()))

    @patch("rfdetr.training.auto_batch._probe_step", side_effect=[True, False])
    def test_reprobes_batch_one_with_state_resident(self, probe: MagicMock):
        """A lone success at batch 1 is re-probed once optimizer state is resident, and failing that fails loudly.

        shadow_optimizer.step() allocates AdamW's exp_avg/exp_avg_sq state lazily on its first-ever call, so a lone
        success at micro_batch_size=1 only proves the batch fits *before* that state exists -- not once it's resident,
        which is what every real training step from the second one onward looks like. Returning a "safe" batch size
        never validated under steady-state memory would be silently wrong.
        """
        # First-ever call (state not yet resident) succeeds; the re-probe (state resident) fails.
        with pytest.raises(RuntimeError, match="optimizer state is resident"):
            auto_batch.probe_max_micro_batch(**_probe_max_kwargs(_TinyModule(), _TinyModule()))

        assert [call.args[2] for call in probe.call_args_list] == [1, 1]

    def test_raises_before_building_shadow_optimizer_when_no_trainable_params(self):
        """A fully-frozen model fails fast with a dedicated RuntimeError and still restores eval mode.

        The real (unmocked) guard fires before ``_build_shadow_optimizer``'s ``torch.optim.AdamW([])`` call is reached.
        """
        model = _TinyModule()
        model.w.requires_grad_(False)
        criterion = _TinyModule()
        model.eval()
        criterion.eval()

        with pytest.raises(RuntimeError) as exc_info:
            auto_batch.probe_max_micro_batch(**_probe_max_kwargs(model, criterion))

        assert "requires at least one trainable parameter;" in str(exc_info.value)
        assert "requires_grad=False." in str(exc_info.value)
        assert model.training is False
        assert criterion.training is False

    def test_restores_train_mode_when_shadow_optimizer_build_fails(self, mocker: MockerFixture):
        """A failing ``_build_shadow_optimizer`` (e.g. OOM on a very large model) still restores eval mode.

        A probe that flips the caller's eval-mode model to train mode and then crashes without restoring it would leave
        the model silently in the wrong mode for whatever runs next.
        """
        model = _TinyModule()
        criterion = _TinyModule()
        model.eval()
        criterion.eval()
        mocker.patch("rfdetr.training.auto_batch._build_shadow_optimizer", side_effect=RuntimeError("boom"))

        with pytest.raises(RuntimeError, match="boom"):
            auto_batch.probe_max_micro_batch(**_probe_max_kwargs(model, criterion))

        assert model.training is False
        assert criterion.training is False

    @patch("rfdetr.training.auto_batch._probe_step", wraps=auto_batch._probe_step)
    def test_drives_real_search_loop_end_to_end(self, spy_probe_step: MagicMock):
        """A CPU-only run of the unmocked search loop drives every candidate through the real probe step.

        Real _probe_step and _build_shadow_optimizer calls (not mocked stand-ins) must drive at least two candidate
        batch sizes past the warm-up re-probe and produce the safe batch size the exponential/bisection math predicts.
        """
        kwargs = _probe_max_kwargs(
            _WorkingDummyModel(),
            _WorkingDummyCriterion(),
            resolution=8,
            device=_CpuAsCuda("cpu"),
            safety_margin=1.0,
            max_micro_batch=4,
        )

        safe = auto_batch.probe_max_micro_batch(**kwargs)

        assert safe == 4
        # 1 (warm-up), 1 (state-resident re-probe), 2, 4 -- four real candidates, driven by the real loop.
        assert [call.args[2] for call in spy_probe_step.call_args_list] == [1, 1, 2, 4]

    @patch("rfdetr.training.auto_batch._build_shadow_optimizer", wraps=auto_batch._build_shadow_optimizer)
    def test_builds_shadow_optimizer_exactly_once(self, spy_build_shadow_optimizer: MagicMock):
        """The shadow optimizer is built once for the whole search, not once per candidate batch size.

        _build_shadow_optimizer allocates one extra copy of the trainable parameters and (via the first real step())
        AdamW's exp_avg/exp_avg_sq state; rebuilding it per candidate would pay both costs on every iteration.
        """
        kwargs = _probe_max_kwargs(
            _WorkingDummyModel(),
            _WorkingDummyCriterion(),
            resolution=8,
            device=_CpuAsCuda("cpu"),
            safety_margin=1.0,
            max_micro_batch=4,
        )

        safe = auto_batch.probe_max_micro_batch(**kwargs)

        assert safe == 4
        assert spy_build_shadow_optimizer.call_count == 1


class TestProbeStep:
    """``_probe_step`` runs one forward/backward/shadow-step cycle and validates its inputs."""

    def test_uses_local_box_normalizer_for_synthetic_probe(self) -> None:
        """A rank-local probe does not invoke distributed loss normalization."""

        class LocalCriterion(_WorkingDummyCriterion):
            supports_loss_normalizer_override = True
            group_detr = 2
            sum_group_losses = False

            def forward(self, outputs, targets, num_boxes=None):
                assert num_boxes == 12
                return super().forward(outputs, targets)

        kwargs = _probe_step_kwargs(_WorkingDummyModel(), LocalCriterion(), micro_batch_size=2, max_targets_per_image=3)
        assert auto_batch._probe_step(**kwargs) is True

    @pytest.mark.parametrize(
        "forward_size",
        [pytest.param((16, 24), id="downsample"), pytest.param((48, 64), id="upsample")],
    )
    def test_resized_probe_preserves_collated_instance_masks(self, forward_size: tuple[int, int]) -> None:
        """Aspect-preserving probe resizes images and padding masks while keeping the instance mask canvas."""
        canvas = (32, 48)

        class ResizedModel(_WorkingDummyModel):
            """Check the batch that the actual probe forwards to the model."""

            def forward(self, samples, targets):
                """Require resized samples and the unresized instance masks."""
                assert samples.tensors.shape == (1, 3, *forward_size)
                assert samples.mask.shape == (1, *forward_size)
                assert not samples.mask.any()
                assert targets[0]["masks"].shape == (3, *canvas)
                return super().forward(samples, targets)

        kwargs = _probe_step_kwargs(
            ResizedModel(),
            _WorkingDummyCriterion(),
            resolution=forward_size,
            collated_resolution=canvas,
            segmentation_head=True,
            max_targets_per_image=3,
        )
        assert auto_batch._probe_step(**kwargs)

    def test_raises_when_loss_keys_do_not_overlap_weight_keys(self, synthetic_batch: MagicMock):
        """_probe_step must fail fast when weighted loss would be empty."""

        class _DummyCriterion(torch.nn.Module):
            """A criterion whose loss key is absent from its weight dict."""

            def __init__(self) -> None:
                super().__init__()
                self.weight_dict = {"loss_bbox": 1.0}

            def forward(self, outputs, targets):
                """Return a loss under a key ``weight_dict`` does not weight."""
                return {"loss_ce": torch.tensor(1.0)}

        class _DummyModel(torch.nn.Module):
            """A model with one trainable parameter and an empty output."""

            def __init__(self) -> None:
                super().__init__()
                self.w = torch.nn.Parameter(torch.ones(1))

            def forward(self, samples, targets):
                """Return no outputs."""
                return {}

        synthetic_batch.return_value = (MagicMock(), [])
        kwargs = _probe_step_kwargs(_DummyModel(), _DummyCriterion(), shadow_lr=1e-4, shadow_weight_decay=1e-4)

        with pytest.raises(RuntimeError, match="no overlap between criterion loss_dict and weight_dict keys"):
            auto_batch._probe_step(**kwargs)

    def test_rejects_trainable_params_shadow_args_passed_positionally(self):
        """trainable_params/shadow_optimizer/shadow_params (and every parameter after them) are keyword-only.

        A caller still passing them positionally must get a TypeError, not have them silently bound to the wrong
        parameter.
        """
        model = _TinyModule()
        criterion = _TinyModule()

        with pytest.raises(TypeError):
            auto_batch._probe_step(model, criterion, 1, 64, torch.device("cpu"), 5, False, [], None, [])

    @patch("rfdetr.training.auto_batch.logger.warning")
    def test_warns_once_with_missing_grad_count_when_armed(self, mock_warning: MagicMock, synthetic_batch: MagicMock):
        """warn_missing_grads=True must report exactly the trainable params the synthetic forward pass never reached.

        Here 1 of 2: AdamW only allocates state for params that carry a gradient, so an unreported miss would silently
        under-count the probe's optimizer-state memory estimate.
        """
        kwargs = _probe_step_kwargs(_PartiallyUsedDummyModel(), _WorkingDummyCriterion(), warn_missing_grads=True)

        ok = auto_batch._probe_step(**kwargs)

        assert ok is True
        mock_warning.assert_called_once()
        assert mock_warning.call_args.args[1:] == (1, 2)


class TestProbeStepShadowOptimizer:
    """_probe_step's shadow-optimizer step allocates real AdamW state without writing to the real model's parameters.

    The state memory is what training's first real optimizer.step() will need, and the real model may already hold a
    loaded pretrained checkpoint that the probe must not touch.
    """

    @pytest.fixture
    def probed(
        self, synthetic_batch: MagicMock
    ) -> tuple[_WorkingDummyModel, torch.optim.Optimizer, list[torch.Tensor]]:
        """Run one real forward+backward+shadow-optimizer-step probe cycle on ``_WorkingDummyModel``.

        Only ``_make_synthetic_batch`` is patched (batch construction, not the mechanic under test); the probe step
        itself must succeed before the post-step state is handed to the test.

        Returns:
            The model, the shadow optimizer, and its shadow parameters, all post-step.

        Examples:
            >>> probed(synthetic_batch)  # doctest: +SKIP
            # Needs pytest's mocker-backed synthetic_batch fixture; cannot run standalone.
        """
        model = _WorkingDummyModel()
        kwargs = _probe_step_kwargs(model, _WorkingDummyCriterion())
        assert auto_batch._probe_step(**kwargs) is True
        return model, kwargs["shadow_optimizer"], kwargs["shadow_params"]

    def test_does_not_mutate_real_model_parameters(self, probed):
        """The shadow optimizer step must update the shadow tensors, not the real model.

        A probe that corrupted a loaded pretrained checkpoint's weights before training even started would be far worse
        than the memory-underestimation bug it fixes.
        """
        model, _, _ = probed

        assert torch.equal(model.w.detach(), torch.ones(3)), "the real model parameter must be unchanged"

    def test_populates_shadow_optimizer_state(self, probed):
        """AdamW allocates exp_avg/exp_avg_sq lazily on the first step(); the shadow step must trigger that allocation.

        Pins that the step is not a no-op, e.g. from a grad-aliasing bug that left shadow_params.grad as None, which
        AdamW silently skips.
        """
        _, shadow_optimizer, shadow_params = probed

        assert len(shadow_optimizer.state) == len(shadow_params) > 0
        for shadow_p in shadow_params:
            state = shadow_optimizer.state[shadow_p]
            assert "exp_avg" in state
            assert "exp_avg_sq" in state
            assert state["exp_avg"].shape == shadow_p.shape

    def test_state_reused_not_reallocated_across_iterations(self, probed):
        """A second probe iteration reuses the already-allocated exp_avg/exp_avg_sq tensors instead of allocating anew.

        Otherwise every probe iteration (the next candidate batch size in the same search) would pay the allocation cost
        this fix exists to move to the first iteration only.
        """
        model, shadow_optimizer, shadow_params = probed
        exp_avg_id_before = id(shadow_optimizer.state[shadow_params[0]]["exp_avg"])
        kwargs = _probe_step_kwargs(
            model,
            _WorkingDummyCriterion(),
            micro_batch_size=2,
            shadow_optimizer=shadow_optimizer,
            shadow_params=shadow_params,
        )

        auto_batch._probe_step(**kwargs)

        assert id(shadow_optimizer.state[shadow_params[0]]["exp_avg"]) == exp_avg_id_before

    def test_grad_cleared_after_step(self, probed):
        """shadow_p.grad must not outlive the shadow_optimizer.step() that consumes it.

        Leaving the alias set keeps this iteration's real-gradient tensor resident (via shadow_p.grad, its only
        remaining reference once model.zero_grad() clears real_p.grad) through the next iteration's backward() -- two
        gradient buffers alive at once instead of one.
        """
        _, _, shadow_params = probed

        for shadow_p in shadow_params:
            assert shadow_p.grad is None

    @pytest.mark.usefixtures("synthetic_batch")
    def test_grad_cleared_when_step_itself_ooms(self):
        """A CUDA OOM raised by shadow_optimizer.step() itself (not by forward/backward) must still clear shadow_p.grad.

        Otherwise the alias is the only remaining reference keeping that iteration's real gradient tensor alive,
        unreachable by torch.cuda.empty_cache(), for the rest of the search.
        """
        kwargs = _probe_step_kwargs(_WorkingDummyModel(), _WorkingDummyCriterion(), shadow_optimizer=_OomOnStep())

        ok = auto_batch._probe_step(**kwargs)

        assert ok is False
        for shadow_p in kwargs["shadow_params"]:
            assert shadow_p.grad is None


class TestProbeStepKeypointTargets:
    """A keypoint model's probe step must give the keypoint matcher and loss real keypoint targets.

    The docs' keypoint quick start trains with ``batch_size="auto"``, and its probe step used to stop with ``KeyError:
    'keypoints'`` because the synthetic targets only carried boxes and labels.
    """

    @pytest.mark.parametrize(
        ("num_keypoints_per_class", "num_classes"),
        [
            pytest.param([17], 1, id="person"),
            pytest.param([0, 17], 1, id="background_first_person"),
            pytest.param([17, 4], 2, id="two_keypoint_classes"),
            pytest.param([4, 17], 2, id="largest_class_not_first"),
        ],
    )
    def test_keypoint_loss_scores_visible_keypoints(
        self, tmp_path: Path, num_keypoints_per_class: list[int], num_classes: int
    ) -> None:
        """The criterion receives padded, fully visible keypoints labelled with the first class of maximum size."""
        criterion, model = _keypoint_criterion_and_model(tmp_path, num_keypoints_per_class, num_classes)
        loss_dicts: list[dict[str, torch.Tensor]] = []
        criterion_targets: list[list[dict[str, torch.Tensor]]] = []
        criterion.register_forward_hook(lambda _module, _inputs, output: loss_dicts.append(output))
        criterion.register_forward_hook(lambda _module, inputs, _output: criterion_targets.append(inputs[1]))
        micro_batch_size, max_targets = 2, 3

        ok = auto_batch._probe_step(
            **_probe_step_kwargs(
                model,
                criterion,
                micro_batch_size=micro_batch_size,
                resolution=32,
                num_classes=num_classes,
                max_targets_per_image=max_targets,
            )
        )

        assert ok is True
        (losses,) = loss_dicts
        # Zero would mean every target was labelled with a class that has no keypoints, e.g. the background slot
        # of a ``[0, 17]`` schema, so the probe would not measure the keypoint loss a real person target costs.
        assert losses["loss_keypoints_l1"] > 0
        # The loss alone cannot tell the first class of maximum size from any other class that has keypoints, nor
        # visibility 2 from 1, so pin what the targets themselves carry.
        (targets,) = criterion_targets
        max_keypoints = max(num_keypoints_per_class)
        expected_label = num_keypoints_per_class.index(max_keypoints)
        assert len(targets) == micro_batch_size
        for target in targets:
            assert target["labels"].tolist() == [expected_label] * max_targets
            assert tuple(target["keypoints"].shape) == (max_targets, max_keypoints, 3)
            assert (target["keypoints"][..., 2] == 2).all()

    @pytest.mark.usefixtures("mock_empty_cache")
    def test_probe_max_micro_batch_searches_with_keypoint_criterion(self, tmp_path: Path) -> None:
        """The search ``batch_size="auto"`` runs probes every candidate with a keypoint criterion, not one step."""
        criterion, model = _keypoint_criterion_and_model(tmp_path, [0, 17], 1)

        safe = auto_batch.probe_max_micro_batch(
            **_probe_max_kwargs(
                model,
                criterion,
                resolution=32,
                num_classes=1,
                device=_CpuAsCuda("cpu"),
                max_targets_per_image=3,
                safety_margin=1.0,
                max_micro_batch=2,
            )
        )

        assert safe == 2


class TestBuildShadowOptimizer:
    """``_build_shadow_optimizer`` mirrors the real optimizer's configuration so the probe sees its memory footprint."""

    def test_forwards_optimizer_kwargs(self):
        """train_config.optimizer_kwargs (e.g. amsgrad=True) must reach the shadow AdamW, as configure_optimizers does.

        amsgrad adds a third max_exp_avg_sq state buffer per parameter (see torch.optim.AdamW). Without forwarding, the
        probe silently under-counts optimizer-state memory for any AdamW variant beyond the plain defaults, which is
        the dangerous direction: it can report a batch size that OOMs on the real optimizer.step().
        """
        params = [torch.nn.Parameter(torch.zeros(3))]
        optimizer, shadow_params = auto_batch._build_shadow_optimizer(
            params, lr=1e-3, weight_decay=0.0, optimizer_kwargs={"amsgrad": True}
        )
        shadow_params[0].grad = torch.ones_like(shadow_params[0])
        optimizer.step()

        assert "max_exp_avg_sq" in optimizer.state[shadow_params[0]]

    def test_optimizer_kwargs_lr_wins_without_duplicate_keyword_error(self):
        """optimizer_kwargs merge into the lr/weight_decay/fused defaults, so a caller's own lr wins instead of raising.

        A dotted-path config keeps its own lr inside optimizer_kwargs (see the docstring's merge-precedence note);
        splatting both would raise "got multiple values for keyword argument 'lr'".
        """
        params = [torch.nn.Parameter(torch.zeros(3))]

        optimizer, _ = auto_batch._build_shadow_optimizer(
            params, lr=1e-4, weight_decay=1e-4, optimizer_kwargs={"lr": 5e-2}
        )

        assert optimizer.param_groups[0]["lr"] == 5e-2

    @_requires_cuda
    def test_forwards_fused(self):
        """Fused reaches the shadow AdamW so its step-time temporary memory matches the real optimizer's.

        The real optimizer's fused vs. foreach/single-tensor choice is made in RFDETRModelModule._use_fused_optimizer.
        """
        params = [torch.nn.Parameter(torch.zeros(3, device="cuda"))]
        optimizer, _ = auto_batch._build_shadow_optimizer(params, lr=1e-3, weight_decay=0.0, fused=True)

        assert optimizer.defaults["fused"] is True


class TestSyntheticBatch:
    """``_make_synthetic_batch`` builds the probe batch at a side length or at ``(height, width)``."""

    @pytest.mark.parametrize(
        ("resolution", "expected"),
        [pytest.param(64, (64, 64), id="int"), pytest.param((64, 96), (64, 96), id="pair")],
    )
    def test_batch_follows_the_resolution(self, resolution: int | tuple[int, int], expected: tuple[int, int]) -> None:
        """Images, padding masks, instance masks and target sizes all take the resolution's height and width."""
        samples, targets = auto_batch._make_synthetic_batch(
            2, resolution, torch.device("cpu"), num_classes=3, segmentation_head=True, max_targets_per_image=4
        )

        assert samples.tensors.shape == (2, 3, *expected)
        assert samples.mask.shape == (2, *expected)
        assert targets[0]["masks"].shape == (4, *expected)
        assert targets[0]["size"].tolist() == list(expected)
        assert targets[0]["orig_size"].tolist() == list(expected)


class TestResolveAutoBatchConfig:
    """``resolve_auto_batch_config`` turns a probed safe micro batch into a batch size and accumulation steps."""

    @pytest.mark.parametrize(
        ("resolution", "multi_scale", "expected"),
        [
            pytest.param((64, 128), False, (64, 128), id="pair"),
            pytest.param((128, 256), True, (384, 768), id="pair-multi-scale"),
            pytest.param(128, True, 384, id="int-multi-scale"),
        ],
    )
    def test_probes_the_largest_training_resolution(
        self, mock_probe: MagicMock, resolution: int | tuple[int, int], multi_scale: bool, expected: Any
    ) -> None:
        """The probe runs at the model resolution, or at the largest multi-scale size when multi-scale is on."""
        model_config = _model_config(resolution=resolution, patch_size=16, num_windows=4)
        train_config = _train_config(multi_scale=multi_scale, expanded_scales=False)

        auto_batch.resolve_auto_batch_config(_model_context(), model_config, train_config)

        assert mock_probe.call_args.kwargs["resolution"] == expected

    @pytest.mark.parametrize(
        ("resolution", "patch_size", "num_windows", "multi_scale", "expected", "collated"),
        [
            pytest.param(512, 16, 2, "per-batch", 672, (1344, 1344), id="small-largest-scale"),
            pytest.param((1024, 2048), 16, 2, "off", (1344, 1344), None, id="fixed-short-side"),
            pytest.param((1080, 2160), 12, 3, "per-sample", (1368, 1368), None, id="nonstandard-block"),
            pytest.param((1024, 2048), 16, 2, "per-batch", (1184, 2368), (1344, 1344), id="larger-after-collation"),
        ],
    )
    def test_aspect_preserving_probe_covers_largest_batch(
        self,
        mock_probe: MagicMock,
        resolution: int | tuple[int, int],
        patch_size: int,
        num_windows: int,
        multi_scale: str,
        expected: int | tuple[int, int],
        collated: tuple[int, int] | None,
    ) -> None:
        """Mixed orientations pad to 1333 px on each axis, unless per-batch multi-scale resizes the batch to a scale."""
        model_config = _model_config(resolution=resolution, patch_size=patch_size, num_windows=num_windows)
        train_config = _train_config(square_resize_div_64=False, multi_scale=multi_scale, expanded_scales=True)

        auto_batch.resolve_auto_batch_config(_model_context(), model_config, train_config)

        assert mock_probe.call_args.kwargs["resolution"] == expected
        assert mock_probe.call_args.kwargs["collated_resolution"] == collated

    @patch("rfdetr.training.auto_batch.torch.cuda.is_available", return_value=False)
    def test_requires_cuda(self, _mock_is_available: MagicMock):
        """Auto batch resolution raises when CUDA is unavailable."""
        with pytest.raises(RuntimeError, match="requires a CUDA device"):
            auto_batch.resolve_auto_batch_config(_model_context(torch.device("cpu")), _model_config(), _train_config())

    def test_returns_expected_values(self, mock_probe: MagicMock):
        """Auto batch resolution returns the probed micro batch and the accumulation steps reaching the target."""
        result = auto_batch.resolve_auto_batch_config(_model_context(), _model_config(), _train_config())

        assert isinstance(result, AutoBatchResult)
        assert result.safe_micro_batch == 5
        assert result.recommended_grad_accum_steps == 4
        assert result.effective_batch_size == 20
        assert result.device_name == "Fake GPU"

    @pytest.mark.parametrize(
        ("devices", "num_nodes", "target", "safe_micro_batch", "expected_accum_steps", "expected_effective_batch"),
        [
            (2, 1, 16, 8, 1, 8),
            ("2", 1, 16, 8, 1, 8),
            ("auto", 1, 16, 8, 1, 8),
            ("-1", 1, 16, 8, 1, 8),
            ("0,1", 1, 16, 8, 1, 8),
            (2, 2, 16, 2, 2, 4),
            (2, 1, 17, 2, 5, 10),
        ],
    )
    @patch("rfdetr.training.auto_batch.torch.cuda.device_count", return_value=2)
    def test_scales_global_target_across_devices(
        self,
        _mock_device_count: MagicMock,
        mock_probe: MagicMock,
        devices: int | str,
        num_nodes: int,
        target: int,
        safe_micro_batch: int,
        expected_accum_steps: int,
        expected_effective_batch: int,
    ):
        """Distribute a global nominal target across PTL device specifications.

        Rows cover an explicit count, a numeric string, ``"auto"`` and ``"-1"`` (all CUDA devices, two here), a CSV
        device list, a multi-node run, and a target that does not divide evenly (rounded up).
        """
        mock_probe.return_value = safe_micro_batch
        train_config = _train_config(auto_batch_target_effective=target, devices=devices, num_nodes=num_nodes)

        result = auto_batch.resolve_auto_batch_config(_model_context(), _model_config(), train_config)

        assert result.recommended_grad_accum_steps == expected_accum_steps
        assert result.effective_batch_size == expected_effective_batch

    @pytest.mark.parametrize(("optimizer", "warned"), [("sgd", True), ("adamw", False)])
    @patch("rfdetr.training.auto_batch.logger.warning")
    def test_warns_only_when_optimizer_is_not_builtin_adamw(
        self, mock_warning: MagicMock, mock_probe: MagicMock, optimizer: str, warned: bool
    ):
        """The shadow optimizer models AdamW's state memory, so any other train_config.optimizer must be surfaced.

        A name other than the built-in "adamw" (e.g. "sgd", a pytorch-optimizer name, a custom callable/dotted path --
        all supported by configure_optimizers) makes that estimate unreliable and must not be silently assumed correct;
        the default and explicit "adamw" are exactly what the probe models, and a spurious warning on the common path
        would train users to ignore it.
        """
        auto_batch.resolve_auto_batch_config(_model_context(), _model_config(), _train_config(optimizer=optimizer))

        assert [call.args[1] for call in mock_warning.call_args_list] == ([optimizer] if warned else [])

    @pytest.mark.usefixtures("mock_probe")
    def test_probe_and_trainer_emit_one_legacy_amp_warning(self, tmp_path):
        """Automatic batch probing must defer the legacy AMP warning to trainer construction.

        Both stages resolve AMP from the same configs. The probe needs the resolved dtype for memory sizing, while the
        trainer is the user-facing construction point that owns the deprecation warning.
        """
        model_config = RFDETRBaseConfig(pretrain_weights=None, device="cpu", num_classes=5, amp=False)
        train_config = TrainConfig(
            dataset_dir=str(tmp_path / "dataset"),
            output_dir=str(tmp_path / "output"),
            batch_size="auto",
            num_workers=0,
            tensorboard=False,
        )

        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always", FutureWarning)
            auto_batch.resolve_auto_batch_config(_model_context(), model_config, train_config)
            build_trainer(train_config, model_config, accelerator="cpu")

        legacy_warnings = [
            warning
            for warning in caught_warnings
            if issubclass(warning.category, FutureWarning) and "ModelConfig.amp is deprecated" in str(warning.message)
        ]
        assert len(legacy_warnings) == 1

    @pytest.mark.parametrize(
        ("optimizer", "optimizer_kwargs", "expected_kwargs"),
        [
            pytest.param("adamw", {"amsgrad": True}, {"amsgrad": True}, id="builtin-adamw-forwarded"),
            pytest.param("torch.optim.AdamW", {"amsgrad": True}, {"amsgrad": True}, id="dotted-path-adamw-forwarded"),
            pytest.param("sgd", {"momentum": 0.9}, None, id="non-adamw-not-forwarded"),
        ],
    )
    @patch("rfdetr.training.auto_batch.logger.warning")
    def test_forwards_optimizer_kwargs_only_for_adamw(
        self, _mock_warning: MagicMock, mock_probe: MagicMock, optimizer, optimizer_kwargs, expected_kwargs
    ):
        """optimizer_kwargs reach the AdamW-shaped shadow optimizer for any AdamW spelling, but never for another
        optimizer.

        Forwarding another optimizer's kwargs (e.g. SGD momentum) into the AdamW-only shadow optimizer would raise a
        TypeError; that optimizer already gets the mismatched-optimizer warning instead of an exact estimate.
        """
        train_config = _train_config(optimizer=optimizer, optimizer_kwargs=optimizer_kwargs)

        auto_batch.resolve_auto_batch_config(_model_context(), _model_config(), train_config)

        assert mock_probe.call_args.kwargs["optimizer_kwargs"] == expected_kwargs

    @pytest.mark.parametrize(
        ("fused_optimizer", "amp_dtype", "expected_fused"),
        [
            (True, "auto", True),
            (True, "fp16", False),
            (False, "auto", False),
        ],
    )
    @patch("rfdetr.training.auto_batch.torch.cuda.get_device_capability", return_value=(8, 0))
    @patch("rfdetr.training.auto_batch.torch.cuda.is_bf16_supported", return_value=True)
    def test_fused_follows_real_optimizer_conditions(
        self,
        _mock_is_bf16_supported: MagicMock,
        _mock_get_device_capability: MagicMock,
        mock_probe: MagicMock,
        fused_optimizer,
        amp_dtype,
        expected_fused,
    ):
        """The shadow optimizer is fused only when the real run would be: bf16-mixed, builtin adamw,
        fused_optimizer=True.

        Mirrors RFDETRModelModule._use_fused_optimizer: fused AdamW is only safe under bf16-mixed (fp16 resolves to
        '16-mixed') and model_config.fused_optimizer=False is honored, so the probe's step-time memory matches the run.
        """
        model_config = _model_config(amp=True, fused_optimizer=fused_optimizer)
        train_config = _train_config(optimizer="adamw", amp_dtype=amp_dtype)

        auto_batch.resolve_auto_batch_config(_model_context(), model_config, train_config)

        assert mock_probe.call_args.kwargs["optimizer_fused"] is expected_fused

    @pytest.mark.parametrize(
        ("amp_dtype", "expected_dtype", "expected_fused"),
        [
            pytest.param("auto", torch.float16, False, id="auto-trains-fp16"),
            pytest.param("bf16", torch.bfloat16, True, id="explicit-bf16-is-kept"),
        ],
    )
    @patch("rfdetr.training.auto_batch.torch.cuda.get_device_capability", return_value=(7, 5))
    @patch(
        "rfdetr.training.auto_batch.torch.cuda.is_bf16_supported",
        side_effect=lambda including_emulation=True: including_emulation,
    )
    def test_probe_dtype_on_emulated_bf16_gpu(
        self,
        _mock_is_bf16_supported: MagicMock,
        _mock_get_device_capability: MagicMock,
        mock_probe: MagicMock,
        amp_dtype: str,
        expected_dtype: torch.dtype,
        expected_fused: bool,
    ) -> None:
        """On a GPU with only emulated bfloat16 (T4, V100) the probe measures memory in the dtype the run trains in.

        That is fp16 for amp_dtype='auto', and bf16 for an explicit amp_dtype='bf16', which is honoured there.
        ``torch.cuda.is_bf16_supported()`` counts emulation by default and returns True on such a GPU, so it is mocked
        with that real signature rather than a flat return value.
        """
        model_config = _model_config(amp=True, fused_optimizer=True)
        train_config = _train_config(optimizer="adamw", amp_dtype=amp_dtype)

        auto_batch.resolve_auto_batch_config(_model_context(), model_config, train_config)

        probed_dtype = mock_probe.call_args.kwargs["autocast_dtype"]
        assert probed_dtype is expected_dtype, (
            f"probe ran under {probed_dtype}; amp_dtype={amp_dtype!r} trains in {expected_dtype}"
        )
        fused = mock_probe.call_args.kwargs["optimizer_fused"]
        assert fused is expected_fused, (
            f"shadow optimizer fused={fused}, expected {expected_fused} for {expected_dtype}"
        )

    @pytest.mark.parametrize(
        ("capabilities", "config_devices", "devices", "expected_dtype"),
        [
            pytest.param({0: (8, 0), 1: (7, 5)}, 2, None, torch.float16, id="a100-and-t4-both-train"),
            pytest.param({0: (8, 0), 1: (7, 5)}, 1, [1], torch.float16, id="trains-on-the-t4-only"),
            pytest.param({0: (7, 5), 1: (8, 0)}, 1, [1], torch.bfloat16, id="trains-on-the-a100-only"),
        ],
    )
    def test_probe_dtype_follows_every_training_gpu(
        self,
        mocker: MockerFixture,
        mock_probe: MagicMock,
        capabilities: dict[int, tuple[int, int]],
        config_devices: int,
        devices: list[int] | None,
        expected_dtype: torch.dtype,
    ) -> None:
        """With amp_dtype='auto' the probe uses bf16 only when every GPU the run trains on has native bf16.

        That is as the trainer decides it, and not just the GPU the probe runs on. The probe model sits on cuda:0 in
        every case. The run trains on ``devices`` when given (what ``train(device="cuda:1")`` forwards) and on
        ``train_config.devices`` otherwise.
        """
        mocker.patch("rfdetr.training.auto_batch.torch.cuda.device_count", return_value=len(capabilities))
        mocker.patch(
            "rfdetr.training.auto_batch.torch.cuda.get_device_capability", side_effect=_capability_lookup(capabilities)
        )
        model_config = _model_config(amp=True, fused_optimizer=True)
        train_config = _train_config(optimizer="adamw", amp_dtype="auto", devices=config_devices)
        # devices=None means the caller did not pass it, so train_config.devices decides.
        device_kwargs = {} if devices is None else {"devices": devices}

        auto_batch.resolve_auto_batch_config(
            _model_context(torch.device("cuda", 0)), model_config, train_config, **device_kwargs
        )

        probed_dtype = mock_probe.call_args.kwargs["autocast_dtype"]
        assert probed_dtype is expected_dtype, f"probe ran under {probed_dtype}, the run trains in {expected_dtype}"
        fused = mock_probe.call_args.kwargs["optimizer_fused"]
        assert fused is (expected_dtype is torch.bfloat16), f"shadow optimizer fused={fused} for {expected_dtype}"

    @patch("rfdetr.training.auto_batch.torch.version.hip", None)
    @patch(
        "rfdetr.training.auto_batch.torch.cuda.get_device_capability",
        side_effect=_capability_lookup(_T4_AT_0_A100_AT_1),
    )
    @patch("rfdetr.training.auto_batch.torch.cuda.is_bf16_supported", return_value=False)
    @patch("rfdetr.training.auto_batch.torch.cuda.device_count", return_value=len(_T4_AT_0_A100_AT_1))
    def test_explicit_bf16_follows_the_training_gpu(
        self,
        _mock_device_count: MagicMock,
        _mock_is_bf16_supported: MagicMock,
        _mock_get_device_capability: MagicMock,
        mock_probe: MagicMock,
    ) -> None:
        """An explicit amp_dtype='bf16' probes in bf16 on the strength of the training GPU, not the probe's own device.

        The host has a pre-Ampere GPU at index 0 and an A100 at index 1, on a CUDA build without bfloat16 emulation — so
        ``torch.cuda.is_bf16_supported()``, which only ever reads the current device, says no. A run pinned to the A100
        with ``devices=[1]`` trains in bf16, so the probe has to measure memory in bf16 too.
        """
        model_config = _model_config(amp=True, fused_optimizer=True)
        train_config = _train_config(optimizer="adamw", amp_dtype="bf16", devices=1)

        auto_batch.resolve_auto_batch_config(
            _model_context(torch.device("cuda", 0)), model_config, train_config, devices=[1]
        )

        probed_dtype = mock_probe.call_args.kwargs["autocast_dtype"]
        assert probed_dtype is torch.bfloat16, f"probe ran under {probed_dtype}; the run trains on the A100 in bf16"

    @pytest.mark.parametrize(("pad_targets_to", "expected_probe_targets"), [(None, 100), (8, 8)])
    def test_probes_the_padded_target_count(
        self, mock_probe: MagicMock, pad_targets_to: int | None, expected_probe_targets: int
    ):
        """Fixed-size padding turns the per-image target count from a guess into a fact.

        The probe sizes the memory envelope by synthesizing ``max_targets_per_image`` targets per image. Without padding
        (``None``) that has to be a pessimistic ceiling (100 here), but with ``pad_targets_to`` set it is exactly what
        every image will carry -- so probing the ceiling instead would reject batch sizes that actually fit, and would
        understate the envelope for a pad size above the ceiling.
        """
        train_config = _train_config(auto_batch_max_targets_per_image=100, pad_targets_to=pad_targets_to)

        auto_batch.resolve_auto_batch_config(_model_context(), _model_config(segmentation_head=False), train_config)

        assert mock_probe.call_args.kwargs["max_targets_per_image"] == expected_probe_targets

    def test_probes_the_given_device(self, mock_probe: MagicMock) -> None:
        """An explicit ``probe_device`` wins over ``model_context.device``, which reads as the current GPU."""
        auto_batch.resolve_auto_batch_config(
            _model_context(), _model_config(), _train_config(), probe_device=torch.device("cuda", 1)
        )

        assert mock_probe.call_args.kwargs["device"] == torch.device("cuda", 1)


@pytest.mark.parametrize("device_index", [None, 1])
@patch("torch.cuda.current_device", return_value=0)
@patch("torch.cuda.device_count", return_value=2)
def test_train_auto_batch_probes_single_device(
    _mock_device_count: MagicMock,
    _mock_current_device: MagicMock,
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mock_probe: MagicMock,
    device_index: int | None,
) -> None:
    """Probe the selected single GPU with that device current, then restore the model's placement."""
    for var in ("SLURM_LOCALID", "LOCAL_RANK", "JSM_NAMESPACE_LOCAL_RANK", "OMPI_COMM_WORLD_LOCAL_RANK"):
        monkeypatch.delenv(var, raising=False)
    mocker.patch("rfdetr.detr._core.is_main_process", return_value=False)
    mocker.patch("rfdetr.detr._core._is_launcher_main_process", return_value=False)
    mocker.patch("rfdetr.training.build_trainer")
    mocker.patch("rfdetr.training.RFDETRDataModule")
    mocker.patch("rfdetr.training.RFDETRModelModule")
    selected: list[torch.device] = []

    @contextlib.contextmanager
    def select_device(device: torch.device) -> Iterator[None]:
        """Stand in for ``torch.cuda.device``: make ``device`` current for the block."""
        selected.append(torch.device(device))
        try:
            yield
        finally:
            selected.pop()

    mocker.patch("torch.cuda.device", side_effect=select_device)
    model = _PlacementRecordingModel()
    probed: list[tuple[torch.device, torch.device, torch.device | None]] = []

    def record_probe(**kwargs: Any) -> int:
        """Record the probed device, the model's last placement and the current device; report a safe batch of 4."""
        probed.append((kwargs["device"], model.placements[-1], selected[-1] if selected else None))
        return 4

    mock_probe.side_effect = record_probe
    # Real config objects: RFDETR.train() rebuilds self.model.args via _namespace_from_configs after trainer.fit().
    train_config = TrainConfig(
        dataset_dir=None,
        output_dir=str(tmp_path / "out"),
        batch_size="auto",
        tensorboard=False,
    )
    mock_self = MagicMock()
    mock_self.model_config = RFDETRBaseConfig(pretrain_weights=None, num_classes=3, device="cpu", amp=False)
    mock_self.model = SimpleNamespace(device=torch.device("cuda"), model=model)
    mock_self.get_train_config.return_value = train_config

    RFDETR.train(mock_self, device=f"cuda:{device_index}" if device_index is not None else None)

    expected = torch.device("cuda", device_index or 0)
    assert probed == [(expected, expected, expected)]
    assert model.placements[-1] == torch.device("cpu")


@pytest.mark.parametrize("devices", [2, "+2", "0,1"])
def test_train_defers_multi_gpu_probe_to_lightning(mocker: MockerFixture, tmp_path: Path, devices: int | str) -> None:
    """Register the setup callback without probing CUDA or constructing grid loaders before fit."""
    detector = MagicMock()
    detector._has_been_trained = False
    detector.model_config = RFDETRBaseConfig(pretrain_weights=None, device="cpu")
    config = TrainConfig(
        dataset_dir=None, output_dir=str(tmp_path), batch_size="auto", devices=devices, save_dataset_grids=True
    )
    detector.get_train_config.return_value = config
    mocker.patch("torch.cuda.is_available", return_value=True)
    mocker.patch("pytorch_lightning.accelerators.XLAAccelerator.is_available", return_value=False)
    mocker.patch("rfdetr.detr._core._is_launcher_main_process", return_value=True)
    mocker.patch("rfdetr.detr._core._save_training_config")
    mocker.patch("rfdetr.detr._core.is_main_process", return_value=False)
    mocker.patch("torch.cuda.device_count", return_value=2)
    mocker.patch("rfdetr.training.auto_batch._launcher_local_rank", return_value=0)
    mocker.patch("torch.cuda.device")
    mocker.patch("rfdetr.detr._runtime._locked_move")
    probe = mocker.patch(
        "rfdetr.training.auto_batch.resolve_auto_batch_config",
        side_effect=AssertionError("Probe ran before Lightning setup"),
    )
    build_trainer_mock = mocker.patch("rfdetr.training.build_trainer")
    mocker.patch("rfdetr.training.RFDETRModelModule")
    datamodule = mocker.patch("rfdetr.training.RFDETRDataModule").return_value

    RFDETR.train(detector)

    probe.assert_not_called()
    datamodule.train_dataloader.assert_not_called()
    assert config.batch_size == "auto"
    (callback,) = build_trainer_mock.call_args.kwargs["extra_callbacks"]
    assert isinstance(callback, auto_batch._DistributedAutoBatch)
    build_trainer_mock.return_value.fit.assert_called_once()


@pytest.mark.parametrize("automatic_optimization", [True, False])
def test_distributed_auto_batch_applies_minimum(mocker: MockerFixture, automatic_optimization: bool) -> None:
    """A rank with capacity 12 uses its peer's smaller batch and derives the same accumulation."""
    device = torch.device("cuda", 1)
    trainer = MagicMock(world_size=2, global_rank=1, is_global_zero=False, accumulate_grad_batches=1)
    trainer.strategy.root_device = device
    config = TrainConfig(dataset_dir=None, batch_size="auto", auto_batch_target_effective=17)
    model = _PlacementRecordingModel()
    module = MagicMock(model=model, train_config=config, automatic_optimization=automatic_optimization)
    mocker.patch("torch.cuda.device", return_value=contextlib.nullcontext())
    mocker.patch("torch.random.fork_rng", return_value=contextlib.nullcontext())
    mocker.patch("torch.distributed.is_initialized", return_value=True)
    mocker.patch("torch.distributed.get_backend", return_value="gloo")
    probe = mocker.patch.object(auto_batch, "resolve_auto_batch_config", return_value=AutoBatchResult(12, 1, 12, "GPU"))

    def reduce_min(value: torch.Tensor, *, op: Any) -> None:
        """Represent a second rank with a lower safe batch."""
        assert op == torch.distributed.ReduceOp.MIN
        assert value.item() == 12
        value.fill_(4)

    mocker.patch("torch.distributed.all_reduce", side_effect=reduce_min)

    auto_batch._DistributedAutoBatch(None, None).setup(trainer, module, "fit")

    assert probe.call_args.kwargs["probe_device"] == device
    assert model.placements == []
    assert config.batch_size == 4
    assert config.grad_accum_steps == 3
    assert trainer.accumulate_grad_batches == (3 if automatic_optimization else 1)


@pytest.mark.parametrize("local_failure", [True, False])
def test_distributed_auto_batch_reports_any_rank_failure(mocker: MockerFixture, local_failure: bool) -> None:
    """A failed rank contributes zero and every rank aborts before applying the configuration."""
    trainer = MagicMock(world_size=2, global_rank=1, is_global_zero=False, accumulate_grad_batches=1)
    trainer.strategy.root_device = torch.device("cuda", 1)
    config = TrainConfig(dataset_dir=None, batch_size="auto")
    module = MagicMock(model=_PlacementRecordingModel(), train_config=config)
    mocker.patch("torch.cuda.device", return_value=contextlib.nullcontext())
    mocker.patch("torch.random.fork_rng", return_value=contextlib.nullcontext())
    mocker.patch("torch.distributed.is_initialized", return_value=True)
    mocker.patch("torch.distributed.get_backend", return_value="gloo")
    mocker.patch.object(
        auto_batch,
        "resolve_auto_batch_config",
        side_effect=RuntimeError("probe failed") if local_failure else None,
        return_value=AutoBatchResult(12, 1, 12, "GPU"),
    )

    def reduce_failure(value: torch.Tensor, *, op: Any) -> None:
        """Check the local contribution and return the failure sentinel to this rank."""
        assert op == torch.distributed.ReduceOp.MIN
        assert value.item() == (0 if local_failure else 12)
        value.zero_()

    reducer = mocker.patch("torch.distributed.all_reduce", side_effect=reduce_failure)

    with pytest.raises(RuntimeError, match="failed on at least one rank"):
        auto_batch._DistributedAutoBatch(None, None).setup(trainer, module, "fit")

    reducer.assert_called_once()
    assert config.batch_size == "auto"
    assert trainer.accumulate_grad_batches == 1


@pytest.mark.parametrize("strategy", ["ddp_spawn", "ddp_notebook", "ddp_spawn_find_unused_parameters_true"])
def test_auto_batch_sizes_spawned_multi_gpu_in_launching_process(
    mocker: MockerFixture, tmp_path: Path, strategy: str
) -> None:
    """A multi-GPU spawn run gets one batch size before its workers start, with a warning that ranks do not agree."""
    detector = MagicMock()
    detector.model_config = RFDETRBaseConfig(pretrain_weights=None, num_classes=3, device="cpu")
    detector.model = SimpleNamespace(model=torch.nn.Linear(1, 1))
    config = TrainConfig(dataset_dir=None, output_dir=str(tmp_path), batch_size="auto", devices=2, strategy=strategy)
    detector.get_train_config.return_value = config
    mocker.patch("torch.cuda.device_count", return_value=2)
    mocker.patch("rfdetr.training.auto_batch._auto_batch_probe_device", return_value=torch.device("cuda", 0))
    mocker.patch("rfdetr.detr._runtime._locked_move")
    mocker.patch("torch.cuda.device")
    resolve = mocker.patch("rfdetr.training.auto_batch.resolve_auto_batch_config")
    resolve.return_value = AutoBatchResult(6, 2, 12, "GPU")
    warning = mocker.patch("rfdetr.detr._core.logger.warning")

    _prepare_run_config(detector)

    resolve.assert_called_once()
    assert (config.batch_size, config.grad_accum_steps) == (6, 2)
    assert "without coordinating" in warning.call_args.args[0]


@pytest.mark.parametrize("strategy", ["ddp_find_unused_parameters_true", "ddp_find_unused_parameters_false"])
def test_auto_batch_defers_ddp_flag_variants_to_lightning(mocker: MockerFixture, tmp_path: Path, strategy: str) -> None:
    """A DDP strategy that only sets unused-parameter search leaves sizing to the ranks, like plain DDP."""
    detector = MagicMock()
    detector.model_config = RFDETRBaseConfig(pretrain_weights=None, num_classes=3, device="cpu")
    config = TrainConfig(dataset_dir=None, output_dir=str(tmp_path), batch_size="auto", devices=2, strategy=strategy)
    detector.get_train_config.return_value = config
    mocker.patch("torch.cuda.is_available", return_value=True)
    mocker.patch("pytorch_lightning.accelerators.XLAAccelerator.is_available", return_value=False)
    mocker.patch("torch.cuda.device_count", return_value=2)
    resolve = mocker.patch("rfdetr.training.auto_batch.resolve_auto_batch_config")

    _prepare_run_config(detector)

    resolve.assert_not_called()
    assert config.batch_size == "auto"


def test_auto_batch_allows_single_device_spawn(mocker: MockerFixture, tmp_path: Path) -> None:
    """A single-device spawn run keeps automatic sizing in the launching process."""
    detector = MagicMock()
    detector.model_config = RFDETRBaseConfig(pretrain_weights=None, num_classes=3, device="cpu")
    detector.model = SimpleNamespace(model=torch.nn.Linear(1, 1))
    detector.get_train_config.return_value = TrainConfig(
        dataset_dir=None, output_dir=str(tmp_path), batch_size="auto", devices=1, strategy="ddp_spawn"
    )
    mocker.patch("rfdetr.training.auto_batch._auto_batch_probe_device", return_value=torch.device("cuda", 0))
    mocker.patch("rfdetr.detr._runtime._locked_move")
    mocker.patch("torch.cuda.device")
    resolve = mocker.patch("rfdetr.training.auto_batch.resolve_auto_batch_config")
    resolve.return_value = AutoBatchResult(4, 1, 4, "GPU")

    _prepare_run_config(detector)

    resolve.assert_called_once()


def test_auto_batch_aligns_keypoint_schema_before_probing(mocker: MockerFixture, tmp_path: Path) -> None:
    """The dataset's keypoint schema reaches the model config before the probe builds its criterion."""
    calls: list[str] = []
    detector = MagicMock()
    detector.model_config = RFDETRBaseConfig(pretrain_weights=None, num_classes=3, device="cpu")
    detector.model = SimpleNamespace(model=torch.nn.Linear(1, 1))
    detector._align_keypoint_schema_from_dataset.side_effect = lambda config: calls.append("align")
    config = TrainConfig(dataset_dir=str(tmp_path), output_dir=str(tmp_path), batch_size="auto")
    detector.get_train_config.return_value = config
    mocker.patch("rfdetr.training.auto_batch._auto_batch_probe_device", return_value=torch.device("cuda", 0))
    mocker.patch("rfdetr.detr._runtime._locked_move")
    mocker.patch("torch.cuda.device")
    resolve = mocker.patch(
        "rfdetr.training.auto_batch.resolve_auto_batch_config",
        side_effect=lambda **_: calls.append("probe") or AutoBatchResult(4, 1, 4, "GPU"),
    )

    _prepare_run_config(detector)

    resolve.assert_called_once()
    detector._align_keypoint_schema_from_dataset.assert_called_once_with(config)
    assert calls == ["align", "probe"]


def test_auto_batch_restores_model_after_initial_transfer_fails(mocker: MockerFixture, tmp_path: Path) -> None:
    """Restore the model even when placement raises after moving some of its parameters."""
    detector = MagicMock()
    detector.model_config = RFDETRBaseConfig(pretrain_weights=None, num_classes=3, device="cpu")
    detector.model = SimpleNamespace(model=torch.nn.Linear(1, 1))
    detector.get_train_config.return_value = TrainConfig(dataset_dir=None, output_dir=str(tmp_path), batch_size="auto")
    mocker.patch("rfdetr.training.auto_batch._auto_batch_probe_device", return_value=torch.device("cuda", 0))
    move = mocker.patch("rfdetr.detr._runtime._locked_move", side_effect=[RuntimeError("transfer failed"), None])

    with pytest.raises(RuntimeError, match="transfer failed"):
        _prepare_run_config(detector)

    assert move.call_args_list[-1].args == (detector.model.model, torch.device("cpu"))


@pytest.mark.gpu
@_requires_cuda
def test_probe_step_with_real_segmentation_criterion(tmp_path):
    """Run one probe step with real segmentation model and criterion so loss_masks and t['masks'] are exercised."""
    from rfdetr._namespace import _namespace_from_configs
    from rfdetr.config import RFDETRSegNanoConfig, SegmentationTrainConfig
    from rfdetr.models.lwdetr import build_criterion_and_postprocessors, build_model

    mc = RFDETRSegNanoConfig(pretrain_weights=None, device="cuda", num_classes=2)
    tc = SegmentationTrainConfig(
        dataset_dir=str(tmp_path / "ds"),
        output_dir=str(tmp_path / "out"),
        batch_size=2,
        grad_accum_steps=1,
        tensorboard=False,
    )
    args = _namespace_from_configs(mc, tc)
    model = build_model(args)
    criterion, _ = build_criterion_and_postprocessors(args)
    device = torch.device("cuda")
    model = model.to(device)
    criterion = criterion.to(device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    shadow_optimizer, shadow_params = auto_batch._build_shadow_optimizer(
        trainable_params, lr=tc.lr, weight_decay=tc.weight_decay
    )

    ok = auto_batch._probe_step(
        model=model,
        criterion=criterion,
        micro_batch_size=1,
        resolution=mc.resolution,
        device=device,
        num_classes=mc.num_classes,
        amp=False,
        trainable_params=trainable_params,
        shadow_optimizer=shadow_optimizer,
        shadow_params=shadow_params,
        segmentation_head=True,
    )
    assert ok is True
