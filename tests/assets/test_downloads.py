# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""Tests for pretrained-weight downloading: registry lookup, MD5 handling, and RF_HOME cache resolution.

Tests for the pretrained-weights registry and the model cache directory resolution.
"""

import os
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

import pytest
from pytest_mock import MockerFixture

from rfdetr.assets import ModelWeightAsset, ModelWeights, ModelWeightsBase
from rfdetr.assets.model_weights import _log_legacy_cache_hint, download_pretrain_weights, get_model_cache_dir
from rfdetr.config import RFDETRNanoConfig
from rfdetr.detr import RFDETR
from tests._markers import _requires_rfdetr_plus


@pytest.fixture
def mock_file_operations(mocker):
    """Mock file operations to avoid actual file I/O.

    Defaults to a missing file whose MD5 validation would pass.
    """
    mock_exists = mocker.patch("rfdetr.assets.model_weights.os.path.exists", return_value=False)
    mock_download = mocker.patch("rfdetr.assets.model_weights._download_file")
    mock_validate = mocker.patch("rfdetr.assets.model_weights._validate_file_md5", return_value=True)
    return {"exists": mock_exists, "download": mock_download, "validate": mock_validate}


class TestDownloadPretrainWeights:
    """Test download_pretrain_weights function with mocking for offline testing."""

    def test_download_from_local_model_weights(self, mock_file_operations):
        """A model registered in ModelWeights is downloaded with its registry URL and a 32-character MD5."""
        download_pretrain_weights("rf-detr-base.pth")

        # Should call download with correct URL and MD5
        mock_file_operations["download"].assert_called_once()
        call_kwargs = mock_file_operations["download"].call_args[1]

        assert call_kwargs["filename"] == "rf-detr-base.pth"
        assert "rf-detr-base-coco.pth" in call_kwargs["url"]
        assert call_kwargs["expected_md5"] is not None  # Should have MD5 hash
        assert len(call_kwargs["expected_md5"]) == 32  # Valid MD5 hash

    @_requires_rfdetr_plus
    def test_download_from_rfdetr_plus_when_available(self, mocker, mock_file_operations):
        """The rf-detr-plus URL is used for models absent from local ModelWeights.

        Verifies the priority contract: a model not registered in local ModelWeights but
        present in rf-detr-plus triggers _download_file with the plus URL, not a fallback
        or silent no-op.
        """
        plus_url = "https://plus.example.com/plus-only-model.pth"
        plus_asset = ModelWeightAsset(filename="plus-only-model.pth", url=plus_url, md5_hash=None)
        mocker.patch("rfdetr.assets.model_weights.ModelWeights.from_filename", return_value=None)
        mocker.patch("rfdetr_plus.assets.ModelWeights.from_filename", return_value=plus_asset)

        download_pretrain_weights("plus-only-model.pth")

        mock_file_operations["download"].assert_called_once()
        call_kwargs = mock_file_operations["download"].call_args[1]
        assert call_kwargs["url"] == plus_url

    def test_download_from_platform_models_fallback(self, mocker, mock_file_operations):
        """A model missing from ModelWeights falls back to PLATFORM_MODELS, with no MD5 to validate."""
        mock_platform_module = Mock()
        mock_platform_module.PLATFORM_MODELS = {"legacy-model.pth": "https://legacy.com/model.pth"}
        mocker.patch("rfdetr.assets.model_weights.ModelWeights.from_filename", return_value=None)
        mocker.patch.dict("sys.modules", {"rfdetr.platform": Mock(), "rfdetr.platform.downloads": mock_platform_module})

        download_pretrain_weights("legacy-model.pth")

        # Should call download with legacy URL
        mock_file_operations["download"].assert_called_once()
        call_kwargs = mock_file_operations["download"].call_args[1]
        assert call_kwargs["url"] == "https://legacy.com/model.pth"
        assert call_kwargs["expected_md5"] is None  # Platform models don't have MD5

    def test_private_platform_models_registry_imports_without_eager_fallback(self):
        """A private-only registry imports cleanly without evaluating PLATFORM_MODELS early."""
        from importlib import reload

        import rfdetr.platform as platform_pkg
        import rfdetr.platform.downloads as platform_downloads

        mock_rfdetr_plus_pkg = ModuleType("rfdetr_plus")
        mock_rfdetr_plus_pkg.__path__ = []
        mock_platforms_pkg = ModuleType("rfdetr_plus.models")
        mock_platforms_pkg.__path__ = []
        mock_downloads_module = ModuleType("rfdetr_plus.models.downloads")
        mock_downloads_module._PLATFORM_MODELS = {"legacy-model.pth": "https://legacy.com/model.pth"}
        mock_platforms_pkg.downloads = mock_downloads_module
        mock_rfdetr_plus_pkg.models = mock_platforms_pkg

        # Patches must end before the final reload so the real module state is restored.
        with (
            patch.dict(
                "sys.modules",
                {
                    "rfdetr_plus": mock_rfdetr_plus_pkg,
                    "rfdetr_plus.models": mock_platforms_pkg,
                    "rfdetr_plus.models.downloads": mock_downloads_module,
                },
            ),
            patch.object(platform_pkg, "_IS_RFDETR_PLUS_AVAILABLE", True),
        ):
            reloaded = reload(platform_downloads)
            assert reloaded.PLATFORM_MODELS == {"legacy-model.pth": "https://legacy.com/model.pth"}

        reload(platform_downloads)

    def test_file_exists_with_correct_md5(self, mock_file_operations):
        """An existing file with a matching MD5 is not downloaded again."""
        mock_file_operations["exists"].return_value = True
        mock_file_operations["validate"].return_value = True

        download_pretrain_weights("rf-detr-base.pth")

        # Should not download if file exists with correct hash
        mock_file_operations["download"].assert_not_called()

    def test_file_exists_with_incorrect_md5_warns_and_skips(self, mocker, mock_file_operations):
        """A file with a wrong MD5 is kept and a warning is logged when redownload=False.

        This protects fine-tuned checkpoints that share the same filename as a registry model (e.g. rf-detr-nano.pth)
        from being silently overwritten.
        """
        mock_warning = mocker.patch("rfdetr.assets.model_weights.logger.warning")
        mock_file_operations["exists"].return_value = True
        mock_file_operations["validate"].return_value = False  # Incorrect MD5

        download_pretrain_weights("rf-detr-base.pth")

        # Should NOT re-download — the user's file must be preserved
        mock_file_operations["download"].assert_not_called()
        mock_warning.assert_called_once()
        warning_msg = mock_warning.call_args[0][0]
        assert "incorrect MD5 hash" in warning_msg
        assert "skipping re-download to avoid overwriting it" in warning_msg

    @pytest.mark.parametrize("md5_valid", [True, False])
    def test_redownload_flag_forces_download(self, mock_file_operations, md5_valid):
        """Redownload=True downloads even when the file exists, whether or not its MD5 matches.

        With a wrong MD5 this is the force path where the user explicitly overwrites an existing file (e.g. a fine-tuned
        checkpoint) with the original registry weights, overriding the skip-on-existing-file guard.
        """
        mock_file_operations["exists"].return_value = True
        mock_file_operations["validate"].return_value = md5_valid

        download_pretrain_weights("rf-detr-base.pth", redownload=True)

        mock_file_operations["download"].assert_called_once()

    def test_validate_md5_disabled(self, mock_file_operations):
        """validate_md5=False passes expected_md5=None to the download."""
        download_pretrain_weights("rf-detr-base.pth", validate_md5=False)

        call_kwargs = mock_file_operations["download"].call_args[1]
        assert call_kwargs["expected_md5"] is None

    @pytest.mark.parametrize("filename", ["nonexistent-model.pth", "unknown-model.pth"])
    def test_unregistered_model_returns_early_without_download(self, mocker, mock_file_operations, filename):
        """A model absent from every registry returns early without raising or attempting a download."""
        mocker.patch("rfdetr.assets.model_weights.ModelWeights.from_filename", return_value=None)

        download_pretrain_weights(filename)

        mock_file_operations["download"].assert_not_called()

    def test_model_without_md5_hash(self, mocker, mock_file_operations):
        """A registry asset with no MD5 hash is downloaded with expected_md5=None even when validation is requested."""
        mock_asset = ModelWeightAsset(filename="test-no-md5.pth", url="https://example.com/test.pth", md5_hash=None)
        mocker.patch("rfdetr.assets.model_weights.ModelWeights.from_filename", return_value=mock_asset)

        download_pretrain_weights("test-no-md5.pth", validate_md5=True)

        call_kwargs = mock_file_operations["download"].call_args[1]
        assert call_kwargs["expected_md5"] is None

    def test_file_exists_no_md5_skips_download(self, mocker, mock_file_operations):
        """An existing file whose registry asset has no MD5 to validate is not downloaded again."""
        mock_file_operations["exists"].return_value = True
        mock_asset = ModelWeightAsset(filename="test-no-md5.pth", url="https://example.com/test.pth", md5_hash=None)
        mocker.patch("rfdetr.assets.model_weights.ModelWeights.from_filename", return_value=mock_asset)

        download_pretrain_weights("test-no-md5.pth")

        mock_file_operations["download"].assert_not_called()


class TestDownloadIntegration:
    """Integration tests for the complete download flow."""

    @pytest.mark.parametrize("model", [pytest.param(m, id=m.filename) for m in ModelWeights])
    def test_all_models_have_valid_md5_format(self, model: ModelWeightAsset) -> None:
        """Each registry MD5 is None or a 32-character hex string (prevents typos)."""
        md5 = model.md5_hash
        assert md5 is None or (len(md5) == 32 and set(md5.lower()) <= set("0123456789abcdef")), (
            f"{model.filename} has invalid MD5: {md5!r}"
        )

    @pytest.mark.parametrize("model", [pytest.param(m, id=m.filename) for m in ModelWeights])
    def test_all_models_download_from_weights_cdn(self, model: ModelWeightAsset) -> None:
        """Every built-in weight file is served from the RF-DETR weights CDN host."""
        assert model.url.startswith("https://repo.roboflow.com/rfdetr/"), model.url

    def test_from_filename_bidirectional_lookup(self):
        """from_filename maps a registered filename back to the identical enum asset."""
        original = ModelWeights.RF_DETR_BASE

        asset = ModelWeights.from_filename(original.filename)

        assert asset is not None
        assert asset.filename == original.filename
        assert asset.url == original.url
        assert asset.md5_hash == original.md5_hash

    def test_download_flow_for_real_model(self, mock_file_operations):
        """A registered model downloads from its exact CDN URL with its pinned MD5 (network mocked)."""
        download_pretrain_weights("rf-detr-base.pth")

        mock_file_operations["download"].assert_called_once()
        call_kwargs = mock_file_operations["download"].call_args[1]

        assert call_kwargs["filename"] == "rf-detr-base.pth"
        assert call_kwargs["url"] == "https://repo.roboflow.com/rfdetr/rf-detr-base-coco.pth"
        assert call_kwargs["expected_md5"] == "b4d3ce46099eaed50626ede388caf979"


class TestDownloadErrorHandling:
    """Test error handling in download mechanism."""

    def test_handles_missing_rfdetr_plus_gracefully(self, mock_file_operations):
        """A registered model still downloads from local ModelWeights when rf-detr-plus is not installed."""
        download_pretrain_weights("rf-detr-base.pth")

        mock_file_operations["download"].assert_called_once()

    def test_logs_info_messages(self, mocker, mock_file_operations):
        """Downloading a model logs an info message that names the file."""
        mock_logger = mocker.patch("rfdetr.assets.model_weights.logger")

        download_pretrain_weights("rf-detr-base.pth")

        mock_logger.info.assert_called()
        log_message = mock_logger.info.call_args[0][0]
        assert "rf-detr-base.pth" in log_message

    def test_logs_warning_on_incorrect_md5(self, mocker, mock_file_operations):
        """A wrong MD5 on an existing file logs a warning and does not re-download, preserving fine-tuned
        checkpoints."""
        mock_logger = mocker.patch("rfdetr.assets.model_weights.logger")
        mock_file_operations["exists"].return_value = True
        mock_file_operations["validate"].return_value = False

        download_pretrain_weights("rf-detr-base.pth")

        mock_logger.warning.assert_called()
        warning_message = mock_logger.warning.call_args[0][0]
        assert "incorrect MD5 hash" in warning_message
        mock_file_operations["download"].assert_not_called()

    @pytest.mark.parametrize("path", ["/content/rf-detr-base.pth", "/workspace/models/rf-detr-base.pth"])
    def test_absolute_path_resolves_to_known_model(self, mock_file_operations, path):
        """Absolute paths still match the registry by basename and are downloaded under the full path.

        Regression test: previously ModelWeights.from_filename received the full path instead of the basename, so it
        returned None and the download was silently skipped.
        """
        download_pretrain_weights(path)

        # Must have attempted a download — not silently returned
        mock_file_operations["download"].assert_called_once()
        call_kwargs = mock_file_operations["download"].call_args[1]
        assert call_kwargs["filename"] == path
        assert "rf-detr-base-coco.pth" in call_kwargs["url"]


class TestMaybeDownloadPretrainWeightsCacheDir:
    """Verify that RFDETR.maybe_download_pretrain_weights resolves paths via RF_HOME."""

    def _make_rfdetr(self, pretrain_weights):
        """Return an RFDETR shell backed by a fully validated RFDETRBaseConfig.

        Uses RFDETRBaseConfig (which supplies required field defaults) so the expand_path field validator on
        pretrain_weights is exercised end-to-end.

        Args:
            pretrain_weights: Raw value to pass to RFDETRBaseConfig; the pydantic
                validator resolves it before assigning to model_config.pretrain_weights.
        """
        from rfdetr.config import RFDETRBaseConfig
        from rfdetr.detr import RFDETR

        model = object.__new__(RFDETR)
        model.model_config = RFDETRBaseConfig(pretrain_weights=pretrain_weights)
        return model

    def test_bare_filename_resolved_to_rf_home(self, monkeypatch, tmp_path):
        """Bare filename (no directory separator) is joined with RF_HOME before download."""
        monkeypatch.setenv("RF_HOME", str(tmp_path))
        downloaded = []
        monkeypatch.setattr("rfdetr.detr._core.download_pretrain_weights", lambda p, **kw: downloaded.append(p))

        self._make_rfdetr("rf-detr-base.pth").maybe_download_pretrain_weights()

        assert downloaded == [str(tmp_path / "rf-detr-base.pth")]

    def test_omitted_pretrain_weights_resolved_to_rf_home(
        self, monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture, tmp_path: Path
    ) -> None:
        """With pretrain_weights omitted, the default filename is joined with RF_HOME before download."""
        monkeypatch.setenv("RF_HOME", str(tmp_path))
        download = mocker.patch("rfdetr.detr._core.download_pretrain_weights")
        model = object.__new__(RFDETR)
        # A field default skips the validator that resolves an explicit value, so the config still holds a bare name.
        model.model_config = RFDETRNanoConfig()

        model.maybe_download_pretrain_weights()

        download.assert_called_once_with(str(tmp_path / "rf-detr-nano.pth"))

    def test_bare_filename_resolved_to_xdg_default_without_rf_home(self, isolated_home, monkeypatch):
        """With no RF_HOME, ROBOFLOW_HOME, XDG_CACHE_HOME or legacy directory, a bare filename lands in ~/.cache."""
        downloaded = []
        monkeypatch.setattr("rfdetr.detr._core.download_pretrain_weights", lambda p, **kw: downloaded.append(p))

        self._make_rfdetr("rf-detr-nano.pth").maybe_download_pretrain_weights()

        assert downloaded == [str(isolated_home / ".cache" / "roboflow" / "models" / "rf-detr-nano.pth")]

    def test_bare_filename_resolved_to_existing_legacy_dir(self, isolated_home, monkeypatch):
        """With an existing ~/.roboflow/models and no overrides, a bare filename keeps resolving there."""
        legacy_dir = isolated_home / ".roboflow" / "models"
        legacy_dir.mkdir(parents=True)
        downloaded = []
        monkeypatch.setattr("rfdetr.detr._core.download_pretrain_weights", lambda p, **kw: downloaded.append(p))

        self._make_rfdetr("rf-detr-nano.pth").maybe_download_pretrain_weights()

        assert downloaded == [str(legacy_dir / "rf-detr-nano.pth")]

    def test_path_with_directory_used_as_is(self, monkeypatch, tmp_path):
        """Path containing a directory separator is not modified by RF_HOME."""
        monkeypatch.setenv("RF_HOME", str(tmp_path / "should_not_be_used"))
        downloaded = []
        monkeypatch.setattr("rfdetr.detr._core.download_pretrain_weights", lambda p, **kw: downloaded.append(p))

        explicit = str(tmp_path / "custom" / "my_weights.pth")
        self._make_rfdetr(explicit).maybe_download_pretrain_weights()

        assert downloaded == [explicit]

    def test_none_pretrain_weights_skips_download(self, monkeypatch):
        """None pretrain_weights returns without calling download."""
        called = []
        monkeypatch.setattr("rfdetr.detr._core.download_pretrain_weights", lambda *a, **kw: called.append(True))

        self._make_rfdetr(None).maybe_download_pretrain_weights()

        assert called == []

    def test_cache_dir_created_when_absent(self, monkeypatch, tmp_path):
        """RF_HOME directory is created if it does not already exist."""
        cache_dir = tmp_path / "new_cache"
        monkeypatch.setenv("RF_HOME", str(cache_dir))
        monkeypatch.setattr("rfdetr.detr._core.download_pretrain_weights", lambda *a, **kw: None)

        self._make_rfdetr("rf-detr-base.pth").maybe_download_pretrain_weights()

        assert cache_dir.is_dir()


_requires_windows = pytest.mark.skipif(sys.platform != "win32", reason="drive-less rooted paths are Windows-only")

_INVALID_XDG_CACHE_HOMES = [pytest.param("", id="empty"), "relative/cache", "./local_cache", "~/custom_xdg"]


class TestGetModelCacheDir:
    """Verify get_model_cache_dir follows RF_HOME, ROBOFLOW_HOME, XDG_CACHE_HOME, and legacy fallback."""

    def test_default_uses_xdg_cache_when_legacy_dir_absent(self, isolated_home: Path) -> None:
        """Returns ~/.cache/roboflow/models on a clean home directory when no env vars are set."""
        expected = os.path.normpath(str(isolated_home / ".cache" / "roboflow" / "models"))
        assert get_model_cache_dir() == expected

    def test_falls_back_to_existing_legacy_dir_when_xdg_unset(self, isolated_home: Path) -> None:
        """Preserves ~/.roboflow/models when that directory already exists on disk and XDG_CACHE_HOME is unset."""
        legacy_dir = isolated_home / ".roboflow" / "models"
        legacy_dir.mkdir(parents=True)
        assert get_model_cache_dir() == os.path.normpath(str(legacy_dir))

    def test_ignores_legacy_path_when_not_a_directory(self, isolated_home: Path) -> None:
        """A regular file at ~/.roboflow/models does not trigger legacy directory fallback."""
        legacy_parent = isolated_home / ".roboflow"
        legacy_parent.mkdir(parents=True)
        (legacy_parent / "models").write_text("not a dir", encoding="utf-8")
        expected = os.path.normpath(str(isolated_home / ".cache" / "roboflow" / "models"))
        assert get_model_cache_dir() == expected

    def test_xdg_cache_home_absolute_path(
        self, isolated_home: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Appends roboflow/models to an absolute XDG_CACHE_HOME."""
        xdg_root = tmp_path / "xdg_cache"
        monkeypatch.setenv("XDG_CACHE_HOME", str(xdg_root))
        expected = os.path.normpath(str(xdg_root / "roboflow" / "models"))
        assert get_model_cache_dir() == expected

    def test_existing_legacy_dir_wins_while_xdg_target_is_absent(
        self, isolated_home: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """An existing ~/.roboflow/models is kept while the directory under a valid XDG_CACHE_HOME does not exist."""
        legacy_dir = isolated_home / ".roboflow" / "models"
        legacy_dir.mkdir(parents=True)
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg_cache"))
        assert get_model_cache_dir() == os.path.normpath(str(legacy_dir))

    def test_existing_xdg_target_wins_over_legacy_dir(
        self, isolated_home: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Once the directory under a valid XDG_CACHE_HOME exists it wins over an existing ~/.roboflow/models."""
        (isolated_home / ".roboflow" / "models").mkdir(parents=True)
        xdg_target = tmp_path / "xdg_cache" / "roboflow" / "models"
        xdg_target.mkdir(parents=True)
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg_cache"))
        assert get_model_cache_dir() == os.path.normpath(str(xdg_target))

    def test_existing_default_target_wins_over_legacy_dir(self, isolated_home: Path) -> None:
        """With XDG_CACHE_HOME unset, an existing ~/.cache/roboflow/models wins over ~/.roboflow/models."""
        (isolated_home / ".roboflow" / "models").mkdir(parents=True)
        default_target = isolated_home / ".cache" / "roboflow" / "models"
        default_target.mkdir(parents=True)
        assert get_model_cache_dir() == os.path.normpath(str(default_target))

    @pytest.mark.parametrize("invalid_xdg", _INVALID_XDG_CACHE_HOMES)
    def test_invalid_xdg_cache_home_is_ignored(
        self, isolated_home: Path, monkeypatch: pytest.MonkeyPatch, invalid_xdg: str
    ) -> None:
        """Empty, relative or tilde-prefixed XDG_CACHE_HOME values are ignored as the XDG specification requires."""
        monkeypatch.setenv("XDG_CACHE_HOME", invalid_xdg)
        expected = os.path.normpath(str(isolated_home / ".cache" / "roboflow" / "models"))
        assert get_model_cache_dir() == expected

    @pytest.mark.parametrize("invalid_xdg", _INVALID_XDG_CACHE_HOMES)
    def test_invalid_xdg_cache_home_falls_back_to_legacy_dir(
        self, isolated_home: Path, monkeypatch: pytest.MonkeyPatch, invalid_xdg: str
    ) -> None:
        """An ignored XDG_CACHE_HOME leaves an existing ~/.roboflow/models in use."""
        legacy_dir = isolated_home / ".roboflow" / "models"
        legacy_dir.mkdir(parents=True)
        monkeypatch.setenv("XDG_CACHE_HOME", invalid_xdg)
        assert get_model_cache_dir() == os.path.normpath(str(legacy_dir))

    @_requires_windows
    def test_drive_less_rooted_xdg_cache_home_is_ignored(
        self, isolated_home: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A rooted value without a drive letter is not absolute on any Python version, so it is ignored."""
        monkeypatch.setenv("XDG_CACHE_HOME", "/cache")
        expected = os.path.normpath(str(isolated_home / ".cache" / "roboflow" / "models"))
        assert get_model_cache_dir() == expected

    @pytest.mark.parametrize("env_var", ["RF_HOME", "ROBOFLOW_HOME"])
    def test_explicit_home_wins_over_existing_legacy_dir(
        self, isolated_home: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, env_var: str
    ) -> None:
        """RF_HOME and ROBOFLOW_HOME stay the exact directory even when ~/.roboflow/models exists."""
        (isolated_home / ".roboflow" / "models").mkdir(parents=True)
        explicit_dir = tmp_path / "explicit_home"
        monkeypatch.setenv(env_var, str(explicit_dir))
        assert get_model_cache_dir() == str(explicit_dir)

    def test_legacy_hint_is_logged_once_per_directory_pair(self, isolated_home: Path, mocker) -> None:
        """The legacy-cache hint is logged a single time however often the directory is resolved."""
        _log_legacy_cache_hint.cache_clear()
        logger = mocker.patch("rfdetr.assets.model_weights.logger")
        (isolated_home / ".roboflow" / "models").mkdir(parents=True)

        get_model_cache_dir()
        get_model_cache_dir()

        logger.info.assert_called_once()

    def test_legacy_hint_names_the_ignored_legacy_dir_when_target_exists(self, isolated_home: Path, mocker) -> None:
        """When the XDG default exists beside a legacy directory, the single hint says the legacy one is ignored."""
        _log_legacy_cache_hint.cache_clear()
        logger = mocker.patch("rfdetr.assets.model_weights.logger")
        (isolated_home / ".roboflow" / "models").mkdir(parents=True)
        (isolated_home / ".cache" / "roboflow" / "models").mkdir(parents=True)

        get_model_cache_dir()
        get_model_cache_dir()

        logger.info.assert_called_once()
        assert "ignored" in logger.info.call_args.args[0]

    def test_no_legacy_hint_without_legacy_dir(self, isolated_home: Path, mocker) -> None:
        """Nothing is logged when ~/.roboflow/models does not exist."""
        _log_legacy_cache_hint.cache_clear()
        logger = mocker.patch("rfdetr.assets.model_weights.logger")

        get_model_cache_dir()

        logger.info.assert_not_called()

    def test_custom_rf_home_absolute_path(
        self, isolated_home: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Returns exact RF_HOME value when set to an absolute path."""
        rf_home = tmp_path / "rf_home"
        monkeypatch.setenv("RF_HOME", str(rf_home))
        assert get_model_cache_dir() == str(rf_home)

    def test_tilde_in_rf_home_is_expanded(self, isolated_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Tilde in RF_HOME is expanded; result contains no literal tilde."""
        monkeypatch.setenv("RF_HOME", "~/custom_rfdetr_cache")
        result = get_model_cache_dir()
        assert result == os.path.normpath(str(isolated_home / "custom_rfdetr_cache"))
        assert "~" not in result

    def test_returns_string(self, isolated_home: Path) -> None:
        """Return value is always a str, not a Path."""
        assert isinstance(get_model_cache_dir(), str)

    def test_roboflow_home_alias_used_when_rf_home_absent(
        self, isolated_home: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """ROBOFLOW_HOME acts as an alias for RF_HOME and overrides XDG_CACHE_HOME."""
        roboflow_home = tmp_path / "roboflow_home"
        monkeypatch.setenv("ROBOFLOW_HOME", str(roboflow_home))
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg_cache"))
        assert get_model_cache_dir() == str(roboflow_home)

    def test_rf_home_wins_when_all_set(
        self, isolated_home: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """RF_HOME is canonical and takes precedence over ROBOFLOW_HOME and XDG_CACHE_HOME."""
        rf_home = tmp_path / "rf_home"
        monkeypatch.setenv("RF_HOME", str(rf_home))
        monkeypatch.setenv("ROBOFLOW_HOME", str(tmp_path / "roboflow_home"))
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg_cache"))
        assert get_model_cache_dir() == str(rf_home)

    def test_empty_rf_home_falls_through_to_roboflow_home(
        self, isolated_home: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """An empty RF_HOME is treated as unset and falls through to ROBOFLOW_HOME."""
        roboflow_home = tmp_path / "roboflow_home"
        monkeypatch.setenv("RF_HOME", "")
        monkeypatch.setenv("ROBOFLOW_HOME", str(roboflow_home))
        assert get_model_cache_dir() == str(roboflow_home)

    def test_empty_roboflow_home_falls_through_to_xdg_default(
        self, isolated_home: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An empty ROBOFLOW_HOME is treated as unset and falls back to the XDG default."""
        monkeypatch.setenv("ROBOFLOW_HOME", "")
        expected = os.path.normpath(str(isolated_home / ".cache" / "roboflow" / "models"))
        assert get_model_cache_dir() == expected


def test_from_filename_found():
    """from_filename returns the registered asset, with its filename and a download URL, for a known filename."""
    asset = ModelWeights.from_filename("rf-detr-base.pth")

    assert asset is not None
    assert isinstance(asset, ModelWeightAsset)
    assert asset.filename == "rf-detr-base.pth"
    assert asset.url.startswith("http")
    assert "rf-detr-base-coco.pth" in asset.url


def test_from_filename_not_found():
    """from_filename returns None for a filename that is not registered."""
    asset = ModelWeights.from_filename("nonexistent-model.pth")
    assert asset is None


def test_get_url():
    """get_url returns the download URL string for a known filename."""
    url = ModelWeights.get_url("rf-detr-base.pth")

    assert url is not None
    assert isinstance(url, str)
    assert url.startswith("http")
    assert "rf-detr-base-coco.pth" in url


def test_get_url_not_found():
    """get_url returns None for a filename that is not registered."""
    url = ModelWeights.get_url("nonexistent-model.pth")
    assert url is None


def test_get_md5():
    """get_md5 returns either None (hash not yet computed) or a 32-character lowercase-hex digest string."""
    md5 = ModelWeights.get_md5("rf-detr-base.pth")

    assert md5 is None or (len(md5) == 32 and set(md5.lower()) <= set("0123456789abcdef"))


def test_list_models():
    """list_models returns a non-empty list of filename strings that includes the base and large checkpoints."""
    models = ModelWeights.list_models()

    assert isinstance(models, list)
    assert len(models) > 0
    assert "rf-detr-base.pth" in models
    assert "rf-detr-large.pth" in models

    # All entries should be strings
    assert all(isinstance(m, str) for m in models)


@pytest.mark.parametrize("asset", [pytest.param(a, id=a.filename) for a in ModelWeights])
def test_all_assets_have_valid_urls(asset: ModelWeightAsset) -> None:
    """Every registered asset has an http(s) URL of plausible length."""
    assert asset.url.startswith("http")
    assert len(asset.url) > 20  # Reasonable minimum URL length


@pytest.mark.parametrize("asset", [pytest.param(a, id=a.filename) for a in ModelWeights])
def test_all_assets_have_valid_filenames(asset: ModelWeightAsset) -> None:
    """Every registered asset has a non-empty filename ending in a checkpoint extension (.pth or .pt)."""
    assert len(asset.filename) > 0
    assert asset.filename.endswith((".pth", ".pt"))


def test_filenames_are_unique():
    """No two registered assets share a filename, which would shadow one of them in lookups."""
    filenames = [asset.filename for asset in ModelWeights]
    assert len(filenames) == len(set(filenames)), "Duplicate filenames detected"


def test_model_weight_asset_optional_md5():
    """ModelWeightAsset can be built without an MD5 hash, which defaults to None (new models have none yet)."""
    asset = ModelWeightAsset(filename="test-model.pth", url="https://example.com/test-model.pth")

    assert asset.md5_hash is None, "MD5 hash should be optional"


def test_model_weights_inherits_from_base():
    """ModelWeights subclasses ModelWeightsBase, the compile-time safety contract for the registry."""
    assert issubclass(ModelWeights, ModelWeightsBase), (
        "ModelWeights must inherit from ModelWeightsBase for compatibility"
    )


def test_rfdetr_large_deprecated_emits_future_warning(mocker) -> None:
    """RFDETRLargeDeprecated emits FutureWarning on instantiation via the pyDeprecate class decorator."""
    from rfdetr.variants import RFDETRLargeDeprecated

    mocker.patch("rfdetr.detr.RFDETR.__init__", return_value=None)
    # The proxy uses num_warns=1; reset counter so this test is order-independent
    # regardless of whether another test already triggered the warning in this session.
    RFDETRLargeDeprecated._cfg.warned = 0
    with pytest.warns(FutureWarning):
        RFDETRLargeDeprecated()
