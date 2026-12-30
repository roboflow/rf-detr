# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""MkDocs hooks for exposing package metadata to documentation templates."""

import tomllib
from pathlib import Path
from typing import Any

from packaging.requirements import Requirement


def _load_pyproject(pyproject_path: Path) -> dict[str, Any]:
    """Load project metadata from a pyproject file.

    Reads the TOML file in binary mode, matching the parser API. The returned
    dictionary is used by MkDocs hooks to avoid duplicating package metadata.

    Args:
        pyproject_path: Path to the repository's pyproject file.

    Returns:
        Parsed pyproject data.

    Raises:
        FileNotFoundError: If the pyproject file does not exist.
        tomllib.TOMLDecodeError: If the pyproject file is invalid TOML.

    Example:
        >>> data = _load_pyproject(Path("pyproject.toml"))
        >>> isinstance(data["project"]["version"], str)
        True
    """
    with pyproject_path.open("rb") as pyproject_file:
        return tomllib.load(pyproject_file)


def on_config(config: dict[str, Any]) -> dict[str, Any]:
    """Expose the package version and runtime requirements to MkDocs templates.

    Read from the content checkout so each documentation version describes its own package.

    Args:
        config: MkDocs configuration object.

    Returns:
        Updated MkDocs configuration object.

    Raises:
        RuntimeError: If package metadata cannot provide a valid version.

    Example:
        >>> cfg = {"extra": {}}
        >>> updated = on_config(cfg)
        >>> isinstance(updated["extra"]["software_version"], str)
        True
    """
    pyproject_path = Path(__file__).resolve().parents[2] / "pyproject.toml"
    project = _load_pyproject(pyproject_path).get("project", {})
    version = project.get("version")
    if not isinstance(version, str):
        msg = f"Missing string [project].version in {pyproject_path}"
        raise RuntimeError(msg)

    requirements = [f"Python {project['requires-python']}"]
    requirements.extend(
        str(requirement)
        for requirement in map(Requirement, project["dependencies"])
        if requirement.name.lower() in {"torch", "torchvision"}
    )
    extra = config.setdefault("extra", {})
    extra["software_version"] = version
    extra["software_requirements"] = ", ".join(requirements)
    return config
