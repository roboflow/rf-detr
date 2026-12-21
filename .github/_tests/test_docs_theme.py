# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for the docs theme's version banner and homepage metadata.

The banner wording lives in two places that must not drift: the theme block mkdocs renders for every fresh build, and
the backfill script that patches trees mike can no longer rebuild.
"""

import json
import re
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
from jinja2 import DictLoader, Environment

from docs.hooks import package_version


def render_homepage_software(template: str, extra: dict[str, Any]) -> dict[str, Any]:
    """Render the software metadata from the homepage head block.

    Example:
        >>> schema = '{"@graph": [{"@type": "SoftwareApplication"}]}'
        >>> template = f'<script type="application/ld+json">{schema}</script>'
        >>> render_homepage_software(template, {})
        {'@type': 'SoftwareApplication'}
    """
    environment = Environment(
        loader=DictLoader({"base.html": "{% block extrahead %}{% endblock %}", "main.html": template})
    )
    rendered = environment.get_template("main.html").render(
        config=SimpleNamespace(site_url="https://rfdetr.roboflow.com/latest/", site_description="RF-DETR", extra=extra),
        page=SimpleNamespace(is_homepage=True, meta={}),
    )
    match = re.search(r'<script type="application/ld\+json">\s*(.*?)\s*</script>', rendered, re.DOTALL)
    assert match is not None
    return next(node for node in json.loads(match.group(1))["@graph"] if node["@type"] == "SoftwareApplication")


def test_homepage_requirements_follow_package_metadata(
    repo_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Homepage metadata uses the requirements of the package being built."""
    project = tmp_path / "pyproject.toml"
    project.write_text(
        '[project]\nversion = "1.0.0"\nrequires-python = ">=3.10"\n'
        'dependencies = ["torch>=2.4", "torchvision>=0.19", "numpy"]\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(package_version, "__file__", str(tmp_path / "docs" / "hooks" / "package_version.py"))
    config = package_version.on_config({})
    template = (repo_root / "docs" / "theme" / "main.html").read_text(encoding="utf-8")

    software = render_homepage_software(template, config["extra"])

    assert software["softwareVersion"] == "1.0.0"
    assert software["softwareRequirements"] == "Python >=3.10, torch>=2.4, torchvision>=0.19"


@pytest.mark.parametrize(
    "extra",
    [pytest.param({"software_version": "1.0.0"}, id="version-only-hook"), pytest.param({}, id="no-hook")],
)
def test_archived_homepage_omits_unknown_package_requirements(repo_root: Path, extra: dict[str, Any]) -> None:
    """An archive built without the new hook omits the requirements field."""
    template = (repo_root / "docs" / "theme" / "main.html").read_text(encoding="utf-8")

    software = render_homepage_software(template, extra)

    assert "softwareRequirements" not in software


def render_outdated(template: str, site_url: str | None) -> str:
    """Render the theme's `outdated` block as mkdocs would for one deployed version.

    Args:
        template: Contents of docs/theme/main.html.
        site_url: The site_url mike writes for that version, or None for an unversioned build.

    Returns:
        The rendered block, with surrounding whitespace stripped.

    Examples:
        >>> render_outdated("{% block outdated %}{{ config.site_url }}{% endblock %}", "x")
        'x'
    """
    environment = Environment(
        loader=DictLoader({"base.html": "{% block outdated %}{% endblock %}", "main.html": template})
    )
    return environment.get_template("main.html").render(config=SimpleNamespace(site_url=site_url)).strip()


def collapse(text: str) -> str:
    """Collapse every run of whitespace to a single space.

    The theme indents its banner markup and the script embeds newlines at different points;
    only the wording itself has to match, not the layout each side happens to emit.

    Args:
        text: Markup to normalize.

    Returns:
        The text with whitespace runs collapsed and the ends stripped.

    Examples:
        >>> collapse("a  b\\n  c")
        'a b c'
    """
    return re.sub(r"\s+", " ", text).strip()


@pytest.fixture
def outdated_block(repo_root: Path) -> str:
    """Body of the `outdated` block in the docs theme template.

    Examples:
        >>> outdated_block  # doctest: +SKIP
        pytest fixture; reads docs/theme/main.html from the checkout.
    """
    template = (repo_root / "docs" / "theme" / "main.html").read_text(encoding="utf-8")
    match = re.search(r"\{% block outdated %\}(.*?)\{% endblock %\}", template, re.DOTALL)
    assert match is not None, "docs/theme/main.html no longer defines an `outdated` block"
    return match.group(1)


def test_develop_wording_is_rendered(outdated_block: str) -> None:
    assert "in-development version" in outdated_block


def test_archived_wording_is_rendered(outdated_block: str) -> None:
    assert "older version of RF-DETR" in outdated_block


def test_banner_links_to_latest(outdated_block: str) -> None:
    assert 'href="https://rfdetr.roboflow.com/latest/"' in outdated_block


def test_version_comes_from_site_url(outdated_block: str) -> None:
    # mike rewrites site_url per deployed version; the trailing segment names the tree.
    assert 'config.site_url or ""' in outdated_block


def test_numeric_versions_use_a_digit_test(outdated_block: str) -> None:
    # `in "0123456789"` would match the empty string and leak the banner into local builds.
    assert "[:1].isdigit()" in outdated_block


@pytest.mark.parametrize("site_url", ["https://rfdetr.roboflow.com/latest", None])
def test_latest_and_unversioned_builds_render_no_outdated_banner(repo_root: Path, site_url: str | None) -> None:
    template = (repo_root / "docs" / "theme" / "main.html").read_text(encoding="utf-8")
    environment = Environment(
        loader=DictLoader({"base.html": "{% block outdated %}{% endblock %}", "main.html": template})
    )

    rendered = environment.get_template("main.html").render(config=SimpleNamespace(site_url=site_url))

    assert rendered == ""


def test_develop_wording_matches_the_backfill_script(injector: ModuleType, repo_root: Path) -> None:
    template = (repo_root / "docs" / "theme" / "main.html").read_text(encoding="utf-8")

    rendered = render_outdated(template, "https://rfdetr.roboflow.com/develop/")

    assert collapse(rendered) == collapse(injector.DEVELOP_TEXT)


def test_archived_wording_matches_the_backfill_script(injector: ModuleType, repo_root: Path) -> None:
    template = (repo_root / "docs" / "theme" / "main.html").read_text(encoding="utf-8")

    rendered = render_outdated(template, "https://rfdetr.roboflow.com/1.9.4/")

    assert collapse(rendered) == collapse(injector.ARCHIVED_TEXT)


def test_banner_script_is_registered(repo_root: Path) -> None:
    config = (repo_root / "mkdocs.yaml").read_text(encoding="utf-8")
    assert "javascripts/version-banner.js" in config


def test_banner_stylesheet_defines_the_height_variable(repo_root: Path) -> None:
    stylesheet = (repo_root / "docs" / "stylesheets" / "rf.css").read_text(encoding="utf-8")
    assert "--rf-banner-height" in stylesheet


def test_banner_script_decides_visibility_from_versions_json(repo_root: Path) -> None:
    # Material's own check tests the `latest` alias, which this site's versions.json never
    # carries, so it flags the current release as outdated; the script decides instead.
    script = (repo_root / "docs" / "javascripts" / "version-banner.js").read_text(encoding="utf-8")
    assert "versions.json" in script


def test_banner_script_reasserts_its_verdict(repo_root: Path) -> None:
    # Material unhides asides after its own async check, so the verdict has to survive that.
    script = (repo_root / "docs" / "javascripts" / "version-banner.js").read_text(encoding="utf-8")
    assert "__outdated" in script


def test_banner_script_claims_a_verdict_before_fetching(repo_root: Path) -> None:
    # Material's inline partial unhides from a cached `__outdated` before this script runs, and its
    # bundled check recomputes only while that key is unset - so a verdict claimed after the fetch
    # resolves comes too late to keep the banner off the current release.
    script = (repo_root / "docs" / "javascripts" / "version-banner.js").read_text(encoding="utf-8")
    assert script.index("applyVerdict(versionBase, false)") < script.index("fetch(new URL")


def test_backfilled_trees_are_flagged_for_the_banner_script(injector: ModuleType, repo_root: Path) -> None:
    # The backfill reveals the banner itself, and the flag tells the script that reveal is settled -
    # without it a patched archived tree would blink the banner off for the length of a fetch. Both
    # halves of that handshake live in different files and must not drift apart.
    script = (repo_root / "docs" / "javascripts" / "version-banner.js").read_text(encoding="utf-8")
    assert 'dataset.rfOutdated="true"' in injector._UNHIDE_SCRIPT
    assert 'banner.dataset.rfOutdated === "true"' in script


def test_banner_script_restores_the_cached_verdict_when_versions_json_fails(repo_root: Path) -> None:
    # The provisional verdict overwrites what Material cached; an unreachable versions.json leaves
    # this script with nothing to say, so that value has to go back rather than stay overwritten.
    script = (repo_root / "docs" / "javascripts" / "version-banner.js").read_text(encoding="utf-8")
    rejection_path = script[script.index(".catch(") :]
    assert "cacheVerdict(versionBase, cached)" in rejection_path
