# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Check notebook links and executable commands before committing cookbook changes.

Purpose: Keep the Open In Colab badge aligned with its notebook and enforce the documented installation conventions.
Scope: Read notebook JSON supplied by pre-commit. Inspect only the first Markdown cell for the badge and code cells for
commands. The two camera notebooks additionally require Python's pip magic and disallow explicit display calls and
process launch APIs. Usage: Run ``python scripts/check_cookbooks.py docs/cookbooks/example.ipynb``.
Outputs: Print paths and descriptions for violations without changing files. Failure: Invalid inputs or rule violations
exit with code one so pre-commit can report what needs repair. Used by: The cookbook-rules pre-commit hook.
"""

from __future__ import annotations

import ast
import io
import json
import re
import sys
import tokenize
from pathlib import Path

_CAMERA_NOTEBOOKS = {"camera-pose-from-people.ipynb", "rig-self-calibration.ipynb"}
_COLAB_BADGE = (
    "[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
    "(https://colab.research.google.com/github/roboflow/rf-detr/blob/develop/docs/cookbooks/"
)
_PIP_INSTALL = re.compile(r"^\s*[!%]\s*(?:uv\s+)?pip\s+install\b(.*)")
_SHELL_PIP = re.compile(r"^\s*!\s*(?:uv\s+)?pip\b")


def _check_camera_code(source: str) -> bool:
    """Return whether the Python code calls explicit display or process APIs."""
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import) and any(alias.name == "subprocess" for alias in node.names):
            return True
        if isinstance(node, ast.ImportFrom):
            if node.module == "subprocess":
                return True
            if any(
                (node.module, alias.name) in {("os", "system"), ("matplotlib.pyplot", "show")} for alias in node.names
            ):
                return True
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
        ):
            if (node.func.value.id, node.func.attr) in {("os", "system"), ("plt", "show")}:
                return True
    return False


def _check_notebook(path: Path) -> list[str]:
    """Return each incorrect badge or code-cell command in the notebook."""
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    first_markdown = next(("".join(cell["source"]) for cell in cells if cell["cell_type"] == "markdown"), "")
    heading_and_badge = [line.strip() for line in first_markdown.splitlines() if line.strip()][:2]
    errors = []
    if len(heading_and_badge) != 2 or not heading_and_badge[0].startswith("# "):
        errors.append("The first Markdown cell needs a title followed by the notebook's Colab badge.")
    elif heading_and_badge[1] != f"{_COLAB_BADGE}{path.name})":
        errors.append("The Colab badge under the title must link to this notebook on develop.")

    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        # A shell-looking line inside a multiline string is example text, not an IPython directive.
        string_lines = {
            line_number
            for token in tokenize.generate_tokens(io.StringIO(source).readline)
            if token.type == tokenize.STRING or tokenize.tok_name[token.type] == "FSTRING_MIDDLE"
            for line_number in range(token.start[0] + 1, token.end[0] + 1)
        }
        python_lines = []
        for line_number, line in enumerate(source.splitlines(), start=1):
            if line_number in string_lines or not line.lstrip().startswith(("!", "%")):
                python_lines.append(line)
                continue
            install = _PIP_INSTALL.match(line)
            if install and install[1].split(maxsplit=1)[:1] != ["-q"]:
                errors.append("Put -q immediately after pip install.")
            if path.name in _CAMERA_NOTEBOOKS and _SHELL_PIP.match(line):
                errors.append("Install with %pip in the camera notebooks.")
        if path.name in _CAMERA_NOTEBOOKS and _check_camera_code("\n".join(python_lines)):
            errors.append("Use inline plots and IPython shell commands in the camera notebooks.")
    return errors


def main() -> int:
    """Check every supplied notebook and return one on any failure."""
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    failed = False
    for filename in sys.argv[1:]:
        try:
            errors = _check_notebook(Path(filename))
        except (OSError, ValueError, KeyError, TypeError, tokenize.TokenError, SyntaxError) as error:
            errors = [f"Cannot check notebook: {error}"]
        for violation in errors:
            print(f"{filename}: {violation}")
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
