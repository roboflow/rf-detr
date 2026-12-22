# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Print the public API of the modules that are split into smaller ones, to compare before and after a move.

Run it on both sides of a change and diff the output. A public name is one a module defines, or re-exports with
``from x import name as name``, without a leading underscore. The module that defines a moved object is masked, so
only a real change of the interface shows.

Examples:
    ``python scripts/dump_public_api.py > before.txt``
"""

from __future__ import annotations

import ast
import importlib
import inspect
import re
import typing
from pathlib import Path

MODULES = (
    "rfdetr._prediction.core",
    "rfdetr.config",
    "rfdetr.datasets.coco",
    "rfdetr.datasets.kornia_transforms",
    "rfdetr.detr",
    "rfdetr.export._tensorrt.exporter",
    "rfdetr.export._tensorrt.quantize",
    "rfdetr.models.transformer",
    "rfdetr.training.callbacks.coco_eval",
    "rfdetr.training.coco_map",
    "rfdetr.training.module_model",
)


def public_names(source: str) -> list[str]:
    """List the public names a module's source defines or explicitly re-exports.

    Args:
        source: Python source of the module.

    Returns:
        Sorted names without a leading underscore.

    Examples:
        >>> public_names("from a import b as b\\nfrom a import c\\nx: int = 1\\ndef _f(): ...\\ndef g(): ...")
        ['b', 'g', 'x']
    """
    names: set[str] = set()
    pending: list[ast.stmt] = list(ast.parse(source).body)
    while pending:
        node = pending.pop()
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names.update(target.id for target in node.targets if isinstance(target, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, ast.ImportFrom):
            names.update(alias.name for alias in node.names if alias.asname == alias.name)
        elif isinstance(node, ast.Try):
            pending.extend([*node.body, *node.orelse, *[stmt for handler in node.handlers for stmt in handler.body]])
        elif isinstance(node, ast.If):
            pending.extend([*node.body, *node.orelse])
    return sorted(name for name in names if not name.startswith("_"))


def mask(text: str) -> str:
    """Hide memory addresses and the module path of project objects.

    Args:
        text: A rendered signature, type hint or value.

    Returns:
        The text with those parts replaced.

    Examples:
        >>> mask("rfdetr.export._tensorrt.quantize.Int8Plan at 0x10fa")
        'rfdetr.*.Int8Plan at 0x*'
    """
    text = re.sub(r"0x[0-9a-f]+", "0x*", text)
    return re.sub(r"rfdetr(?:\.\w+)*\.(\w+)", r"rfdetr.*.\1", text)


def describe(value: object) -> str:
    """Render the signature and type hints of an object, recording an introspection error as the result.

    Args:
        value: Any module or class attribute.

    Returns:
        One line describing the object's interface.

    Examples:
        >>> describe(1)
        'int'
    """
    if not callable(value):
        return type(value).__name__
    parts = []
    for introspect in (inspect.signature, typing.get_type_hints):
        try:
            parts.append(str(introspect(value)))
        except Exception as error:  # the error itself is part of the interface being compared
            parts.append(f"<{type(error).__name__}>")
    return mask(" | ".join(parts))


def main() -> None:
    """Print one line for every public name and every public class attribute.

    Examples:
        >>> main()  # doctest: +SKIP
        ... # imports every split module, which needs the training and export extras
    """
    root = Path(__file__).resolve().parents[1] / "src"
    for module_name in MODULES:
        module = importlib.import_module(module_name)
        path = root.joinpath(*module_name.split(".")).with_suffix(".py")
        for name in public_names(path.read_text(encoding="utf-8")):
            value = getattr(module, name)
            print(f"{module_name}.{name}: {describe(value)}")
            if not inspect.isclass(value):
                continue
            for attribute in sorted(dir(value)):
                if attribute.startswith("_"):
                    continue
                static = inspect.getattr_static(value, attribute, None)
                kind = type(static).__name__
                print(f"{module_name}.{name}.{attribute}: {kind} {describe(getattr(value, attribute, None))}")


if __name__ == "__main__":
    main()
