# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Private helpers for parsing Ultralytics YOLO data YAML files."""

from __future__ import annotations

import copy
from collections.abc import Hashable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import yaml

# Per-process memo for _load_yaml_mapping, keyed on (resolved_path, mtime_ns, size) so a rewritten
# file at the same path busts the entry. A handful of dataset YAML files are parsed per process, so
# this never needs eviction; RFDETR._memoized_coco_categories is the closest existing precedent, but
# that one is a per-instance cache passed in by the caller because it is read from a method — this
# memo backs a free function called from detection/pose/facade entry points with no owning instance.
_yaml_mapping_cache: dict[tuple[str, int, int], tuple[dict[str, Any], str | None]] = {}


def _find_duplicate_class_declaration(
    root: yaml.MappingNode,
    original_pairs: dict[yaml.MappingNode, list[tuple[yaml.Node, yaml.Node]]],
    constructed_keys: dict[yaml.Node, Hashable],
) -> str | None:
    """Return a duplicate diagnostic for the effective class declaration.

    Args:
        root: Document root with YAML merges already applied.
        original_pairs: Mapping entries captured before PyYAML flattens merges.
        constructed_keys: Key values chosen by PyYAML during normal mapping construction.

    Returns:
        A diagnostic if a single contributing mapping repeats a class declaration, otherwise None.
    """
    import yaml

    def mapping_entries(node: yaml.Node) -> Iterator[list[tuple[yaml.Node, yaml.Node]]]:
        """Yield original entries for a mapping and its merge sources once."""
        pending = [node]
        visited: set[yaml.MappingNode] = set()
        while pending:
            current = pending.pop()
            if not isinstance(current, yaml.MappingNode) or current in visited:
                continue
            visited.add(current)
            pairs = original_pairs.get(current, [])
            yield pairs
            for key, source in pairs:
                if key.tag == "tag:yaml.org,2002:merge":
                    if isinstance(source, yaml.SequenceNode):
                        pending.extend(source.value)
                    else:
                        pending.append(source)

    for entry in reversed(root.value):
        if constructed_keys.get(entry[0]) == "names":
            break
    else:
        return None

    # Flattening preserves pair identity even when two declarations alias both nodes.
    for pairs in mapping_entries(root):
        if any(pair is entry for pair in pairs):
            if sum(constructed_keys.get(key) == "names" for key, _ in pairs) > 1:
                return "Duplicate 'names' declaration"
            break

    for pairs in mapping_entries(entry[1]):
        seen: set[Hashable] = set()
        for key, _ in pairs:
            if key not in constructed_keys:
                continue
            class_key = constructed_keys[key]
            if class_key in seen:
                return f"Duplicate class key {class_key!r} in 'names'"
            seen.add(class_key)
    return None


def _load_yaml_mapping(yaml_path: Path, *, check_names: bool = True) -> dict[str, Any]:
    """Load a YAML file and require a mapping root.

    Training calls this multiple times per ``RFDETR.train()`` invocation (num_classes alignment,
    keypoint schema inference, test-split resolution, ...) for the same ``data.yaml``. The parsed
    mapping is memoized by resolved path plus file mtime/size so repeat calls in one process skip
    reparsing; each caller gets its own deep copy so mutating the return value can never corrupt the
    cached entry for a later caller.

    Args:
        yaml_path: Path to a YAML data file.
        check_names: Raise on duplicate class keys. Split discovery only needs paths and uses False.

    Returns:
        Parsed YAML mapping.

    Raises:
        ValueError: If the YAML root is not a mapping or class keys are repeated.
        OSError: If the file cannot be read.

    Example:
        >>> import tempfile
        >>> path = Path(tempfile.mkdtemp()) / "data.yaml"
        >>> _ = path.write_text("names: [person]\\nkpt_shape: [1, 3]\\n", encoding="utf-8")
        >>> sorted(_load_yaml_mapping(path))
        ['kpt_shape', 'names']
    """
    resolved_path = Path(yaml_path).resolve()
    file_stat = resolved_path.stat()
    cache_key = (str(resolved_path), file_stat.st_mtime_ns, file_stat.st_size)
    cached = _yaml_mapping_cache.get(cache_key)
    if cached is None:
        import yaml

        original_pairs: dict[yaml.MappingNode, list[tuple[yaml.Node, yaml.Node]]] = {}
        constructed_keys: dict[yaml.Node, Hashable] = {}

        class _ClassDeclarationLoader(yaml.SafeLoader):
            """Observe declarations without changing PyYAML's construction order."""

            def flatten_mapping(self, node: yaml.MappingNode) -> None:
                """Remember each mapping's own pairs before PyYAML inserts its donors."""
                if node not in original_pairs:
                    original_pairs[node] = list(node.value)
                super().flatten_mapping(node)

            def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Hashable, Any]:
                """Retain the actual keys before PyYAML clears its per-document cache."""
                mapping = super().construct_mapping(node, deep=deep)
                # Converting keys ahead of the normal traversal can cache the wrong
                # value when an earlier mapping changes the tag of a shared alias.
                constructed_keys.update((key, self.constructed_objects[key]) for key, _ in node.value)
                return mapping

        with resolved_path.open(encoding="utf-8") as file:
            loader = _ClassDeclarationLoader(file)
            try:
                root = loader.get_single_node()
                data = loader.construct_document(root) if root is not None else None
            finally:
                loader.dispose()
        if not isinstance(data, dict):
            raise ValueError(f"Expected mapping in data file {str(yaml_path)!r}, got {type(data).__name__}.")
        duplicate = (
            _find_duplicate_class_declaration(root, original_pairs, constructed_keys)
            if isinstance(root, yaml.MappingNode)
            else None
        )
        cached = _yaml_mapping_cache[cache_key] = (data, duplicate)

    data, duplicate = cached
    if check_names and duplicate is not None:
        raise ValueError(f"{duplicate} in data file {str(yaml_path)!r}.")
    return copy.deepcopy(data)


def _ascii_digit_key(key: Any) -> int | None:
    """Parse a YAML mapping key as an ASCII-digit integer, or return ``None``.

    Non-ASCII digit characters (e.g. superscript ``'²'``, fullwidth ``'１'``, Arabic-Indic
    ``'١'``) satisfy ``str.isdigit()`` but are rejected here: ``int()`` either raises on them
    (superscripts) or silently accepts a visually different numbering scheme (fullwidth, Arabic-Indic),
    neither of which is a YOLO-YAML author's intended plain integer key.

    Args:
        key: Raw YAML mapping key (typically an ``int`` or ``str``).

    Returns:
        The parsed integer when ``key`` stringifies to ASCII digits only, otherwise ``None``.

    Example:
        >>> _ascii_digit_key(0)
        0
        >>> _ascii_digit_key("00")
        0
        >>> _ascii_digit_key("²") is None
        True
    """
    key_str = str(key)
    if key_str.isascii() and key_str.isdigit():
        return int(key_str)
    return None


def _extract_yolo_class_names_from_data(data: dict[str, Any], data_file: Path) -> list[str]:
    """Extract contiguous YOLO class names from parsed YAML data."""
    names = data.get("names")
    if isinstance(names, dict):
        names_by_id: dict[int, Any] = {}
        for key, name in names.items():
            numeric_key = _ascii_digit_key(key)
            if numeric_key is not None:
                names_by_id[numeric_key] = name

        sorted_ids = sorted(names_by_id)
        if not sorted_ids or sorted_ids != list(range(len(sorted_ids))) or len(names_by_id) != len(names):
            # Distinct YAML keys can still collide after numeric conversion, e.g. 0 and "00".
            raise ValueError(
                "Unsupported 'names' mapping in data file "
                f"{str(data_file)!r}: expected integer keys 0..N-1 with no gaps and no distinct "
                "keys colliding on the same numeric ID."
            )
        return [str(names_by_id[idx]) for idx in sorted_ids]
    if isinstance(names, list):
        if not names:
            raise ValueError(
                f"Unsupported 'names' list in data file {str(data_file)!r}: expected at least one class name."
            )
        return [str(name) for name in names]
    raise ValueError(f"Expected 'names' to be a list or dict in {str(data_file)!r}, got {type(names).__name__}.")
