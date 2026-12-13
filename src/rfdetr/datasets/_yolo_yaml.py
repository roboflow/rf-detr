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


def _find_duplicate_class_declaration(loader: yaml.SafeLoader, root: yaml.Node) -> str | None:
    """Return the first duplicate declaration error for the effective names mapping, without deduplicating it.

    Args:
        loader: Safe loader that composed the document.
        root: Unconstructed document root.

    Returns:
        A diagnostic if a single contributing mapping repeats a class declaration, otherwise None.
    """
    import yaml

    # Flattening root merges can also mutate a donor that is an alias of the names mapping.
    original_pairs: dict[yaml.MappingNode, list[tuple[yaml.Node, yaml.Node]]] = {}

    def mapping_entries(node: yaml.Node) -> Iterator[list[tuple[yaml.Node, yaml.Node]]]:
        """Yield each mapping and its merge sources once, without traversing unrelated metadata."""
        pending = [node]
        visited: set[yaml.Node] = set()
        while pending:
            current = pending.pop()
            if not isinstance(current, yaml.MappingNode) or current in visited:
                continue
            visited.add(current)
            if current not in original_pairs:
                original_pairs[current] = list(current.value)
            pairs = original_pairs[current]
            yield pairs
            for key, source in pairs:
                if key.tag == "tag:yaml.org,2002:merge":
                    if isinstance(source, yaml.SequenceNode):
                        pending.extend(source.value)
                    else:
                        pending.append(source)

    def is_names(key: yaml.Node) -> bool:
        """Identify the names key using the same string conversion as the safe constructor."""
        return key.tag == "tag:yaml.org,2002:str" and loader.construct_object(key) == "names"

    if not isinstance(root, yaml.MappingNode):
        return None

    root_entries = list(mapping_entries(root))
    loader.flatten_mapping(root)
    for entry in reversed(root.value):
        if is_names(entry[0]):
            break
    else:
        return None

    # PyYAML moves the original pairs when flattening merges. Two declarations can
    # alias both nodes, so only the pair itself identifies the winning declaration.
    for pairs in root_entries:
        if any(pair is entry for pair in pairs):
            if sum(is_names(field) for field, _ in pairs) > 1:
                return "Duplicate 'names' declaration"
            break

    names = entry[1]
    for pairs in mapping_entries(names):
        seen: set[Hashable] = set()
        for key, _ in pairs:
            if key.tag == "tag:yaml.org,2002:merge":
                continue
            # SafeConstructor treats a YAML value-tagged key as a string when flattening its mapping.
            if key.tag == "tag:yaml.org,2002:value":
                key = copy.copy(key)
                key.tag = "tag:yaml.org,2002:str"
            class_key = loader.construct_object(key)
            if isinstance(class_key, Hashable):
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

        with resolved_path.open(encoding="utf-8") as file:
            loader = yaml.SafeLoader(file)
            try:
                root = loader.get_single_node()
                duplicate = _find_duplicate_class_declaration(loader, root) if root is not None else None
                data = loader.construct_document(root) if root is not None else None
            finally:
                loader.dispose()
        if not isinstance(data, dict):
            raise ValueError(f"Expected mapping in data file {str(yaml_path)!r}, got {type(data).__name__}.")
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
        return [str(name) for name in names]
    raise ValueError(f"Expected 'names' to be a list or dict in {str(data_file)!r}, got {type(names).__name__}.")
