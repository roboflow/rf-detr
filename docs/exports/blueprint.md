---
description: How RF-DETR's export pipeline is put together, and the step-by-step recipe for adding a new export format as an Exporter subclass with its own configuration and registry entry.
---

# Add a New Export Format

!!! tip "Key Takeaways"

    - Every export format is an `Exporter` subclass built from its own configuration dataclass
    - `RFDETR.export()` is a facade: it prepares one `ExportGraph` and hands it to the exporter the registry names
    - The registry is plain data, so a format can be refused or its install hint printed before its dependency is imported
    - Adding a format touches its own package, the registry, the metadata `ExportFormat` literal, and `pyproject.toml` — never the base class
    - This is an in-tree contribution recipe, not a plugin API: there is no public `register()` hook

This page describes how the export pipeline is assembled and what it takes to add a format to it. If you only want to export a model, read [Export RF-DETR Model](index.md) instead — everything here is internal API.

!!! warning "Internal API"

    Every module named on this page except `RFDETR.export()` is internal. Modules with a leading underscore (`rfdetr.export._onnx`, `rfdetr.export._coreml`, …) carry no stability guarantee, and `rfdetr.export.base` and `rfdetr.export.registry` are equally free to change between releases. The contract described here is a contributor's contract, not a public extension point.

## The pipeline

One export is a short sequence of steps. Everything before `prepare_export_graph` needs no forward pass, so that is where a check belongs whenever it needs only the request or the installed packages.

```text
RFDETR.export(format=..., **kwargs)
  |
  |-- prepare.validate_batch_size / registry.normalize_format                 (no model work yet)
  |-- backend, dynamic_batch, in-place and shape checks                        (no exporter imported yet)
  |-- registry.resolve_exporter                     -> ExporterClass
  |-- ExporterClass.build_config(**kwargs)           -> MyFormatConfig     (other formats' knobs dropped)
  |-- ExporterClass(config)                          -> exporter           (configuration and notes validated)
  |-- ExporterClass.check_dependencies()                                   (missing packages reported)
  |-- exporter.check_environment()                                         (what the configuration needs of them)
  |-- metadata_from_model(self, ...)                 -> ExportMetadata     (prediction semantics)
  |-- prepare.prepare_export_graph(model, ...)       -> ExportGraph        (forward pass + attached metadata)
  \-- exporter(graph)                                -> Path to artifact   (both checks again, then _convert + metadata hooks)

RFDETRInference(artifact)
  \-- registry.resolve_runtime_loader(format)       -> load_export_runtime (lazy runtime loading)
```

**What the user asked for** and **what the model looks like** are kept apart on purpose. The configuration carries the first, `ExportGraph` carries the second, and an exporter is the only place they meet. That is what makes a format testable without a real model: most of the export test suite builds a throwaway `ExportGraph` and never traces anything.

### `prepare_export_graph` — the format-independent half

`rfdetr.export.prepare.prepare_export_graph` does the graph-shaping work every format needs, once:

- freezes each DINOv2 backbone's position embeddings to the export shape, so antialiased bicubic interpolation (which has no ONNX symbolic) stays out of the traced graph
- builds the example input the converter traces with
- wraps the backbone when `backbone_only=True`
- resolves input/output names and the dynamic-axes mapping
- runs one forward pass, so a broken graph fails here rather than inside a third-party converter
- moves everything to CPU, where every converter traces

It returns a frozen `ExportGraph` with `model`, `input_tensors`, `input_names`, `output_names`, `dynamic_axes`, `shape`, `backbone_only`, and optional `metadata`.

`RFDETR.export()` captures inference metadata from the source model with `metadata_from_model` and passes it to `prepare_export_graph` to attach. This metadata records the requested format and prediction semantics. The exporter adapts it to the final artifact's interface. Exporters that support user `notes` embed them separately.

### `registry.py` — data, not imports

Every format sits behind an optional dependency (ONNX's is `rfdetr[onnx]`), and none of them may be imported by `import rfdetr`. So the registry stores the *dotted path* of each exporter class rather than the class itself, and only `resolve_exporter()` imports it:

```python
REGISTRY: Mapping[str, ExporterEntry] = {
    "onnx": ExporterEntry("rfdetr.export._onnx.exporter", "OnnxExporter", "onnx", "ONNX", supports_dynamic_batch=True),
    # ...
}
```

An entry also carries the user-facing `label`, the `pip_extra` named in the missing-dependency message, `supports_dynamic_batch`, and `dynamic_batch_reason`. These fields are available before import so `reject_unsupported_dynamic_batch()` can refuse a request in the format's own words before loading a heavy dependency. `tests/export/core/test_registry.py` checks the registry key and `label` against the exporter's `format` and `display_name`, and checks that `supports_dynamic_batch` and `dynamic_batch_reason` match the class attributes.

`RUNTIME_LOADERS` maps every format key to its lazy `load_export_runtime(path, metadata, device, options)` function. `resolve_runtime_loader()` imports that function only when an artifact is opened. Keep this map in sync with `REGISTRY`; the registry tests check that every format has a callable loader.

### `base.py` — what every format gets for free

`rfdetr.export.base` names no format. It holds `ExportConfig`, the settings shared by all of them, `Exporter`, the abstract class they subclass, and a few format-independent helpers such as `serialize_notes`.

`Exporter.__call__` checks dependencies and enters export mode before `_convert`, then normalizes its result. It publishes inference metadata through two hooks when the graph carries metadata for that exporter's format.

- checks the format's packages (`check_dependencies`), then what the configuration needs of them (`check_environment`), so an exporter handed a graph directly fails the same way `RFDETR.export()` does
- switches the model into its export-friendly forward — exactly once, and idempotently, so a two-stage format composing another exporter stays safe
- normalizes whatever `_convert` returned into a `Path`
- calls `_metadata_artifacts(path)` for every final file that needs metadata
- calls `_metadata_for_artifact(metadata, path)` to adapt metadata when the format changes the exported interface
- writes metadata and logs the success line; a metadata-write failure warns while preserving the successfully converted artifact

`Exporter.__init__` validates the configuration against the class's declared capabilities, and checks that `notes` serialize for a format that embeds them, so an unsupported request is refused at construction.

Keep format-specific metadata behavior in the metadata hooks. Exporters that produce multiple final files or alter names, layout, or dtype override these hooks.

`RFDETR.export()` then calls `check_dependencies()`, so a missing package is reported too, and `check_environment()`, for a setting the installed packages or the host cannot build (TensorRT's `trt_version_compatible` without its lean runtime, or `trt_hardware_compatibility="ampere_plus"` on a GPU older than Ampere) — all before the caller pays for a full DINOv2 forward pass.

`ExportMetadata` (`src/rfdetr/export/_runtime/metadata.py`) rejects fields it does not know, so any new, removed, or redefined field bumps `SCHEMA_VERSION` and the `schema_version` literal with it.

`read_metadata` loads only its own schema version: for any other it raises a `ValueError` that names the `producer_version` that wrote the artifact and asks the user to upgrade rfdetr. There is no migration step between versions.

## Adding a format

Seven steps. None of them is an edit to `base.py`.

### 1. Write the configuration dataclass

It lives beside the exporter that reads it, subclasses `ExportConfig`, and declares only the knobs your format understands. A setting that does not apply should be impossible to pass, not silently ignored.

```python
# src/rfdetr/export/_myformat/exporter.py
from dataclasses import dataclass

from rfdetr.export.base import ExportConfig, Exporter


@dataclass(frozen=True, slots=True)
class MyFormatConfig(ExportConfig):
    """Settings for ``format="myformat"``.

    Attributes:
        precision: Storage precision of the written artifact.
    """

    precision: str | None = None
```

Keep it `frozen=True, slots=True` like the others: a configuration is a value, and nothing downstream should mutate it.

A setting that users pass to `RFDETR.export()` under a new keyword, such as `myformat_precision` below, also needs that keyword in `src/rfdetr/detr/_export.py`: add `myformat_precision: str | None = None` to the signature of `export()`, pass `myformat_precision=myformat_precision` to its `exporter_class.build_config(...)` call, and document it in the docstring. `export()` takes no `**kwargs`, so without the signature entry the call raises `TypeError`.

### 2. Write the exporter class

Subclass `Exporter[MyFormatConfig]`, declare your capabilities as class attributes, and implement `_convert`.

```python
class MyFormatExporter(Exporter[MyFormatConfig]):
    """Convert a prepared graph to MyFormat."""

    config_class = MyFormatConfig
    setting_names = {"precision": "myformat_precision"}
    format = "myformat"
    display_name = "MyFormat"
    supports_dynamic_batch = False
    dynamic_batch_reason = "(the graph bakes a fixed input shape). Export one model per batch size instead."
    supports_notes = False
    notes_reason = "MyFormat has no ONNX-style metadata slot"
    experimental = True
    experimental_note = "Upstream converter is unstable."
    pip_extra = "myformat"

    def _check_capabilities(self) -> None:
        """Refuse an unknown precision when the exporter is built, before the forward pass."""
        super()._check_capabilities()
        if self.config.precision not in (None, "float32", "float16"):
            raise ValueError(f"precision must be 'float32', 'float16', or None, got {self.config.precision!r}")

    @classmethod
    def check_dependencies(cls) -> None:
        """Report a missing converter before the forward pass; `RFDETR.export()` calls this."""
        _check_myformat_available()  # raises ImportError naming `pip install "rfdetr[myformat]"`

    def _convert(self, graph: ExportGraph) -> Path:
        """Write the artifact and return where it landed."""
        from rfdetr.export._myformat.converter import convert  # heavy optional dependency

        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"{self._export_name(backbone_only=graph.backbone_only)}.myf"
        convert(graph.model, graph.input_tensors, output_path, precision=self.config.precision)
        return output_path
```

`_export_name` above is your own helper, not something the base class hands you — step 3 shows what it should contain. Splitting `_convert` into small named steps the way the existing exporters do keeps each one testable on a throwaway graph.

The capability attributes:

| Attribute                | Meaning                                                                                         |
| ------------------------ | ----------------------------------------------------------------------------------------------- |
| `config_class`           | The dataclass `build_config()` instantiates                                                     |
| `setting_names`          | Your config's format-specific fields, mapped to the `RFDETR.export()` keyword each is read from |
| `format`                 | Canonical name, matching the registry key                                                       |
| `display_name`           | How the format is spelled in messages to users                                                  |
| `supports_dynamic_batch` | Whether a dynamic batch dimension can be baked in                                               |
| `dynamic_batch_reason`   | Why not, and what to do instead — shown when it cannot                                          |
| `supports_notes`         | Whether the artifact has a metadata slot for the user's `notes`                                 |
| `notes_reason`           | Which slot is missing, named in the dropped-`notes` warning                                     |
| `experimental`           | Whether constructing the exporter warns that the format is work-in-progress                     |
| `pip_extra`              | The `rfdetr[...]` extra that installs your dependencies                                         |

If your format needs validation the class attributes above cannot express — an unknown precision or quantization name (TFLite, OpenVINO, CoreML, Core AI), or TensorRT's dynamic-batch optimization-profile bounds (`opt_batch_size <= max_batch_size`, both present and integer) — override `_check_capabilities`, call `super()._check_capabilities()` first, and raise `ValueError` for your own rejections (distinct from the base class's `NotImplementedError` for an unsupported class-attribute capability).

Check each setting there, not where `_convert` first reads it: `_convert` runs only after the forward pass, and a two-stage format reads some settings only after its whole ONNX stage.

Four rules for `_convert`:

- **Import the heavy dependency inside a method, never at module scope of a file the registry might import early.** Raise `ImportError` with the exact `pip install "rfdetr[myformat]"` command; the other formats route this through a small `_check_<dep>_available()` helper so tests can monkeypatch one choke point. Wrap that helper in a `@classmethod` override of `check_dependencies` (keep it cheap: a metadata probe such as `rfdetr.utilities.package.is_installed`, or an import the conversion performs anyway; run the probes first and import only once they pass, so a refused request loads nothing, as TensorRT does before importing `onnx`), and never call `check_dependencies` yourself: `RFDETR.export()` runs it before the forward pass, and `Exporter.__call__` again before `_convert`. Calling the helper itself inside the conversion is fine where a public entry point skips `__call__`, as TFLite's `convert_onnx()` does. Never check dependencies in `__init__` or `_check_capabilities` — a TensorRT `dry_run` and the stubbed-converter tests construct exporters without them. A setting that needs more of the installed packages or the host than the packages' presence (TensorRT's lean runtime for `trt_version_compatible`, an Ampere or newer GPU for `"ampere_plus"`) goes in a `check_environment` override instead: it is an instance method, so it sees the configuration, and it runs right after `check_dependencies` at the same two places.
- **Refuse what only the graph shows first.** An output the converter cannot lower (LiteRT refuses the keypoint head this way on litert-torch below 0.12.0) is refused at the top of `_convert`, before any conversion work. Anything the configuration or the installed packages already decide belongs in the two hooks above instead. A refusal that needs the filesystem or has side effects (TensorRT's timing-cache preflight creates its directory and lock file) also goes at the top of `_convert`, before any conversion work, and again in any public entry point that bypasses `_convert`, as TensorRT's `build_engine` does.
- **Return the path, do not log the success line.** The base class does that, and doing it twice is how log output drifted between formats before.
- **Do not switch the model into export mode.** It already is — `__call__` did it.

### 3. Name the artifact through the shared helpers

`rfdetr.export._naming` owns filename precedence so the formats cannot drift apart:

```python
from rfdetr.export._naming import append_backbone_marker, resolve_export_stem


def _export_name(self, *, backbone_only: bool) -> str:
    """Resolve the artifact's filename stem."""
    stem, is_custom = resolve_export_stem(
        self.config.variant_name,
        self.config.output_name,
        default="backbone_model" if backbone_only else "inference_model",
    )
    if not is_custom and self.config.precision:
        stem = f"{stem}_{self.config.precision}"
    return append_backbone_marker(
        stem,
        backbone_only=backbone_only,
        named=bool(self.config.variant_name or self.config.output_name),
    )
```

`output_name` wins over `variant_name` wins over the default, and both inputs are sanitized against path traversal. `is_custom` tells you to suppress any precision or backend suffix you would otherwise append — the caller asked for that exact name. `append_backbone_marker` is not optional: without it a backbone-only export silently overwrites a full-detector export written under the same name.

### 4. Register export and prediction

```python
REGISTRY: Mapping[str, ExporterEntry] = {
    # ...
    "myformat": ExporterEntry(
        "rfdetr.export._myformat.exporter",
        "MyFormatExporter",
        "myformat",
        "MyFormat",
        dynamic_batch_reason="(the graph bakes a fixed input shape). Export one model per batch size instead.",
    ),
}

RUNTIME_LOADERS: Mapping[str, str] = {
    # Keep one lazy loader path for every REGISTRY format.
    "myformat": "rfdetr.export._myformat.inference:load_export_runtime",
}
```

`supports_dynamic_batch`, `label` and `dynamic_batch_reason` must match your class attributes exactly.

- Add one callable `load_export_runtime(path, metadata, device, options)` and its dotted path to `RUNTIME_LOADERS`; the registry tests check loader coverage, resolution and that signature. Its first statement passes `options` (`RFDETRInference(runtime_options=...)`) through `_runtime_options(label, options, accepted_keys)` from `rfdetr.export._runtime.adapters`, with no accepted keys unless your session loader already takes a setting worth exposing.
- Add the format name to the `ExportFormat` literal in `src/rfdetr/export/_runtime/metadata.py` as well: export metadata validates its `format` against that literal, so a name missing there cannot be recorded, and a registry test checks that the literal and `REGISTRY` list the same formats.
- Add a short spelling to `ALIASES` if one is worth having (`"trt"`, `"pte"`).
- Set `preimport` only if your format has an import-order hazard; TFLite is the one precedent, because TensorFlow must load before anything pulls in ONNX's C extension.

**Write the runtime loader.** Use `load_export_runtime` in `src/rfdetr/export/_onnx/inference.py` as the model: validate options before importing the optional runtime, select the requested device, check the artifact's input and output interface against the metadata, and return `ExportRuntime` from `src/rfdetr/export/_runtime/adapters.py`.

Supply these to `ExportRuntime`:

- `backend`: the format key.
- `metadata`.
- `session`: the loaded session.
- `device_policy`: a description of the device policy.
- `execute(batch)`: a callable returning raw outputs keyed by graph name or ordered by output index to match `metadata.outputs`.
- `device`: set it for the returned tensors (CPU by default).
- `borrowed_outputs=True`: keep it when the runtime reuses output buffers so the shared adapter copies them before the next call; ONNX returns owned arrays and uses `False`.

### 5. Add the dependency extra

Add `myformat = [...]` under `[project.optional-dependencies]` in `pyproject.toml`, matching the `pip_extra` you declared. The `ci-deps-resolution` workflow derives its matrix from that table, so the new extra is checked on every supported interpreter automatically.

### 6. Document the format

Add it to `RFDETR.export()`'s `format` docstring in `src/rfdetr/detr/_export.py` and to the user-facing export docs ([Overview](index.md), [Export Basics](basics.md), [Advanced Export](advanced.md)) — installation extra, a basic example, output files, and an `RFDETRInference` prediction snippet. Keep raw tensor examples clearly marked as advanced. Existing ONNX and TFLite NumPy reference helpers remain useful for dependency-light numerical checks and share raw execution with their adapters.

TensorRT and OpenVINO session loading and execution live in shared module-level functions. Their deprecated classes delegate to these functions for compatibility. Adapters call the functions directly, so removing the classes needs no runtime changes. CoreML and Core AI loaders use their vendor APIs directly.

### 7. Test it

Tests parametrized from `REGISTRY` automatically cover your format.

- In `tests/export/core/test_registry.py`, they check the capability mirrors and the dynamic-batch guard, which verifies that fixed-batch formats explain what to do instead.
- In `tests/export/api/test_validation.py`, they check that an exporter handed a graph directly runs `check_dependencies` before `_convert`.

Add your format to the configuration-type list in `TestBuildConfig` in `tests/export/core/test_registry.py` and to the per-format lists in `tests/export/api/test_validation.py` (`TestExportDependencyCheck` for its missing package, `TestExportWarningLocation` if constructing it warns, and `TestExportRejectsBeforeForwardPass` for each setting it validates). Write `tests/export/myformat/test_export.py` (in a package with an `__init__.py`) for filename resolution, the backbone marker, the missing-dependency message, and numerical parity against eager PyTorch if the runtime can be installed in CI.

Add a per-format adapter test class in `tests/export/runtime/test_adapter_contract.py`, following `TestONNXRuntimeAdapter`, to exercise device selection, metadata-to-output mapping, and output ownership through `load_runtime()` and `runtime.run()`.

Most of those need no real model: build a throwaway `ExportGraph` around a `MagicMock` the way `tests/export/executorch/test_export.py` does, and only the parity test has to trace anything.

## Patterns worth copying

### Two-stage formats

TFLite and TensorRT do not convert from PyTorch. They run an ONNX export first and convert its output, which means they must hand the ONNX stage a configuration rather than re-deriving one:

```python
from rfdetr.export._onnx.exporter import OnnxConfig, OnnxExporter


def onnx_stage(self) -> OnnxConfig:
    return OnnxConfig.derive(self, opset_version=self.opset_version)


def _convert(self, graph: ExportGraph) -> str:
    onnx_path = OnnxExporter(self.config.onnx_stage())(graph)
    return self.build_engine(str(onnx_path))
```

`OnnxConfig.derive` copies every shared setting, so the intermediate `.onnx` uses the same filename settings as a direct `format="onnx"` export and embeds any supplied `notes`.

The graph carries inference metadata for the final format, and the shared exporter publishes it only when that format matches the exporter. To load the intermediate directly with `RFDETRInference`, supply its ONNX inference metadata through `metadata=`.

Composing the ONNX exporter is safe because the export-mode switch in `__call__` is idempotent, and importing it at module scope is safe because loading `rfdetr.export._onnx.exporter` imports no ONNX package — it imports `onnx` inside the methods that use it, so TFLite can still load TensorFlow first. `TestExportDependencyCheck` in `tests/export/api/test_validation.py` pins that.

### Validating rather than copying a setting

`setting_names` covers the common case of copying a keyword across. Override `_format_settings` for what only the raw keywords show: a keyword that must be derived, one the configuration does not store (LiteRT's `quantization`), or a missing one that the configuration's default would hide. A value the configuration holds is validated in `_check_capabilities` instead (step 2). ExecuTorch overrides `_format_settings`, because an unresolved backend must be an error rather than a quiet `"xnnpack"` default:

```python
@classmethod
def _format_settings(cls, settings: Mapping[str, Any]) -> dict[str, Any]:
    backend = settings.get("backend")
    if backend is None:
        raise ValueError("format='executorch' requires a backend; none was resolved.")
    return {"backend": backend, "soc": settings.get("soc")}
```

### Worked example

`src/rfdetr/export/_openvino/exporter.py` is a compact complete exporter: config dataclass, lazy dependency import, name resolution, one setting translated into the converter's own flag, and a short `_convert` that only sequences those steps. Read that one before writing a new format.

## Known limitations

- **There is no plugin API.** `REGISTRY` is a module-level literal with no `register()` hook, so an external package cannot add a format without editing RF-DETR. Formats live in-tree because each one carries CI matrix entries, a dependency extra, and parity tests that only make sense inside the repository.
- **The capability mirror is test-enforced, not type-enforced.** Nothing but `tests/export/core/test_registry.py` stops a registry entry from disagreeing with the class it names.

## Next Steps

- [Export RF-DETR Model](index.md) — the user-facing export guide
- [Deploy a Trained RF-DETR Model](../learn/deploy.md) — deployment paths for exported artifacts
- [Migration Guide](../getting-started/migration.md) — what moved when the exporter classes landed
