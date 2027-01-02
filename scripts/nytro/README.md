# Experimental Nytro CPU evaluation

This opt-in experiment accelerates the greedy matcher and the precision, recall and F1 sweep. It leaves inference, training gradients and the separate COCO AP evaluator alone. The kernel file is Nytro DSL input. Compile it with the CLI, never import the source as Python.

Run from the repository root in a Python environment with RF-DETR evaluation and test dependencies. Tested with CPython 3.12 on Apple Silicon. Clang and Python headers are required.

```bash
python -m pip install nytro==3.1.0 z3-solver
mkdir -p build/nytro-src
cp scripts/nytro/_nytro_eval.py.in build/nytro-src/_nytro_eval.py
nytro build build/nytro-src/_nytro_eval.py --backend c --out-dir build/nytro \
    --python-include "$(python -c 'import sysconfig; print(sysconfig.get_path("include"))')"
b=build/nytro/_nytro_eval
nytro-check "$b.pyrcert" --pyvir "$b.pyvir" --smt "$b.smt2" --smt-solver z3 --require-external
export PYTHONPATH="$PWD/build/nytro:$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export RFDETR_NYTRO=1
python -m pytest -o addopts= -q tests/evaluation/test_{evaluation,f1_sweep,nytro}.py
```

Batches larger than 128 images are accumulated in blocks before concatenation.

Set the flag before starting Python. Explicit opt-in requires a successfully built module on the import path. To disable, unset RFDETR_NYTRO and restart the Python process. Rebuild after any kernel changes.

The matching path accepts aligned, contiguous, finite float32 IoUs, a bool crowd vector and threshold 0.5. Each dimension must be 1 to 65,536. State values are 0 for available, 1 for reusable crowd and 2 for claimed. The wrapper supplies private zeroed output buffers. First maximum wins. The F1 path uses float64 rates, processes at most 16,384 class-threshold cells per block for grids of up to one million cells, and preserves NumPy sorting and threshold semantics. Other supported input cases use the existing code. Run parity tests on each target.
