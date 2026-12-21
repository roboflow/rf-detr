# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""RF-DETR CLI package.

The ``rfdetr`` console script and ``python -m rfdetr`` both invoke :func:`main`, which runs
:class:`~rfdetr.training.cli.RFDETRCli` (Lightning CLI with jsonargparse).
"""

import sys

from rfdetr.utilities.package import is_installed

__all__ = ["main"]


def main() -> None:
    """Run the training CLI, loading its optional dependencies only when invoked."""
    if not is_installed("pytorch_lightning") or not is_installed("jsonargparse"):
        hint = 'Install the training CLI with pip install "rfdetr[train,cli]".'
        if sys.argv[1:] in (["-h"], ["--help"]):
            print(f"usage: rfdetr {{fit,validate,test,predict}} ...\n\n{hint}")
            return
        raise SystemExit(hint)

    from rfdetr.training.cli import main as training_main

    training_main()
