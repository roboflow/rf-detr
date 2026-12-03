# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Private helpers for the multi-camera keypoint cookbooks (camera pose, rig calibration).

Nothing here is public API: the cookbooks in ``docs/cookbooks/`` import it so they do not each carry a copy of the
camera model, the covariance weighting rows, the statistics (``common``), the perspective-n-point solver (``pnp``) and
the Panoptic readers (``panoptic``).
"""
