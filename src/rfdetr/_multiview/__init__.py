# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Compare keypoint covariance weightings in the multi-camera cookbooks.

Purpose: Share calibration, data preparation, and pose estimation across the two demos. Scope: Private cookbook helpers
for calibrated and uncalibrated camera setups. Usage: Import the submodules directly. ``common`` holds the camera model,
covariance weightings, and paired     statistics. ``pnp`` fits a camera pose from known 3D joints. ``selfcal``
initializes and fits a rig from shared     2D keypoints. ``panoptic`` reads Panoptic data, caches predictions, and
associates keypoints with 3D bodies. Outputs: Pose and rig estimates, per-weighting errors, and per-camera prediction
archives. Failure: Camera projection and initialization require OpenCV, and pose fitting requires sufficient
correspondences. Used by: The camera-pose-from-people and rig-self-calibration notebooks in ``docs/cookbooks/``.
"""
