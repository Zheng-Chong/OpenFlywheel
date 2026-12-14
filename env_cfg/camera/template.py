GEMINI_345LG = {
    "resolution": (640, 480),
    "focal_length": 10.0,
    "horizontal_aperture": 22.212,
    "vertical_aperture": 14.266,
    "clipping_range": (0.005, 10.0),
}
THIRD_VIEW = {
    "resolution": (640, 480),
    "focal_length": 13.0,
    "horizontal_aperture": 20.955,
    "vertical_aperture": 15.71625,
    "clipping_range": (0.005, 10.0),
}
D435 = {
    "resolution": (640, 480),
    "focal_length": 13.0,
    "horizontal_aperture": 20.955,
    "vertical_aperture": 15.71625,
    "clipping_range": (0.0001, 10.0),
}
LARGE_D435 = {
    "resolution": (640, 480),
    "focal_length": 16.95,
    "horizontal_aperture": 20.955,
    "vertical_aperture": 15.716,
    "clipping_range": (0.005, 10.0),
}
# Unitree G1-D head stereo eye at the 640x480-per-eye stream mode: checkerboard fx ~279.5 px (~98 x 81 deg); the real
# lens adds <2% radial distortion at the edges, not modelled. The lens sits inside the head shell (face plate and chin
# within 100 mm, chest from 128 mm): the 10 cm near plane hides the shell, as the real view does
G1D_HEAD = {
    "resolution": (640, 480),
    "focal_length": 10.0,
    "horizontal_aperture": 22.898,
    "vertical_aperture": 17.174,
    "clipping_range": (0.1, 10.0),
}
# Unitree Dex1-1 (camera version) wrist RGB at the 640x480 stream mode: ChArUco-calibrated real working-range (0.2-0.4 m
# autofocus) mean fx ~298 px (~94 x 78 deg, from sq382j L 299.7 / R 295.6 px); the real principal point is up to 17 px
# off centre and autofocus shifts fx across distance, neither modelled. A held cup's wall passes ~2 cm from the lens, so
# the near plane is 1 cm; the solid lens bezel (open on the real camera) is hidden in robot_config/g1d.py.
DEX1_RGB = {
    "resolution": (640, 480),
    "focal_length": 10.0,
    "horizontal_aperture": 21.477,
    "vertical_aperture": 16.107,
    "clipping_range": (0.01, 10.0),
}
# Calibrated cameras of the G1-D real-robot calibration asset (Assets/Robots/g1d_calib/camera_setup_ours.json):
# checkerboard K plus the identified wrist autofocus delta (fx valid at 0.2-0.4 m); the principal point is set
# through the aperture offsets (camera_manager.py); distortion is not modelled (compare with undistorted frames).
G1D_CALIB_HEAD_LEFT = {  # fx 279.32, fy 279.875, cx 314.997, cy 234.187 px
    "resolution": (640, 480),
    "focal_length": 10.0,
    "horizontal_aperture": 22.91279,
    "vertical_aperture": 17.15051,
    "horizontal_aperture_offset": 0.17911,
    "vertical_aperture_offset": -0.20770,
    "clipping_range": (0.1, 10.0),
}
G1D_CALIB_HEAD_RIGHT = {  # fx 279.752, fy 280.389, cx 311.974, cy 246.287 px
    "resolution": (640, 480),
    "focal_length": 10.0,
    "horizontal_aperture": 22.87741,
    "vertical_aperture": 17.11907,
    "horizontal_aperture_offset": 0.28690,
    "vertical_aperture_offset": 0.22422,
    "clipping_range": (0.1, 10.0),
}
G1D_CALIB_LEFT_WRIST = {  # fx 299.745, fy 300.017, cx 310.859, cy 234.759 px
    "resolution": (640, 480),
    "focal_length": 10.0,
    "horizontal_aperture": 21.35148,
    "vertical_aperture": 15.99909,
    "horizontal_aperture_offset": 0.30496,
    "vertical_aperture_offset": -0.17469,
    "clipping_range": (0.01, 10.0),
}
G1D_CALIB_RIGHT_WRIST = {  # fx 295.645, fy 296.737, cx 337.668, cy 257.357 px
    "resolution": (640, 480),
    "focal_length": 10.0,
    "horizontal_aperture": 21.64758,
    "vertical_aperture": 16.17594,
    "horizontal_aperture_offset": -0.59761,
    "vertical_aperture_offset": 0.58493,
    "clipping_range": (0.01, 10.0),
}
PINHOLE = {"position": (0.0, 0.0, 0.0), "orientation": (1.0, 0.0, 0.0, 0.0)}
