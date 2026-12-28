"""Lidars and where the robots carry them (env/lidar_manager). A robot has none unless its robot yml says so, e.g.
`lidar: mid360`. Simulation only, not calibrated against a real unit."""

# Livox MID-360, numbers from its manual. `scan`: Livox's own pattern, the azimuth and elevation (deg) of 800,000 rays
# that take 4 s and then start over (github.com/Livox-SDK/livox_laser_simulation, scan_mode/mid360.csv at cf76414, MIT,
# LICENSE.livox_laser_simulation).
MID360 = {
    "scan": "mid360_scan.npz",
    "points_per_s": 200_000,
    "points_per_frame": 20_000,
    "lines": 4,
    "range_m": (0.1, 70.0),
    "range_noise_m": 0.02,  # 1 sigma
    "angle_noise_deg": 0.15,  # 1 sigma
}

# (robot_name, lidar) -> the link it is fixed to and its pose there.
# G1-D: in the head, upside down, leaning 2.3 deg forward as the `mid360` frame of Unitree's G1 URDF; the light comes
# from 13 mm inside the tip of the dome in the head mesh, as the manual draws it. To be measured on the real robot. The
# simulated light passes whatever is within 5 cm of it, so the dome (2 cm) is no obstacle and the head shell is.
MOUNTS = {
    ("g1d_wuji_hand2_1_with_glove", "mid360"): {
        "lidar": MID360,
        "link": "torso_link",
        "position": (0.0003635, 0.0, 0.3979),
        "rotation": (180.0, 2.3258, 0.0),  # deg, about x, then y
    },
}
