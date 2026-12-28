"""Pure NumPy/Shapely/SciPy geometry helpers for reward predicate evaluation.

No Isaac Sim, Omni, or PyTorch runtime dependency is required.
"""

from __future__ import annotations

import numpy as np
from shapely.geometry import Polygon

_PLANE_INDEX_MAP: dict[str, tuple[int, int]] = {
    "xy": (0, 1),
    "xz": (0, 2),
    "yz": (1, 2),
}


def to_numpy_array(value) -> np.ndarray:
    """Convert a NumPy array, list, or torch-like tensor to a NumPy array."""
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        return np.asarray(value.numpy())
    return np.asarray(value)


def to_vec3(value) -> np.ndarray:
    """Return a 1D float64 vector containing the first 3 components."""
    return np.asarray(value, dtype=float).reshape(-1)[:3]


def to_quat4(value) -> np.ndarray:
    """Return a 1D float64 vector containing the first 4 quaternion components."""
    return np.asarray(value, dtype=float).reshape(-1)[:4]


def concat_pose7(pos, rot) -> np.ndarray:
    """Concatenate position (xyz) and quaternion (4) into a 7-element float64 array."""
    return np.concatenate([to_vec3(pos), to_quat4(rot)])


def points_in_local_bbox(points_env: np.ndarray, bbox_info: dict, z_threshold: float = 0.0) -> np.ndarray:
    """Return boolean mask of points lying inside an oriented local bounding box above ``z_threshold``."""
    points_local = (points_env - bbox_info["pos"]) @ bbox_info["R"]

    bbox_min = bbox_info["bbox_min"]
    bbox_max = bbox_info["bbox_max"]

    in_bbox_mask = np.all(
        (points_local >= bbox_min) & (points_local <= bbox_max),
        axis=1,
    )
    z_valid_mask = (points_local[:, 2] - bbox_min[2]) >= z_threshold
    return in_bbox_mask & z_valid_mask


def small_component_mask_xy(
    points_xy: np.ndarray,
    connect_radius: float,
    min_component_size: int,
) -> tuple[np.ndarray, int, list[int]]:
    """Build connected components on XY points using a k-d tree + union-find.

    Components with size < ``min_component_size`` are flagged as scattered artifacts.
    """
    n = len(points_xy)
    small_mask = np.zeros(n, dtype=bool)
    if n == 0:
        return small_mask, 0, []

    parent = list(range(n))
    comp_size = [1] * n

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    if connect_radius >= 0:
        from scipy.spatial import cKDTree

        tree = cKDTree(points_xy)
        for a, b in tree.query_pairs(r=float(connect_radius)):
            ra, rb = _find(a), _find(b)
            if ra == rb:
                continue
            if comp_size[ra] < comp_size[rb]:
                ra, rb = rb, ra
            parent[rb] = ra
            comp_size[ra] += comp_size[rb]

    roots = np.fromiter((_find(i) for i in range(n)), dtype=np.intp, count=n)
    sizes_arr = np.asarray(comp_size, dtype=np.intp)
    uniq_roots = np.unique(roots)
    component_sizes = [int(sizes_arr[r]) for r in uniq_roots]
    small_mask = sizes_arr[roots] < min_component_size
    return small_mask, len(component_sizes), component_sizes


def axis_plane_indices(project_plane: str) -> tuple[int, int] | None:
    """Map plane name ('xy', 'xz', 'yz') to coordinate index pair, or None if invalid."""
    return _PLANE_INDEX_MAP.get(str(project_plane).lower(), None)


def project_vector_to_plane(vec: np.ndarray, plane_idx: tuple[int, int] | None) -> np.ndarray | None:
    """Project a 3D vector onto the plane selected by ``plane_idx`` and normalize it."""
    if plane_idx is None:
        return vec
    projected = np.zeros(3, dtype=float)
    projected[plane_idx[0]] = vec[plane_idx[0]]
    projected[plane_idx[1]] = vec[plane_idx[1]]
    norm = np.linalg.norm(projected)
    if norm < 1e-8:
        return None
    return projected / norm


def quad_polygon_from_xy(points_xy: np.ndarray) -> Polygon:
    """Sort 2D quadrilateral corners by polar angle around centroid and return a Shapely Polygon."""
    pts = np.asarray(points_xy, dtype=float)
    center = np.mean(pts, axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    return Polygon(pts[np.argsort(angles)])


def rect_polygon_from_points_or_bounds(
    rect_points=None,
    rect_bounds=None,
) -> tuple[Polygon | None, str | None]:
    """Construct a rectangular XY Shapely Polygon from 4 corner points or [x_min, y_min, x_max, y_max] bounds.

    Returns ``(polygon, error_message)``. When valid, ``error_message`` is None.
    """
    if rect_points is not None:
        try:
            rect_xy = np.asarray(rect_points, dtype=float).reshape(-1, 2)
        except Exception:
            try:
                rect_xy = np.asarray(rect_points, dtype=float).reshape(-1, 3)[:, :2]
            except Exception:
                return None, "Invalid rect_points for is_A_bbox_cover_rect_region check."
        if rect_xy.shape[0] != 4:
            return None, "rect_points should contain exactly 4 rectangle corners for is_A_bbox_cover_rect_region check."
        return quad_polygon_from_xy(rect_xy), None
    if rect_bounds is not None:
        try:
            x_min, y_min, x_max, y_max = np.asarray(rect_bounds, dtype=float).reshape(-1)
        except Exception:
            return None, "Invalid rect_bounds for is_A_bbox_cover_rect_region check."
        return (
            Polygon(
                [
                    [x_min, y_min],
                    [x_max, y_min],
                    [x_max, y_max],
                    [x_min, y_max],
                ]
            ),
            None,
        )
    return None, "Either rect_points or rect_bounds must be provided for is_A_bbox_cover_rect_region check."


def quaternion_world_axis(quat, axis: str) -> np.ndarray | None:
    """Extract normalized world-frame X or Y axis vector from a wxyz quaternion, or None if degenerate."""
    q = to_numpy_array(quat).astype(float, copy=False).reshape(-1)[:4]
    norm = np.linalg.norm(q)
    if norm < 1e-8:
        return None
    w, x, y, z = q / norm
    if axis == "x":
        axis_world = np.array([1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)])
    elif axis == "y":
        axis_world = np.array([2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + w * x)])
    else:
        raise ValueError(f"axis must be 'x' or 'y', got {axis!r}")
    return axis_world / (np.linalg.norm(axis_world) + 1e-8)
