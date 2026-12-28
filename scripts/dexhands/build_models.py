"""Build three complete G1-D variants from pinned, unmodified manufacturer hand URDFs.

No real hardware connection. Wrist transforms are explicit simulation designs,
not claims about bolt compatibility or measured TCP calibration.
"""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import struct
import xml.etree.ElementTree as ET

from bridge_flange import (
    SHARPA_ADAPTER_FLANGE_MASS_KG,
    SHARPA_ADAPTER_FLANGE_OFFSET_M,
    SHARPA_ADAPTER_FLANGE_TOTAL_HEIGHT_M,
    WUJI_BRIDGE_FLANGE_MASS_KG,
    WUJI_BRIDGE_FLANGE_THICKNESS_M,
    build_bridge_flange_stl,
    build_sharpa_adapter_flange_stls,
)
from kinematics import fk
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
MODELS = (
    "g1d_wuji_hand2_1",
    "g1d_wuji_hand2_2",
    "g1d_wuji_hand2_1_with_glove",
    "g1d_wuji_hand2_2_with_glove",
    "g1d_sharpa_wave",
    "g1d_sharpa_wave_w01_se",
)
SHARPA_W01_SE_HOUSING_RGBA = "0.016 0.017 0.019 1"
SHARPA_W01_SE_JOINT_RGBA = "0.68 0.70 0.73 1"
SHARPA_W01_SE_ELASTOMER_RGBA = "0.015 0.016 0.018 1"
SHARPA_W01_SE_LED_CYAN_RGBA = "0.04 0.76 1.00 1"
SHARPA_W01_SE_LED_GREEN_RGBA = "0.08 0.96 0.24 1"
SHARPA_W01_SE_LED_BLUE_RGBA = "0.10 0.42 1.00 1"
SHARPA_W01_SE_NOMINAL_SPECS = {
    "finish": "matte_black",
    "dimensions_mm": [208, 90, 50],
    "weight_kg": 1.3,
    "active_dof_per_hand": 22,
    "max_payload_kg": 24,
    "grip_force_n": 90,
    "fingertip_force_n": 12,
    "max_operating_hz": 2,
    "tactile_resolution": "60x60",
    "tactile_fps": 30,
    "tactile_raw_image_output": False,
    "tactile_inference_mode": "on_board",
}
PINS = {
    "wuji-description": "5c4dfa16917355d073e2e1d7e3d03897b6cf9508",
    "sharpa-models": "0d19cac602f46456b819e4b6a2c09a74982c9a3e",
    "sharpa-tacmap": "e4f8827407e15625368ef0b9cf5a72c44304e16b",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def wuji_spec(model):
    rest = model.removeprefix("g1d_wuji_")
    for suffix in ("_with_glove", "_with_cover"):
        if rest.endswith(suffix):
            return rest.removesuffix(suffix), suffix
    return rest, ""


def is_sharpa_model(model):
    return "sharpa_wave" in model


def is_sharpa_w01_se(model):
    return model == "g1d_sharpa_wave_w01_se"


_STL_DTYPE = np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")])


def _stl_connected_components(vertices):
    """Group STL triangles into connected components via quantized shared vertices (no scipy needed)."""
    n_tris = len(vertices)
    q = np.round(vertices.reshape(-1, 3) * 1e5).astype(np.int64)
    _, inv = np.unique(q, axis=0, return_inverse=True)
    tris = inv.reshape(n_tris, 3)
    num_v = int(inv.max()) + 1
    parent = list(range(num_v))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, c in tris:
        ra, rb, rc = find(int(a)), find(int(b)), find(int(c))
        if ra != rb:
            parent[rb] = ra
        if ra != rc:
            parent[rc] = ra
    roots = np.fromiter((find(i) for i in range(num_v)), dtype=np.int64, count=num_v)
    return roots[tris[:, 0]]


def _triangles_to_stl_records(tri_verts):
    """Pack an (N, 3, 3) float array into binary STL records with unit face normals."""
    v = np.asarray(tri_verts, dtype=np.float32)
    e1 = v[:, 1] - v[:, 0]
    e2 = v[:, 2] - v[:, 0]
    normals = np.cross(e1, e2)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, np.where(norms > 1e-12, norms, 1.0))
    records = np.zeros(len(v), dtype=_STL_DTYPE)
    records["n"] = normals
    records["v"] = v.reshape(len(v), 9)
    return records


def _build_box_stl_records(xmin, xmax, ymin, ymax, zmin, zmax):
    """Build a watertight 12-triangle axis-aligned box STL for micro-LED lenses."""
    c = np.array(
        [
            [xmin, ymin, zmin],
            [xmax, ymin, zmin],
            [xmax, ymax, zmin],
            [xmin, ymax, zmin],
            [xmin, ymin, zmax],
            [xmax, ymin, zmax],
            [xmax, ymax, zmax],
            [xmin, ymax, zmax],
        ],
        dtype=np.float32,
    )
    faces = [
        (0, 2, 1),
        (0, 3, 2),  # -z
        (4, 5, 6),
        (4, 6, 7),  # +z
        (0, 1, 5),
        (0, 5, 4),  # -y
        (2, 3, 7),
        (2, 7, 6),  # +y
        (0, 4, 7),
        (0, 7, 3),  # -x
        (1, 2, 6),
        (1, 6, 5),  # +x
    ]
    return _triangles_to_stl_records(c[np.array(faces)])


def _build_dorsal_led_ring_records(palm_vertices, center_yz=(0.0, 0.04575), r_in=0.0089, r_out=0.0106, segments=64):
    """Build a flush 3D glowing cyan annulus seated in the official dorsal CAD groove of *_hand_C_MC."""
    pts = palm_vertices.reshape(-1, 3)
    cy, cz = center_yz
    dy = pts[:, 1] - cy
    dz = pts[:, 2] - cz
    r = np.sqrt(dy**2 + dz**2)
    # Fit a smooth local quadratic x(dy, dz) to the dorsal outer surface right around the official groove.
    sur = (pts[:, 0] < -0.020) & (r >= 0.0108) & (r <= 0.0155)
    assert int(sur.sum()) >= 12, "Expected dorsal surface samples around Sharpa LED ring groove"
    y_s, z_s, x_s = dy[sur], dz[sur], pts[sur, 0]
    A = np.column_stack([np.ones_like(y_s), y_s, z_s, y_s**2, y_s * z_s, z_s**2])
    coef, *_ = np.linalg.lstsq(A, x_s, rcond=None)

    def x_surf(yy, zz):
        return coef[0] + coef[1] * yy + coef[2] * zz + coef[3] * yy**2 + coef[4] * yy * zz + coef[5] * zz**2

    angles = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    tris = []
    # Front (dorsal, -x) sits 0.22 mm proud of the shell for crisp oblique visibility; back embeds 1.2 mm into groove.
    for i in range(segments):
        a0, a1 = angles[i], angles[(i + 1) % segments]
        pts_ring = []
        for rad in (r_in, r_out):
            for ang in (a0, a1):
                yy, zz = rad * np.cos(ang), rad * np.sin(ang)
                xs = float(x_surf(yy, zz))
                pts_ring.append(
                    (
                        np.array([xs - 0.00022, cy + yy, cz + zz], dtype=np.float32),
                        np.array([xs + 0.00120, cy + yy, cz + zz], dtype=np.float32),
                    )
                )
        (fi0, bi0), (fi1, bi1), (fo0, bo0), (fo1, bo1) = pts_ring
        # Dorsal front face (-x normal), back face (+x normal), inner & outer rims
        tris.extend(
            [
                (fi0, fo0, fo1),
                (fi0, fo1, fi1),
                (bi0, bo1, bo0),
                (bi0, bi1, bo1),
                (fo0, bo0, bo1),
                (fo0, bo1, fo1),
                (fi0, fi1, bi1),
                (fi0, bi1, bi0),
            ]
        )
    return _triangles_to_stl_records(np.array(tris, dtype=np.float32))


def _sharpa_w01_se_silver_face_mask(link_name, vertices, tri_comp):
    """Select link-frame triangles belonging to machined-silver hardware on W01 SE.

    Uses exact CAD connected components for PIP/DIP/thumb-IP hinge drums so the dorsal phalanx
    housing stays continuous matte black while side circular caps and palmar hinges render silver,
    and isolates the CNC silver palm knuckle forks flanking the matte-black 4-finger MCP cores.
    """
    centroids = vertices.mean(axis=1)
    x, y, z = centroids[:, 0], centroids[:, 1], centroids[:, 2]
    is_left = link_name.startswith("left_")
    mask = np.zeros(len(vertices), dtype=bool)

    comp_stats = {}
    for cid in np.unique(tri_comp):
        sel = tri_comp == cid
        pts = vertices[sel].reshape(-1, 3)
        comp_stats[int(cid)] = (pts.min(axis=0), pts.max(axis=0), int(sel.sum()))

    if link_name.endswith("_thumb_PP"):
        for cid, (mn, _mx, _cnt) in comp_stats.items():
            if mn[0] >= 0.030:
                mask[tri_comp == cid] = True
        return mask
    if link_name.endswith("_MP"):
        for cid, (mn, _mx, _cnt) in comp_stats.items():
            if mn[0] >= 0.020:
                mask[tri_comp == cid] = True
        return mask
    if link_name.endswith("_PP"):
        # CAD PIP silver drum (comp x_max >= 53 mm, excluding its inner dorsal rib) + PIP pin (x_max >= 55 mm)
        # + thin proximal silver collar ring at the MCP base (all vertices x <= 11.8 mm).
        dorsal_z = z if is_left else -z
        xmax_tri = vertices[:, :, 0].max(axis=1)
        for cid, (_mn, mx, _cnt) in comp_stats.items():
            if mx[0] >= 0.055:
                mask[tri_comp == cid] = True
            elif mx[0] >= 0.053:
                in_drum = (tri_comp == cid) & (x >= 0.0385) & ~((x < 0.0458) & (dorsal_z > 0.0045))
                mask[in_drum] = True
        mask[xmax_tri <= 0.0118] = True
        return mask
    if link_name.endswith("_hand_C_MC"):
        for cid, (mn, _mx, cnt) in comp_stats.items():
            if cnt < 500 and mn[2] > 0.085:
                mask[tri_comp == cid] = True
        y_l = y if is_left else -y
        zmin = vertices[:, :, 2].min(axis=1)
        xmin = vertices[:, :, 0].min(axis=1)
        in_prong_y = (
            (y_l < -0.0360) | ((y_l > -0.0245) & (y_l < -0.0155)) | ((y_l > -0.0045) & (y_l < 0.0045)) | (y_l > 0.0158)
        )
        valley_z = np.where(y_l < -0.020, 0.0925, np.where(y_l < 0.0, 0.0955, 0.0898))
        prong_top = in_prong_y & (zmin >= valley_z - 0.0003)
        prong_palmar_cheek = in_prong_y & (x > -0.0020) & (xmin > -0.0030) & (zmin >= valley_z - 0.0065)
        mask[prong_top | prong_palmar_cheek] = True
        return mask
    if link_name.endswith("_pinky_MC"):
        for cid, (_mn, _mx, cnt) in comp_stats.items():
            if cnt < 300:
                mask[tri_comp == cid] = True
        z_norm = vertices[:, :, 2] if is_left else -vertices[:, :, 2]
        mask[z_norm.max(axis=1) <= 0.0018] = True
        return mask
    return None


def _write_binary_stl(path, records):
    header = b"OpenFlywheel Sharpa W01 SE split visual STL".ljust(80, b"\x00")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + struct.pack("<I", len(records)) + records.tobytes())


def _append_visual_part(link, template_vis, vis_name, rel_path, rgba):
    new_vis = copy.deepcopy(template_vis)
    new_vis.set("name", vis_name)
    new_vis.find("geometry/mesh").set("filename", rel_path)
    material = new_vis.find("material")
    if material is None:
        material = ET.SubElement(new_vis, "material", name=f"{link.get('name')}_{vis_name}")
    else:
        material.set("name", f"{link.get('name')}_{vis_name}")
    color = material.find("color")
    if color is None:
        color = ET.SubElement(material, "color")
    color.set("rgba", rgba)
    link.append(new_vis)


def apply_sharpa_w01_se_colors(hand_root, destination=None):
    """Recolor Sharpa Wave W01 visuals to match real W01 SE hardware appearance.

    - Matte black phalanx/palm housing (`*_DP` / `*_thumb_DP` remain continuous matte black so their
      dorsal hoods cover the DIP/thumb-IP silver hinge drums from behind)
    - Machined CNC silver PIP/DIP/thumb-IP hinge drums, thumb CMC/MCP joints, and palm MCP forks
      flanking matte-black 4-finger MCP cores
    - Deep matte black fingertip elastomers
    - Emissive dorsal cyan LED ring (`*_hand_C_MC`) and palmar PIP green / DIP blue status LEDs
    """
    split_cache = {}
    split_suffixes = ("_PP", "_MP", "_hand_C_MC", "_pinky_MC")
    for link in hand_root.findall("link"):
        name = link.get("name", "")
        is_left = name.startswith("left_")
        side = "left" if is_left else "right"
        if destination is not None and name.endswith("_hand_flange"):
            body_rel = Path("meshes") / "adapter" / f"sharpa_to_g1d_flange_{side}_body.STL"
            screws_rel = Path("meshes") / "adapter" / f"sharpa_to_g1d_flange_{side}_screws.STL"
            build_sharpa_adapter_flange_stls(destination / body_rel, destination / screws_rel, side=side)
            inertial = link.find("inertial")
            if inertial is None:
                inertial = ET.SubElement(link, "inertial")
            inertial.clear()
            ET.SubElement(inertial, "origin", xyz="0 0 -0.001", rpy="0 0 0")
            ET.SubElement(inertial, "mass", value=f"{SHARPA_ADAPTER_FLANGE_MASS_KG:.6f}")
            ET.SubElement(
                inertial,
                "inertia",
                ixx="1.6e-05",
                ixy="0",
                ixz="0",
                iyy="1.6e-05",
                iyz="0",
                izz="2.6e-05",
            )
            template_vis = link.find("visual")
            if template_vis is None:
                template_vis = ET.Element("visual")
                ET.SubElement(template_vis, "origin", xyz="0 0 0", rpy="0 0 0")
                ET.SubElement(ET.SubElement(template_vis, "geometry"), "mesh", filename=body_rel.as_posix())
            for old_vis in list(link.findall("visual")):
                link.remove(old_vis)
            for old_col in list(link.findall("collision")):
                link.remove(old_col)
            _append_visual_part(
                link, template_vis, "visual_black_shell", body_rel.as_posix(), SHARPA_W01_SE_HOUSING_RGBA
            )
            _append_visual_part(
                link, template_vis, "visual_silver_joint", screws_rel.as_posix(), SHARPA_W01_SE_JOINT_RGBA
            )
            col = ET.SubElement(link, "collision")
            ET.SubElement(col, "origin", xyz="0 0 0", rpy="0 0 0")
            ET.SubElement(ET.SubElement(col, "geometry"), "mesh", filename=body_rel.as_posix())
            continue
        if destination is not None and any(name.endswith(s) for s in split_suffixes):
            vis = link.find("visual")
            mesh_el = vis.find("geometry/mesh") if vis is not None else None
            if mesh_el is not None:
                rel_orig = Path(mesh_el.get("filename"))
                role = (
                    "thumb_PP"
                    if name.endswith("_thumb_PP")
                    else (
                        "hand_C_MC"
                        if name.endswith("_hand_C_MC")
                        else ("pinky_MC" if name.endswith("_pinky_MC") else name.rsplit("_", 1)[-1])
                    )
                )
                cache_key = (rel_orig.as_posix(), "left" if is_left else "right", role)
                if cache_key not in split_cache:
                    raw = (destination / rel_orig).read_bytes()
                    tri_count = struct.unpack("<I", raw[80:84])[0]
                    records = np.frombuffer(raw[84 : 84 + tri_count * 50], dtype=_STL_DTYPE)
                    verts = records["v"].reshape(tri_count, 3, 3)
                    tri_comp = _stl_connected_components(verts)
                    mask = _sharpa_w01_se_silver_face_mask(name, verts, tri_comp)
                    assert mask is not None and int(mask.sum()) > 0 and int((~mask).sum()) > 0, name
                    black_rel = rel_orig.with_name(rel_orig.stem + "_black_shell.STL")
                    silver_rel = rel_orig.with_name(rel_orig.stem + "_silver_joint.STL")
                    _write_binary_stl(destination / black_rel, records[~mask])
                    _write_binary_stl(destination / silver_rel, records[mask])
                    extras = []
                    if role == "hand_C_MC":
                        led_rel = rel_orig.with_name(rel_orig.stem + "_led_cyan.STL")
                        _write_binary_stl(destination / led_rel, _build_dorsal_led_ring_records(verts))
                        extras.append(("visual_led_cyan", led_rel.as_posix(), SHARPA_W01_SE_LED_CYAN_RGBA))
                    elif role == "PP":
                        # Tiny palmar green status LED nestled in the PIP hinge recess.
                        led_rel = rel_orig.with_name(rel_orig.stem + "_led_green.STL")
                        z0, z1 = (-0.00745, -0.00635) if is_left else (0.00635, 0.00745)
                        _write_binary_stl(
                            destination / led_rel,
                            _build_box_stl_records(0.0402, 0.0418, -0.0010, 0.0010, z0, z1),
                        )
                        extras.append(("visual_led_green", led_rel.as_posix(), SHARPA_W01_SE_LED_GREEN_RGBA))
                    elif role == "MP":
                        # Tiny palmar blue status LED nestled in the DIP hinge recess.
                        led_rel = rel_orig.with_name(rel_orig.stem + "_led_blue.STL")
                        _write_binary_stl(
                            destination / led_rel,
                            _build_box_stl_records(0.0276, 0.0292, 0.00525, 0.00635, -0.0010, 0.0010),
                        )
                        extras.append(("visual_led_blue", led_rel.as_posix(), SHARPA_W01_SE_LED_BLUE_RGBA))
                    split_cache[cache_key] = (black_rel.as_posix(), silver_rel.as_posix(), extras)
                black_posix, silver_posix, extras = split_cache[cache_key]
                link.remove(vis)
                _append_visual_part(link, vis, "visual_black_shell", black_posix, SHARPA_W01_SE_HOUSING_RGBA)
                _append_visual_part(link, vis, "visual_silver_joint", silver_posix, SHARPA_W01_SE_JOINT_RGBA)
                for vis_name, rel_path, rgba in extras:
                    _append_visual_part(link, vis, vis_name, rel_path, rgba)
                continue
        if name.endswith("_elastomer"):
            rgba = SHARPA_W01_SE_ELASTOMER_RGBA
        elif name.endswith(("_thumb_CMC_VL", "_thumb_MCP_VL")):
            rgba = SHARPA_W01_SE_JOINT_RGBA
        else:
            rgba = SHARPA_W01_SE_HOUSING_RGBA
        for visual in link.findall("visual"):
            material = visual.find("material")
            if material is None:
                material = ET.SubElement(visual, "material", name=f"{name}_w01_se")
            color = material.find("color")
            if color is None:
                color = ET.SubElement(material, "color")
            color.set("rgba", rgba)


def hand_path(vendor, model, side):
    if is_sharpa_model(model):
        return vendor / "sharpa-models/wave_01" / (side + "_sharpa_wave") / (side + "_sharpa_wave_with_flange.urdf")
    rev, variant = wuji_spec(model)
    return vendor / "wuji-description/hand2" / rev / "body/urdf" / (side + variant + ".urdf")


def mesh_path(urdf, filename):
    return urdf.parent / (filename.split("/", 3)[3] if filename.startswith("package://") else filename)


def copy_meshes(root, source, destination, group, inputs):
    for mesh in root.iter("mesh"):
        original = mesh_path(source, mesh.get("filename")).resolve()
        sha = digest(original)
        # Digest prefix avoids silently overwriting same-named left/right meshes.
        relative = Path("meshes") / group / ("m_" + sha[:12] + "_" + original.name)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copyfile(original, target)
        mesh.set("filename", relative.as_posix())
        inputs[str(original)] = sha


def add_mobile_base(robot):
    """Mount the chassis on virtual planar joints (x, y, yaw) and drop wheel colliders, matching g1d_mobile."""
    for link in robot.findall("link"):
        if link.get("name", "").endswith("Wheel_Link"):
            for collision in list(link.findall("collision")):
                link.remove(collision)
    inertial = (
        '<inertial><origin xyz="0 0 0" rpy="0 0 0"/><mass value="0.01"/>'
        '<inertia ixx="1e-6" ixy="0" ixz="0" iyy="1e-6" iyz="0" izz="1e-6"/></inertial>'
    )
    chain = [
        ("base_world", None),
        ("base_x_link", ("base_x_joint", "prismatic", "1 0 0")),
        ("base_y_link", ("base_y_joint", "prismatic", "0 1 0")),
        ("AGV_link", ("base_yaw_joint", "revolute", "0 0 1")),
    ]
    for i, (child, joint) in enumerate(chain):
        if child != "AGV_link":
            robot.insert(i, ET.fromstring(f'<link name="{child}">{inertial}</link>'))
        if joint:
            name, kind, axis = joint
            limit = 1000.0 if kind == "prismatic" else 10000.0
            robot.append(
                ET.fromstring(
                    f'<joint name="{name}" type="{kind}"><parent link="{chain[i - 1][0]}"/><child link="{child}"/>'
                    f'<origin xyz="0 0 0" rpy="0 0 0"/><axis xyz="{axis}"/>'
                    f'<limit lower="{-limit}" upper="{limit}" effort="1e4" velocity="10"/></joint>'
                )
            )


def build(vendor, out, model, usd_audit):
    destination = out / model
    destination.mkdir(parents=True, exist_ok=False)
    base = ROOT / "real2sim/robot/g1d_v4/g1_d_full_dex1_v4.urdf"
    robot = ET.parse(base).getroot()
    robot.set("name", model)
    inputs = {str(base): digest(base)}
    for element in list(robot):
        if "dex1" in element.get("name", "").lower():
            robot.remove(element)
    for joint in robot.findall("joint"):
        if joint.get("name").endswith("Wheel_Joint"):
            joint.set("type", "fixed")
    add_mobile_base(robot)
    copy_meshes(robot, base, destination, "g1d", inputs)
    contract = {
        "model": model,
        "source_commits": PINS,
        "joint_unit": "rad",
        "length_unit": "m",
        "mount_status": "simulation_candidate_not_measured",
        "physical_calibration": "pending",
        "hand_source_preservation": "links, joint axes/origins/limits, mass/inertia and mesh bytes preserved",
        "hands": {},
        "collision_exclusions": [],
        "tactile": {},
        "forbidden_runtime_interfaces": ["DDS", "real_camera", "hardware_SDK"],
    }
    sharpa = is_sharpa_model(model)
    sharpa_se = is_sharpa_w01_se(model)
    if sharpa_se:
        contract["hardware_variant"] = "W01 SE"
        contract["finish"] = "matte_black"
        contract["appearance_override"] = {
            "housing_rgba": SHARPA_W01_SE_HOUSING_RGBA,
            "joint_rgba": SHARPA_W01_SE_JOINT_RGBA,
            "elastomer_rgba": SHARPA_W01_SE_ELASTOMER_RGBA,
            "led_cyan_rgba": SHARPA_W01_SE_LED_CYAN_RGBA,
            "led_green_rgba": SHARPA_W01_SE_LED_GREEN_RGBA,
            "led_blue_rgba": SHARPA_W01_SE_LED_BLUE_RGBA,
            "source": (
                "pinned official wave_01 geometry refined to real W01 SE photos: continuous matte black dorsal "
                "phalanx shells, CAD-separated CNC silver hinge drums and palm MCP forks flanking matte black "
                "MCP cores, deep matte black silicone tips, dorsal cyan LED ring, and palmar PIP/DIP status LEDs"
            ),
        }
        contract["adapter_flange"] = {
            "name": "sharp_to_G1D_adapter_flange",
            "source": "sharp_flange.stp (ZW3D, AP214, 133 faces)",
            "total_height_m": SHARPA_ADAPTER_FLANGE_TOTAL_HEIGHT_M,
            "net_wrist_extension_m": SHARPA_ADAPTER_FLANGE_OFFSET_M,
            "mass_kg": SHARPA_ADAPTER_FLANGE_MASS_KG,
            "radial_screws": 6,
        }
        contract["nominal_hardware_specs"] = dict(SHARPA_W01_SE_NOMINAL_SPECS)
    for side in ("left", "right"):
        source = hand_path(vendor, model, side)
        hand = ET.parse(source).getroot()
        inputs[str(source)] = digest(source)
        children = {j.find("child").get("link") for j in hand.findall("joint")}
        mount = (set(link.get("name") for link in hand.findall("link")) - children).pop()
        joint_names = [j.get("name") for j in hand.findall("joint") if j.get("type") != "fixed"]
        limits = {
            j.get("name"): {k: float(v) for k, v in j.find("limit").attrib.items()}
            for j in hand.findall("joint")
            if j.get("type") != "fixed"
        }
        copy_meshes(hand, source, destination, side, inputs)
        if sharpa_se:
            apply_sharpa_w01_se_colors(hand, destination=destination)
        for item in hand:
            if item.tag in ("link", "joint", "material"):
                robot.append(copy.deepcopy(item))
        # Official Unitree palm reference includes the ±3 mm lateral offsets.
        flange_thickness = (
            SHARPA_ADAPTER_FLANGE_OFFSET_M if sharpa_se else (0.0 if sharpa else WUJI_BRIDGE_FLANGE_THICKNESS_M)
        )
        xyz = [0.0415 + flange_thickness, 0.003 if side == "left" else -0.003, 0.0]
        if sharpa:
            # Hand +Z -> wrist +X; the two palm normals point toward the other arm.
            rpy = [-np.pi / 2, 0.0, -np.pi / 2] if side == "left" else [np.pi / 2, 0.0, np.pi / 2]
        else:
            # Wuji fingers extend along hand -Z. Align hand +X (index /
            # thumb side) with wrist +Z, and positive finger flexion toward
            # the other hand. The previous [pi, pi/2, 0] aligned extension
            # but inverted both palm normal and thumb side by 180 degrees.
            rpy = [0.0, -np.pi / 2, 0.0]
        if sharpa_se:
            contract["collision_exclusions"].append([side + "_wrist_yaw_link", mount])
            contract["collision_exclusions"].append([mount, side + "_hand_wrist"])
        if flange_thickness > 0.0 and not sharpa:
            flange_rel = Path("meshes") / "adapter" / f"wuji_bridge_flange_{int(round(flange_thickness * 1000))}mm.STL"
            flange_target = destination / flange_rel
            if not flange_target.exists():
                build_bridge_flange_stl(flange_target, thickness_m=flange_thickness)
            flange_link_name = f"{side}_wuji_bridge_flange"
            flange_link = ET.SubElement(robot, "link", name=flange_link_name)
            flange_inertial = ET.SubElement(flange_link, "inertial")
            ET.SubElement(flange_inertial, "origin", xyz=f"0 0 {flange_thickness * 0.5:.6f}", rpy="0 0 0")
            ET.SubElement(flange_inertial, "mass", value=f"{WUJI_BRIDGE_FLANGE_MASS_KG:.6f}")
            ET.SubElement(
                flange_inertial,
                "inertia",
                ixx="1.2e-05",
                ixy="0",
                ixz="0",
                iyy="1.2e-05",
                iyz="0",
                izz="2.0e-05",
            )
            flange_vis = ET.SubElement(flange_link, "visual", name=f"{flange_link_name}_visual")
            ET.SubElement(flange_vis, "origin", xyz="0 0 0", rpy="0 0 0")
            ET.SubElement(ET.SubElement(flange_vis, "geometry"), "mesh", filename=flange_rel.as_posix())
            flange_mat = ET.SubElement(flange_vis, "material", name=f"{flange_link_name}_white")
            ET.SubElement(flange_mat, "color", rgba="0.93 0.93 0.91 1")
            flange_col = ET.SubElement(flange_link, "collision")
            ET.SubElement(flange_col, "origin", xyz="0 0 0", rpy="0 0 0")
            ET.SubElement(ET.SubElement(flange_col, "geometry"), "mesh", filename=flange_rel.as_posix())
            flange_joint = ET.SubElement(robot, "joint", name=f"{side}_wuji_bridge_flange_joint", type="fixed")
            ET.SubElement(flange_joint, "parent", link=side + "_wrist_yaw_link")
            ET.SubElement(flange_joint, "child", link=flange_link_name)
            # Flange STL spans z in [0, H] where z=0 mates with {l,r}_mount and z=H mates with wrist_yaw_link.
            ET.SubElement(flange_joint, "origin", xyz=" ".join(map(str, xyz)), rpy=" ".join(map(str, rpy)))
            contract["collision_exclusions"].append([side + "_wrist_yaw_link", flange_link_name])
            contract["collision_exclusions"].append([flange_link_name, mount])
        joint = ET.SubElement(robot, "joint", name=side + "_dexhand_mount", type="fixed")
        ET.SubElement(joint, "parent", link=side + "_wrist_yaw_link")
        ET.SubElement(joint, "child", link=mount)
        ET.SubElement(joint, "origin", xyz=" ".join(map(str, xyz)), rpy=" ".join(map(str, rpy)))
        if sharpa:
            mjcf = source.with_suffix(".xml")
        else:
            _, variant = wuji_spec(model)
            mjcf = source.parent.parent / "mjcf" / (side + variant + ".xml")
        xml = ET.parse(mjcf).getroot()
        inputs[str(mjcf)] = digest(mjcf)
        exclusions = [list(p.attrib.values()) for p in xml.findall("contact/exclude")]
        # Sharpa's fixed-link elastomer belongs to its distal rigid body after
        # fixed-joint merge; only that same-body pair is filtered when unmerged.
        if sharpa:
            exclusions += [
                [side + "_" + finger + "_DP", side + "_" + finger + "_elastomer"]
                for finger in ("thumb", "index", "middle", "ring", "pinky")
            ]
        contract["collision_exclusions"] += exclusions
        dynamics = {
            p.get("joint"): {k: float(v) for k, v in p.attrib.items() if k in ("kp", "kv")}
            for p in xml.findall("actuator/position")
        }
        contract["hands"][side] = {
            "root": mount,
            "joints": joint_names,
            "limits": limits,
            "mount_xyz_m": xyz,
            "mount_rpy_rad": rpy,
            "bridge_flange_thickness_m": flange_thickness,
            "configured_mass_kg": sum(
                float(link.find("inertial/mass").get("value"))
                for link in hand.findall("link")
                if link.find("inertial/mass") is not None
            ),
            "mjcf_position_gains": dynamics,
            "vendor_urdf": str(source.relative_to(vendor)),
        }
        contract["presentation_pose"] = "mechanical_zero_not_natural_open"
        contract["mount_orientation_contract"] = "thumb_side_up_and_positive_index_flexion_inward"
        tactile_frames = [
            link.get("name")
            for link in hand.findall("link")
            if link.get("name").endswith("_elastomer" if sharpa else "_tip_sensor_frame")
        ]
        tactile_entry = {
            "frames": tactile_frames,
            "mode": "official_tacmap_depth"
            if sharpa
            else ("simulation_contact_probe_only" if "hand2_2" in model else "no_tip_sensor_in_vendor_model"),
            "real_sensor_calibration": "not_available",
            "force_source": (
                "PhysX contact force, separate from geometric depth; never convert depth to N without a calibrated law"
            ),
        }
        if sharpa_se:
            tactile_entry["hardware_tactile_spec"] = "60x60@30fps_onboard_only"
        contract["tactile"][side] = tactile_entry
    poses = fk(robot)
    names = [link.get("name") for link in robot.findall("link")]
    assert len(names) == len(set(names))
    assert all(a in poses and b in poses for a, b in contract["collision_exclusions"])
    contract["action_layout"] = [
        s + "_" + kind
        for s in ("left", "right")
        for kind in ("arm_7_rad", "hand_" + str(len(contract["hands"][s]["joints"])) + "_rad")
    ]
    contract["action_dimension"] = 14 + sum(len(h["joints"]) for h in contract["hands"].values())
    contract["optional_body_commands"] = {"waist_joint_state": 2, "lift_joint_state": 1}
    import sys

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from env.robot_manager.robot_config._g1d_bake import bake_g1d_body_appearance

    bake_g1d_body_appearance(robot, destination)
    ET.indent(robot)
    ET.ElementTree(robot).write(destination / "robot.urdf", encoding="utf-8", xml_declaration=True)
    for side, data in usd_audit[model].items():
        for first, targets in data["filtered_pairs"].items():
            contract["collision_exclusions"] += [[first, Path(t).name] for t in targets]
    contract["collision_exclusions"] = sorted(set(tuple(sorted(pair)) for pair in contract["collision_exclusions"]))
    assert all(a in poses and b in poses for a, b in contract["collision_exclusions"])
    save(destination / "model_contract.json", contract)
    save(destination / "vendor_dynamics.json", usd_audit[model])
    for side in ("left", "right"):
        arm = [
            side + "_" + suffix
            for suffix in (
                "shoulder_pitch_joint",
                "shoulder_roll_joint",
                "shoulder_yaw_joint",
                "elbow_joint",
                "wrist_roll_joint",
                "wrist_pitch_joint",
                "wrist_yaw_joint",
            )
        ]
        cfg = {
            "urdf_path": "./robot.urdf",
            "ee_joints": side + "_wrist_yaw_joint",
            "ee_link": contract["hands"][side]["root"],
            "ee_type": "hand",
            "base_link": "torso_link",
            "arm_joints_name": arm,
            "gripper_joints_name": contract["hands"][side]["joints"],
            "save_gripper_joints_name": contract["hands"][side]["joints"],
            "gripper_move": {},
            "gripper_bias": 0.0,
            "gripper_scale": [0.0, 1.0],
            "camera": [
                c
                for c in yaml.safe_load((ROOT / "scripts/g1d/left_robot_config.yml").read_text())["camera"]
                if c["link"] == "head_link"
            ]
            if side == "left"
            else [],
        }
        save(destination / (side + "_robot_config.yml"), cfg)
    save(destination / "input_sha256.json", inputs)
    save(
        destination / "sha256.json",
        {str(p.relative_to(destination)): digest(p) for p in sorted(destination.rglob("*")) if p.is_file()},
    )
    return {
        "model": model,
        "urdf_sha256": digest(destination / "robot.urdf"),
        "links": len(poses),
        "hand_dof": [len(h["joints"]) for h in contract["hands"].values()],
        "action_dimension": contract["action_dimension"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vendor", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--usd-audit", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    args = parser.parse_args()
    audit = json.loads(args.usd_audit.read_text())
    manifest = json.loads(args.source_manifest.read_text())
    for repository, commit in PINS.items():
        if manifest[repository]["commit"] != commit:
            raise ValueError(f"Unexpected source commit for {repository}")
        for filename, expected in manifest[repository]["files"].items():
            source = args.vendor / repository / filename
            if not source.is_file() or digest(source) != expected:
                raise ValueError(f"Missing or modified manufacturer input: {repository}/{filename}")
    save(
        args.output / "build_results.json",
        [build(args.vendor.resolve(), args.output.resolve(), model, audit) for model in MODELS],
    )


if __name__ == "__main__":
    main()
