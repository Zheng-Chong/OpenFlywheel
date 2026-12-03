#!/usr/bin/env python3
"""Build desensitized procedural studio Room scenes for G1-D blocks benchmarks:
    - real2sim/scenes/blocks_studio      (Train / L0-L2 neutral studio)
    - real2sim/scenes/blocks_studio_alt  (L3 held-out OOD architectural studio)

Aligned strictly to Shenzhen lab workstation geometry (1.20 x 0.60 m tabletop, top_z = 0.75 m,
front edge y = -0.30 m in room frame -> world y = -0.60 m when placed at [0.0, -0.30, 0.0]),
compatible with env_cfg/robot/g1d_shenzhen_lab.yml and env/scene_manager/objects/room_overrides.py
(`appearance`, `table_lift`, `table_size`).

Built as a procedural Room USD (NOT Table(is_static=True), which skips apply_physics_material)
with an explicit tabletop PhysicsMaterial (staticFriction=0.5, dynamicFriction=0.4, restitution=0.0)
bound to Table/Colliders/top, and ZERO company Real2Sim assets or textures.

Usage:
    python scripts/scenes/build_blocks_studio.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCENES_DIR = ROOT / "real2sim" / "scenes"

TABLE = {
    "length": 1.20,
    "width": 0.60,
    "top_z": 0.75,
    "thick": 0.02,
}
LEGS = {
    "x": 0.48,
    "y": 0.0,
    "foot_front": -0.25,
    "foot_back": 0.25,
    "upper": [0.055, 0.045],
    "lower": [0.065, 0.055],
    "split_z": 0.45,
    "foot": [0.06, 0.035],
    "rail_h": 0.03,
}
TABLE_PHYSICS = {
    "static_friction": 0.5,
    "dynamic_friction": 0.4,
    "restitution": 0.0,
}

# Pure synthetic studio palettes (linear RGB, roughness, metallic) — zero company textures.
VARIANTS = {
    "blocks_studio": {
        "description": "Desensitized neutral matte studio aligned to Shenzhen 0.75 m desk geometry (Train / L0-L2)",
        "profile": "studio_train",
        "room_half_x": 3.2,
        "room_y_min": -3.2,
        "room_y_max": 1.4,
        "ceiling_z": 2.9,
        "materials": {
            "tabletop": ((0.62, 0.63, 0.61), 0.55, 0.0),
            "frame": ((0.72, 0.73, 0.72), 0.42, 0.2),
            "wall": ((0.64, 0.64, 0.62), 0.90, 0.0),
            "floor": ((0.35, 0.36, 0.37), 0.85, 0.0),
            "ceiling": ((0.82, 0.82, 0.80), 0.90, 0.0),
            "trim": ((0.22, 0.22, 0.23), 0.55, 0.1),
        },
        "lights": [
            {
                "name": "KeySoftbox",
                "pos": (0.0, -0.25, 2.75),
                "width": 1.6,
                "height": 0.8,
                "intensity": 3200.0,
                "temp": 6000.0,
            },
            {
                "name": "FillSoftbox",
                "pos": (0.0, -1.6, 2.75),
                "width": 1.4,
                "height": 0.6,
                "intensity": 1600.0,
                "temp": 5800.0,
            },
        ],
        "dome_intensity": 100.0,
        "dome_color": (0.96, 0.96, 0.98),
        "wall_slats": False,
    },
    "blocks_studio_alt": {
        "description": "Desensitized architectural studio with ribbed acoustic back wall (L3 held-out OOD)",
        "profile": "studio_ood",
        "room_half_x": 3.6,
        "room_y_min": -3.4,
        "room_y_max": 1.2,
        "ceiling_z": 3.0,
        "materials": {
            "tabletop": ((0.56, 0.58, 0.60), 0.48, 0.05),
            "frame": ((0.18, 0.19, 0.21), 0.40, 0.45),
            "wall": ((0.44, 0.49, 0.54), 0.85, 0.0),
            "floor": ((0.24, 0.26, 0.29), 0.65, 0.0),
            "ceiling": ((0.76, 0.78, 0.80), 0.88, 0.0),
            "trim": ((0.28, 0.31, 0.35), 0.50, 0.25),
        },
        "lights": [
            {
                "name": "LeftBayLight",
                "pos": (-0.9, -0.30, 2.85),
                "width": 1.0,
                "height": 0.6,
                "intensity": 3600.0,
                "temp": 5200.0,
            },
            {
                "name": "RightBayLight",
                "pos": (0.9, -0.45, 2.85),
                "width": 1.0,
                "height": 0.6,
                "intensity": 2800.0,
                "temp": 6800.0,
            },
        ],
        "dome_intensity": 90.0,
        "dome_color": (0.92, 0.95, 1.0),
        "wall_slats": True,
    },
}


def _fmt_vec3(v: tuple[float, float, float]) -> str:
    return f"({v[0]:.6g}, {v[1]:.6g}, {v[2]:.6g})"


def _fmt_vec2(v: tuple[float, float]) -> str:
    return f"({v[0]:.6g}, {v[1]:.6g})"


def _box_mesh_usda(
    name: str,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
    *,
    mat_path: str | None = None,
    phys_mat_path: str | None = None,
    collider: bool = False,
    uv_tile: float = 1.0,
    indent: str = "        ",
) -> str:
    """Return an ASCII USDA Mesh prim for an axis-aligned box with outward winding and metric UVs."""
    pts = [
        (x0, y0, z0),  # 0
        (x1, y0, z0),  # 1
        (x1, y1, z0),  # 2
        (x0, y1, z0),  # 3
        (x0, y0, z1),  # 4
        (x1, y0, z1),  # 5
        (x1, y1, z1),  # 6
        (x0, y1, z1),  # 7
    ]
    # 6 outward-facing quads (right-hand rule)
    faces = [
        (4, 5, 6, 7),  # +Z top
        (0, 3, 2, 1),  # -Z bottom
        (0, 1, 5, 4),  # -Y front
        (2, 3, 7, 6),  # +Y back
        (1, 2, 6, 5),  # +X right
        (3, 0, 4, 7),  # -X left
    ]
    dx, dy, dz = (x1 - x0) / uv_tile, (y1 - y0) / uv_tile, (z1 - z0) / uv_tile
    face_uvs = [
        ((0.0, 0.0), (dx, 0.0), (dx, dy), (0.0, dy)),  # +Z
        ((0.0, 0.0), (0.0, dy), (dx, dy), (dx, 0.0)),  # -Z
        ((0.0, 0.0), (dx, 0.0), (dx, dz), (0.0, dz)),  # -Y
        ((0.0, 0.0), (dx, 0.0), (dx, dz), (0.0, dz)),  # +Y
        ((0.0, 0.0), (dy, 0.0), (dy, dz), (0.0, dz)),  # +X
        ((0.0, 0.0), (dy, 0.0), (dy, dz), (0.0, dz)),  # -X
    ]
    face_normals = [
        (0.0, 0.0, 1.0),
        (0.0, 0.0, -1.0),
        (0.0, -1.0, 0.0),
        (0.0, 1.0, 0.0),
        (1.0, 0.0, 0.0),
        (-1.0, 0.0, 0.0),
    ]
    idx_flat = [i for f in faces for i in f]
    uv_flat = [uv for fuv in face_uvs for uv in fuv]
    norm_flat = [n for n in face_normals for _ in range(4)]

    schemas = []
    if collider:
        schemas.extend(["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"])
    if mat_path or phys_mat_path:
        schemas.append("MaterialBindingAPI")

    header = f'{indent}def Mesh "{name}"'
    if schemas:
        s_str = ", ".join(f'"{s}"' for s in schemas)
        header += f" (\n{indent}    prepend apiSchemas = [{s_str}]\n{indent})"
    lines = [header, f"{indent}{{"]
    sub = indent + "    "
    lines.append(f"{sub}float3[] extent = [{_fmt_vec3((x0, y0, z0))}, {_fmt_vec3((x1, y1, z1))}]")
    lines.append(f"{sub}int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]")
    lines.append(f"{sub}int[] faceVertexIndices = [{', '.join(str(i) for i in idx_flat)}]")
    lines.append(
        f"{sub}normal3f[] normals = [{', '.join(_fmt_vec3(n) for n in norm_flat)}] (\n"
        f'{sub}    interpolation = "faceVarying"\n'
        f"{sub})"
    )
    lines.append(f"{sub}point3f[] points = [{', '.join(_fmt_vec3(p) for p in pts)}]")
    if not collider:
        lines.append(
            f"{sub}texCoord2f[] primvars:st = [{', '.join(_fmt_vec2(u) for u in uv_flat)}] (\n"
            f'{sub}    interpolation = "faceVarying"\n'
            f"{sub})"
        )
    if mat_path:
        lines.append(f"{sub}rel material:binding = <{mat_path}>")
    if collider:
        lines.append(f'{sub}uniform token physics:approximation = "boundingCube"')
        lines.append(f'{sub}uniform token purpose = "guide"')
        lines.append(f'{sub}token visibility = "invisible"')
    if phys_mat_path:
        lines.append(
            f"{sub}rel material:binding:physics = <{phys_mat_path}> (\n"
            f'{sub}    bindMaterialAs = "weakerThanDescendants"\n'
            f"{sub})"
        )
    lines.append(f'{sub}uniform token subdivisionScheme = "none"')
    lines.append(f"{indent}}}")
    return "\n".join(lines)


def _preview_material_usda(
    root: str, name: str, rgb: tuple[float, float, float], roughness: float, metallic: float
) -> str:
    return "\n".join(
        [
            f'        def Material "{name}"',
            "        {",
            f"            token outputs:surface.connect = </{root}/Looks/{name}/Shader.outputs:surface>",
            '            def Shader "Shader"',
            "            {",
            '                uniform token info:id = "UsdPreviewSurface"',
            f"                color3f inputs:diffuseColor = {_fmt_vec3(rgb)}",
            f"                float inputs:metallic = {metallic:.4g}",
            f"                float inputs:roughness = {roughness:.4g}",
            "                token outputs:surface",
            "            }",
            "        }",
        ]
    )


def _physics_material_usda(name: str, static_f: float, dynamic_f: float, restitution: float) -> str:
    return "\n".join(
        [
            f'        def Material "{name}" (',
            '            prepend apiSchemas = ["PhysicsMaterialAPI", "PhysxMaterialAPI"]',
            "        )",
            "        {",
            f"            float physics:dynamicFriction = {dynamic_f:.4g}",
            f"            float physics:restitution = {restitution:.4g}",
            f"            float physics:staticFriction = {static_f:.4g}",
            '            token physxMaterial:frictionCombineMode = "average"',
            '            token physxMaterial:restitutionCombineMode = "average"',
            "        }",
        ]
    )


def _layer_header(default_prim: str) -> str:
    return "\n".join(
        [
            "#usda 1.0",
            "(",
            f'    defaultPrim = "{default_prim}"',
            "    kilogramsPerUnit = 1",
            "    metersPerUnit = 1",
            '    upAxis = "Z"',
            ")",
            "",
        ]
    )


def _build_table_usda(spec: dict) -> str:
    mats = spec["materials"]
    L, W, top_z, thick = TABLE["length"], TABLE["width"], TABLE["top_z"], TABLE["thick"]
    lx, ly = LEGS["x"], LEGS["y"]
    split_z = LEGS["split_z"]
    ux, uy = LEGS["upper"]
    lox, loy = LEGS["lower"]
    fw, fh = LEGS["foot"]
    ff, fb = LEGS["foot_front"], LEGS["foot_back"]
    rh = LEGS["rail_h"]
    top_bot = top_z - thick
    rail_bot = top_bot - rh

    mat_top = "/Table/Looks/tabletop"
    mat_frame = "/Table/Looks/frame"
    pmat_top = "/Table/PhysicsMaterials/tabletop"
    pmat_def = "/Table/PhysicsMaterials/default"

    parts = [
        _layer_header("Table"),
        'def Xform "Table"',
        "{",
        '    def Scope "Looks"',
        "    {",
        _preview_material_usda("Table", "tabletop", *mats["tabletop"]),
        _preview_material_usda("Table", "frame", *mats["frame"]),
        "    }",
        '    def Scope "PhysicsMaterials"',
        "    {",
        _physics_material_usda(
            "tabletop",
            TABLE_PHYSICS["static_friction"],
            TABLE_PHYSICS["dynamic_friction"],
            TABLE_PHYSICS["restitution"],
        ),
        _physics_material_usda("default", 0.5, 0.45, 0.0),
        "    }",
        '    def Xform "Top"',
        "    {",
        _box_mesh_usda("slab", -L / 2, L / 2, -W / 2, W / 2, top_bot, top_z, mat_path=mat_top, uv_tile=1.0),
        "    }",
        '    def Xform "Frame"',
        "    {",
        _box_mesh_usda(
            "beam", -lx, lx, ly - 0.025, ly + 0.025, top_bot - 0.04, top_bot, mat_path=mat_frame, uv_tile=1.0
        ),
        "    }",
        '    def Xform "Legs"',
        "    {",
    ]
    for side, sx in (("pos", lx), ("neg", -lx)):
        parts.extend(
            [
                f'        def Xform "{side}"',
                "        {",
                _box_mesh_usda(
                    "foot",
                    sx - fw / 2,
                    sx + fw / 2,
                    ff,
                    fb,
                    0.0,
                    fh,
                    mat_path=mat_frame,
                    indent="            ",
                ),
                _box_mesh_usda(
                    "lower",
                    sx - lox / 2,
                    sx + lox / 2,
                    ly - loy / 2,
                    ly + loy / 2,
                    fh,
                    split_z,
                    mat_path=mat_frame,
                    indent="            ",
                ),
                _box_mesh_usda(
                    "upper",
                    sx - ux / 2,
                    sx + ux / 2,
                    ly - uy / 2,
                    ly + uy / 2,
                    split_z,
                    rail_bot,
                    mat_path=mat_frame,
                    indent="            ",
                ),
                _box_mesh_usda(
                    "rail",
                    sx - 0.025,
                    sx + 0.025,
                    ff,
                    fb,
                    rail_bot,
                    top_bot,
                    mat_path=mat_frame,
                    indent="            ",
                ),
                "        }",
            ]
        )
    parts.extend(
        [
            "    }",
            '    def Xform "Colliders"',
            "    {",
            _box_mesh_usda(
                "top",
                -L / 2,
                L / 2,
                -W / 2,
                W / 2,
                top_bot,
                top_z,
                phys_mat_path=pmat_top,
                collider=True,
            ),
            _box_mesh_usda(
                "Frame_beam",
                -lx,
                lx,
                ly - 0.025,
                ly + 0.025,
                top_bot - 0.04,
                top_bot,
                phys_mat_path=pmat_def,
                collider=True,
            ),
        ]
    )
    for side, sx in (("pos", lx), ("neg", -lx)):
        parts.extend(
            [
                _box_mesh_usda(
                    f"Legs_{side}_foot",
                    sx - fw / 2,
                    sx + fw / 2,
                    ff,
                    fb,
                    0.0,
                    fh,
                    phys_mat_path=pmat_def,
                    collider=True,
                ),
                _box_mesh_usda(
                    f"Legs_{side}_lower",
                    sx - lox / 2,
                    sx + lox / 2,
                    ly - loy / 2,
                    ly + loy / 2,
                    fh,
                    split_z,
                    phys_mat_path=pmat_def,
                    collider=True,
                ),
                _box_mesh_usda(
                    f"Legs_{side}_upper",
                    sx - ux / 2,
                    sx + ux / 2,
                    ly - uy / 2,
                    ly + uy / 2,
                    split_z,
                    rail_bot,
                    phys_mat_path=pmat_def,
                    collider=True,
                ),
                _box_mesh_usda(
                    f"Legs_{side}_rail",
                    sx - 0.025,
                    sx + 0.025,
                    ff,
                    fb,
                    rail_bot,
                    top_bot,
                    phys_mat_path=pmat_def,
                    collider=True,
                ),
            ]
        )
    parts.extend(["    }", "}"])
    return "\n".join(parts) + "\n"


def _build_background_usda(spec: dict) -> str:
    mats = spec["materials"]
    hx = spec["room_half_x"]
    y0, y1 = spec["room_y_min"], spec["room_y_max"]
    cz = spec["ceiling_z"]
    wt = 0.08
    mat_floor = "/Background/Looks/floor"
    mat_wall = "/Background/Looks/wall"
    mat_ceil = "/Background/Looks/ceiling"
    mat_trim = "/Background/Looks/trim"
    pmat_floor = "/Background/PhysicsMaterials/floor"

    parts = [
        _layer_header("Background"),
        'def Xform "Background"',
        "{",
        '    def Scope "Looks"',
        "    {",
        _preview_material_usda("Background", "floor", *mats["floor"]),
        _preview_material_usda("Background", "wall", *mats["wall"]),
        _preview_material_usda("Background", "ceiling", *mats["ceiling"]),
        _preview_material_usda("Background", "trim", *mats["trim"]),
        "    }",
        '    def Scope "PhysicsMaterials"',
        "    {",
        _physics_material_usda("floor", 0.7, 0.6, 0.0),
        "    }",
        _box_mesh_usda("Floor", -hx, hx, y0, y1, -0.05, 0.0, mat_path=mat_floor, uv_tile=1.0, indent="    "),
        _box_mesh_usda(
            "FloorCollider", -hx, hx, y0, y1, -0.05, 0.0, phys_mat_path=pmat_floor, collider=True, indent="    "
        ),
        _box_mesh_usda("Ceiling", -hx, hx, y0, y1, cz, cz + 0.06, mat_path=mat_ceil, uv_tile=1.0, indent="    "),
        '    def Xform "Walls"',
        "    {",
        _box_mesh_usda("back", -hx, hx, y1, y1 + wt, 0.0, cz, mat_path=mat_wall, uv_tile=1.0),
        _box_mesh_usda("front", -hx, hx, y0 - wt, y0, 0.0, cz, mat_path=mat_wall, uv_tile=1.0),
        _box_mesh_usda("west", -hx - wt, -hx, y0, y1, 0.0, cz, mat_path=mat_wall, uv_tile=1.0),
        _box_mesh_usda("east", hx, hx + wt, y0, y1, 0.0, cz, mat_path=mat_wall, uv_tile=1.0),
        "    }",
        '    def Xform "Trim"',
        "    {",
        _box_mesh_usda("skirting_back", -hx, hx, y1 - 0.015, y1, 0.0, 0.08, mat_path=mat_trim, uv_tile=1.0),
    ]
    if spec.get("wall_slats"):
        # Held-out architectural studio: vertical acoustic slats along the back wall
        for i in range(-10, 11):
            sx = i * 0.24
            if abs(sx) < hx - 0.2:
                parts.append(
                    _box_mesh_usda(
                        f"slat_{i + 10:02d}",
                        sx - 0.02,
                        sx + 0.02,
                        y1 - 0.03,
                        y1,
                        0.08,
                        cz - 0.15,
                        mat_path=mat_trim,
                        uv_tile=1.0,
                    )
                )
    parts.extend(["    }", "}"])
    return "\n".join(parts) + "\n"


def _build_lights_usda(spec: dict) -> str:
    parts = [_layer_header("Lights"), 'def Xform "Lights"', "{"]
    for lt in spec["lights"]:
        px, py, pz = lt["pos"]
        parts.extend(
            [
                f'    def RectLight "{lt["name"]}"',
                "    {",
                "        float inputs:colorTemperature = " + f"{lt['temp']:.1f}",
                "        bool inputs:enableColorTemperature = 1",
                f"        float inputs:height = {lt['height']:.4g}",
                f"        float inputs:intensity = {lt['intensity']:.4g}",
                f"        float inputs:width = {lt['width']:.4g}",
                f"        double3 xformOp:translate = ({px:.6g}, {py:.6g}, {pz:.6g})",
                '        uniform token[] xformOpOrder = ["xformOp:translate"]',
                "    }",
            ]
        )
    dr, dg, db = spec["dome_color"]
    parts.extend(
        [
            '    def DomeLight "AmbientDome"',
            "    {",
            f"        color3f inputs:color = ({dr:.4g}, {dg:.4g}, {db:.4g})",
            f"        float inputs:intensity = {spec['dome_intensity']:.4g}",
            "    }",
            "}",
        ]
    )
    return "\n".join(parts) + "\n"


def _build_scene_usda() -> str:
    return (
        "\n".join(
            [
                _layer_header("World").rstrip("\n"),
                'def Xform "World"',
                "{",
                '    def PhysicsScene "PhysicsScene"',
                "    {",
                "        vector3f physics:gravityDirection = (0, 0, -1)",
                "    }",
                '    def "Background" (',
                "        prepend references = @./background.usda@",
                "    )",
                "    {",
                "    }",
                '    def "Table" (',
                "        prepend references = @./table.usda@",
                "    )",
                "    {",
                "    }",
                '    def "Lights" (',
                "        prepend references = @./lights.usda@",
                "    )",
                "    {",
                "    }",
                "}",
            ]
        )
        + "\n"
    )


def _build_room_usd() -> str:
    """Room entry loaded by layout_manager.select_room (no PhysicsScene; env owns it)."""
    return (
        "\n".join(
            [
                "#usda 1.0",
                "(",
                '    defaultPrim = "Scene"',
                "    metersPerUnit = 1",
                '    upAxis = "Z"',
                ")",
                "",
                'def Xform "Scene"',
                "{",
                '    def "Background" (',
                "        prepend references = @./usd/background.usda@",
                "    )",
                "    {",
                "    }",
                '    def "Table" (',
                "        prepend references = @./usd/table.usda@",
                "    )",
                "    {",
                "    }",
                '    def "Lights" (',
                "        prepend references = @./usd/lights.usda@",
                "    )",
                "    {",
                "    }",
                "}",
            ]
        )
        + "\n"
    )


def _parts_json(name: str, spec: dict) -> dict:
    mats = spec["materials"]
    fh = LEGS["foot"][1]
    split_z = LEGS["split_z"]
    return {
        "scene": name,
        "room": name,
        "top_z": TABLE["top_z"],
        "roles": {
            "floor": {
                "parts": [{"path": "Background/Floor", "material": "floor", "uv_m": 1.0}],
                "materials": [
                    {
                        "name": "floor",
                        "color": list(mats["floor"][0]),
                        "texture": None,
                        "roughness": mats["floor"][1],
                        "metallic": mats["floor"][2],
                        "tile_m": 1.0,
                    }
                ],
            },
            "wall": {
                "parts": [
                    {"path": "Background/Walls/back", "material": "wall", "uv_m": 1.0},
                    {"path": "Background/Walls/east", "material": "wall", "uv_m": 1.0},
                    {"path": "Background/Walls/west", "material": "wall", "uv_m": 1.0},
                    {"path": "Background/Walls/front", "material": "wall", "uv_m": 1.0},
                ],
                "materials": [
                    {
                        "name": "wall",
                        "color": list(mats["wall"][0]),
                        "texture": None,
                        "roughness": mats["wall"][1],
                        "metallic": mats["wall"][2],
                        "tile_m": 1.0,
                    }
                ],
            },
            "tabletop": {
                "parts": [{"path": "Table/Top/slab", "material": "tabletop", "uv_m": 1.0}],
                "materials": [
                    {
                        "name": "tabletop",
                        "color": list(mats["tabletop"][0]),
                        "texture": None,
                        "roughness": mats["tabletop"][1],
                        "metallic": mats["tabletop"][2],
                        "tile_m": 1.0,
                    }
                ],
            },
        },
        "lift": {
            "top_z": TABLE["top_z"],
            "split_z": split_z,
            "range": [0.62, 1.05],
            "move": [
                "Table/Top/slab",
                "Table/Colliders/top",
                "Table/Colliders/Legs_pos_rail",
                "Table/Colliders/Legs_pos_upper",
                "Table/Colliders/Legs_neg_rail",
                "Table/Colliders/Legs_neg_upper",
                "Table/Colliders/Frame_beam",
                "Table/Legs/pos/rail",
                "Table/Legs/pos/upper",
                "Table/Legs/neg/rail",
                "Table/Legs/neg/upper",
                "Table/Frame/beam",
            ],
            "stretch": [
                ["Table/Colliders/Legs_pos_lower", fh, split_z],
                ["Table/Colliders/Legs_neg_lower", fh, split_z],
                ["Table/Legs/pos/lower", fh, split_z],
                ["Table/Legs/neg/lower", fh, split_z],
            ],
        },
    }


def _build_params_json(name: str, spec: dict) -> dict:
    return {
        "frame": "Z-up, meters; origin on the floor under the tabletop centre; +X along the table; +Y to the wall",
        "scene": name,
        "desensitized": True,
        "company_assets": False,
        "table": {
            "top_z": TABLE["top_z"],
            "length": TABLE["length"],
            "width": TABLE["width"],
            "front_y": -TABLE["width"] / 2,
            "thick": TABLE["thick"],
            "physics": TABLE_PHYSICS,
        },
        "legs": LEGS,
        "room": {
            "x_w": -spec["room_half_x"],
            "x_e": spec["room_half_x"],
            "y_s": spec["room_y_min"],
            "y_n": spec["room_y_max"],
            "z_ceiling": spec["ceiling_z"],
        },
        "layers": {
            "scene": "scene.usda",
            "background": "background.usda",
            "table": "table.usda",
            "lights": "lights.usda",
        },
    }


def build_variant(name: str, out_root: Path = SCENES_DIR) -> Path:
    spec = VARIANTS[name]
    scene_dir = out_root / name
    usd_dir = scene_dir / "usd"
    usd_dir.mkdir(parents=True, exist_ok=True)
    (usd_dir / "background.usda").write_text(_build_background_usda(spec), encoding="utf-8")
    (usd_dir / "table.usda").write_text(_build_table_usda(spec), encoding="utf-8")
    (usd_dir / "lights.usda").write_text(_build_lights_usda(spec), encoding="utf-8")
    (usd_dir / "scene.usda").write_text(_build_scene_usda(), encoding="utf-8")
    (scene_dir / f"{name}.usd").write_text(_build_room_usd(), encoding="utf-8")
    (usd_dir / "parts.json").write_text(json.dumps(_parts_json(name, spec), indent=1) + "\n", encoding="utf-8")
    (usd_dir / "build_params.json").write_text(
        json.dumps(_build_params_json(name, spec), indent=1) + "\n", encoding="utf-8"
    )
    studio_meta = {
        "scene": name,
        "room": name,
        "description": spec["description"],
        "profile": spec["profile"],
        "desensitized": True,
        "company_assets": False,
        "aligned_workstation": "g1d_shenzhen_lab",
        "table": TABLE,
        "table_physics": TABLE_PHYSICS,
    }
    (scene_dir / "studio_meta.json").write_text(json.dumps(studio_meta, indent=2) + "\n", encoding="utf-8")
    return scene_dir


def install_rooms(assets_dir: Path, src_root: Path = SCENES_DIR) -> list[Path]:
    """Install blocks_studio and blocks_studio_alt into `<assets_dir>/Room/<name>/` for Isaac Sim jobs."""
    import shutil

    installed = []
    for name in VARIANTS:
        src = src_root / name
        if not (src / f"{name}.usd").is_file():
            build_variant(name, src_root)
        dst = Path(assets_dir) / "Room" / name
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src / "usd", dst / "usd", dirs_exist_ok=True)
        shutil.copy2(src / f"{name}.usd", dst / f"{name}.usd")
        installed.append(dst)
    return installed


def main() -> None:
    for name in VARIANTS:
        d = build_variant(name)
        print(f"wrote {d}")


if __name__ == "__main__":
    main()
