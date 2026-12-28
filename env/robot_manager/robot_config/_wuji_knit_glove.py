"""Real-time continuous matte-black knit cloth glove overlay + dorsal mount QR/serial decal.

Loads pre-baked `glove_skin.npz` (created by `scripts/dexhands/bake_glove_skin.py`) at spawn
time and hooks `Articulation.update` + `SimulationContext.step` on the main thread so the 12
cloth parts (left/right x palm + 5 fingers) and the dorsal `{l,r}_mount` laser-etched QR/serial
decals track live PhysX poses automatically in any Isaac Sim / Isaac Lab environment.

- Reads live world transforms directly from `Articulation.data.body_pos_w` / `body_quat_w`
  (works with `use_fabric=True` GPU PhysX simulation, where USD XformCache stays at bind pose).
- Cloth and decal meshes live under `/World/_WujiKnitGloves/...` (outside the PhysX
  articulation hierarchy) for zero articulation-sync overhead.
- Pure `numpy` + `PIL` + `pxr` at runtime (zero dependency on `trimesh`, `scipy`, `skimage`).
- Fixed appearance: glove embodiments (`*_with_glove`) always render the baked knit glove
  overlay without runtime opt-out toggles.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import tempfile
import weakref

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

_PENDING_SPECS: dict[str, tuple[object, Path]] = {}
_ACTIVE_UPDATERS: dict[str, callable] = {}
_ARTICULATIONS: dict[str, tuple[weakref.ReferenceType, int]] = {}
_HOOKS_INSTALLED = False
_TEX_CACHE: tuple[str, str] | None = None
_QR_TEX_CACHE: dict[str, tuple[str, str]] = {}
_ENV_IDX_RE = re.compile(r"/env_(\d+)(?:/|$)")


def _match_registered_paths(art: object, candidates: dict[str, object]) -> list[tuple[str, int]]:
    """Resolve concrete registered prim paths belonging to `art` (handles regex `env_.*` cfg paths)."""
    if not candidates:
        return []
    matched: list[tuple[str, int]] = []
    seen: set[str] = set()

    view = getattr(art, "root_physx_view", None)
    view_paths = getattr(view, "prim_paths", None) if view is not None else None
    if view_paths:
        for env_idx, vp in enumerate(view_paths):
            vp_s = str(vp)
            if vp_s in candidates and vp_s not in seen:
                matched.append((vp_s, env_idx))
                seen.add(vp_s)
                continue
            for reg_pp in candidates:
                if reg_pp not in seen and vp_s.startswith(reg_pp + "/"):
                    matched.append((reg_pp, env_idx))
                    seen.add(reg_pp)
        if matched:
            return matched

    pp = getattr(getattr(art, "cfg", None), "prim_path", None)
    if not pp:
        return []
    if pp in candidates:
        return [(pp, 0)]
    try:
        pat = re.compile(pp)
    except re.error:
        return []
    hits = sorted(reg_pp for reg_pp in candidates if pat.fullmatch(reg_pp))
    for fallback_idx, reg_pp in enumerate(hits):
        m = _ENV_IDX_RE.search(reg_pp)
        env_idx = int(m.group(1)) if m is not None else fallback_idx
        matched.append((reg_pp, env_idx))
    return matched


def _quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion(s) [w, x, y, z] -> (..., 3, 3) rotation matrix in pure numpy."""
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    r = np.empty(q.shape[:-1] + (3, 3), dtype=np.float32)
    r[..., 0, 0] = 1.0 - 2.0 * (yy + zz)
    r[..., 0, 1] = 2.0 * (xy - wz)
    r[..., 0, 2] = 2.0 * (xz + wy)
    r[..., 1, 0] = 2.0 * (xy + wz)
    r[..., 1, 1] = 1.0 - 2.0 * (xx + zz)
    r[..., 1, 2] = 2.0 * (yz - wx)
    r[..., 2, 0] = 2.0 * (xz - wy)
    r[..., 2, 1] = 2.0 * (yz + wx)
    r[..., 2, 2] = 1.0 - 2.0 * (xx + yy)
    return r


def _install_hooks() -> None:
    """Wrap `SimulationContext.reset` and `Articulation.update` once for automatic runtime skinning."""
    global _HOOKS_INSTALLED
    if _HOOKS_INSTALLED:
        return
    from isaaclab.assets import Articulation
    import isaaclab.sim as sim_utils

    orig_reset = sim_utils.SimulationContext.reset

    def _wrapped_sim_reset(self, soft: bool = False):
        res = orig_reset(self, soft=soft)
        for pp in list(_PENDING_SPECS.keys()):
            prim_obj, directory = _PENDING_SPECS.pop(pp)
            _build_overlay(prim_obj, directory)
        return res

    sim_utils.SimulationContext.reset = _wrapped_sim_reset

    orig_update = Articulation.update

    def _wrapped_art_update(self, dt: float):
        res = orig_update(self, dt)
        for reg_pp, env_idx in _match_registered_paths(self, _PENDING_SPECS):
            prim_obj, directory = _PENDING_SPECS.pop(reg_pp)
            _ARTICULATIONS[reg_pp] = (weakref.ref(self), env_idx)
            _build_overlay(prim_obj, directory)
        for reg_pp, env_idx in _match_registered_paths(self, _ACTIVE_UPDATERS):
            _ARTICULATIONS[reg_pp] = (weakref.ref(self), env_idx)
        return res

    Articulation.update = _wrapped_art_update

    orig_render = sim_utils.SimulationContext.render

    def _wrapped_sim_render(self, *args, **kwargs):
        if _ACTIVE_UPDATERS:
            with Sdf.ChangeBlock():
                for fn in list(_ACTIVE_UPDATERS.values()):
                    fn()
        return orig_render(self, *args, **kwargs)

    sim_utils.SimulationContext.render = _wrapped_sim_render
    _HOOKS_INSTALLED = True


def _ensure_knit_textures() -> tuple[str, str]:
    """Generate tileable jet-black knit rib diffuse & normal PNGs once per process."""
    global _TEX_CACHE
    if _TEX_CACHE is not None and Path(_TEX_CACHE[0]).is_file() and Path(_TEX_CACHE[1]).is_file():
        return _TEX_CACHE
    from PIL import Image

    tex_dir = Path(tempfile.gettempdir()) / f"ofw_wuji_knit_textures_{os.getpid()}"
    tex_dir.mkdir(parents=True, exist_ok=True)
    diff_path = tex_dir / "knit_diffuse.png"
    nrm_path = tex_dir / "knit_normal.png"
    if not (diff_path.is_file() and nrm_path.is_file()):
        n = 256
        u = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
        v = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
        uu, vv = np.meshgrid(u, v)
        rib = 0.5 + 0.35 * np.sin(24.0 * uu) + 0.15 * np.sin(24.0 * uu + 12.0 * vv)
        grain = 0.5 + 0.5 * np.sin(48.0 * vv) * np.cos(24.0 * uu)
        h = 0.65 * rib + 0.35 * grain
        lum = np.clip(9.0 + 11.0 * h, 0, 255).astype(np.uint8)
        rgb = np.stack([lum, lum, np.clip(lum.astype(np.int16) + 1, 0, 255).astype(np.uint8)], axis=-1)
        Image.fromarray(rgb, mode="RGB").save(diff_path)

        gx = np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)
        gy = np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)
        strength = 2.2
        nx, ny, nz = -gx * strength, -gy * strength, np.ones_like(h)
        norm = np.sqrt(nx * nx + ny * ny + nz * nz)
        nrm_rgb = np.stack(
            [
                np.clip((nx / norm * 0.5 + 0.5) * 255.0, 0, 255),
                np.clip((ny / norm * 0.5 + 0.5) * 255.0, 0, 255),
                np.clip((nz / norm * 0.5 + 0.5) * 255.0, 0, 255),
            ],
            axis=-1,
        ).astype(np.uint8)
        Image.fromarray(nrm_rgb, mode="RGB").save(nrm_path)
    _TEX_CACHE = (str(diff_path), str(nrm_path))
    return _TEX_CACHE


def _load_bold_font(size: int):
    """Load a bold sans-serif TrueType font across Linux/macOS containers, falling back gracefully."""
    from PIL import ImageFont

    candidates = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    )
    for fp in candidates:
        if Path(fp).is_file():
            try:
                return ImageFont.truetype(fp, size=size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _ensure_mount_qr_texture(side: str) -> tuple[str, str]:
    """Generate laser-etched white DataMatrix QR (top/cuff) + large serial (bottom/wrist) + alpha mask."""
    cached = _QR_TEX_CACHE.get(side)
    if cached is not None and Path(cached[0]).is_file() and Path(cached[1]).is_file():
        return cached
    from PIL import Image, ImageDraw

    tex_dir = Path(tempfile.gettempdir()) / f"ofw_wuji_knit_textures_{os.getpid()}"
    tex_dir.mkdir(parents=True, exist_ok=True)
    diff_path = tex_dir / f"mount_qr_v3_{side}.png"
    mask_path = tex_dir / f"mount_qr_v3_{side}_mask.png"
    serial = "WH20000000000001" if side == "l" else "WH20000000000002"

    # 512 x 256 (2:1 aspect matching 25 mm wide x 12.7 mm tall exposed mount neck).
    # PIL top (y=0, USD v=1) is toward the palm/glove cuff; PIL bottom (y=h, USD v=0) is toward the wrist flange.
    w, h = 512, 256
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)

    # Top: DataMatrix QR code (~6.5 mm x 6.5 mm square centered horizontally, right below the glove cuff).
    rng = np.random.default_rng(20261203 if side == "r" else 20261204)
    cells = 16
    cell_px = 8
    qr_size = cells * cell_px  # 128 px
    x0 = (w - qr_size) // 2
    y0 = 14
    for r in range(cells):
        for c in range(cells):
            if c == 0 or r == cells - 1:
                on = True
            elif r == 0:
                on = (c % 2) == 0
            elif c == cells - 1:
                on = (r % 2) == 1
            else:
                on = bool(rng.random() > 0.45)
            if on:
                draw.rectangle(
                    [x0 + c * cell_px, y0 + r * cell_px, x0 + (c + 1) * cell_px - 1, y0 + (r + 1) * cell_px - 1],
                    fill=255,
                )

    # Bottom (closer to wrist flange): large, bold condensed white laser-etched serial number.
    font = _load_bold_font(54)
    txt_canvas = Image.new("L", (900, 96), 0)
    td = ImageDraw.Draw(txt_canvas)
    tb = td.textbbox((0, 0), serial, font=font)
    tw, th = max(1, tb[2] - tb[0]), max(1, tb[3] - tb[1])
    td.text((-tb[0], -tb[1]), serial, fill=255, font=font)
    cropped = txt_canvas.crop((0, 0, tw, th))
    # Condense horizontally to match real laser-etched condensed typeface (~410 px wide x 68 px tall).
    target_w, target_h = 416, 66
    resized = cropped.resize((target_w, target_h), Image.Resampling.LANCZOS)
    mask.paste(resized, ((w - target_w) // 2, y0 + qr_size + 26))

    # Paint crisp laser-etched white QR + serial directly onto anodized-black background matching
    # `WujiAnodizedMount` (RGB 10,10,12), AND save an RGB cutout mask for `enable_opacity_texture`.
    diff = Image.new("RGB", (w, h), (10, 10, 12))
    white_layer = Image.new("RGB", (w, h), (235, 235, 240))
    diff.paste(white_layer, (0, 0), mask)
    diff.save(diff_path)
    mask.convert("RGB").save(mask_path)
    _QR_TEX_CACHE[side] = (str(diff_path), str(mask_path))
    return _QR_TEX_CACHE[side]


def _make_omni_pbr(
    stage,
    mat_path: str,
    *,
    diff_tex: str | None = None,
    nrm_tex: str | None = None,
    opacity_tex: str | None = None,
    color: tuple[float, float, float] | None = None,
    metallic: float = 0.0,
    roughness: float = 0.94,
    specular: float = 0.12,
    bump: float = 0.72,
    scale: float = 110.0,
) -> UsdShade.Material:
    mat = UsdShade.Material.Define(stage, mat_path)
    shader = UsdShade.Shader.Define(stage, f"{mat_path}/Shader")
    shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    shader.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
    shader.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    if diff_tex is not None:
        shader.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(diff_tex))
        shader.CreateInput("texture_scale", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(scale, scale))
    if nrm_tex is not None:
        shader.CreateInput("normalmap_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(nrm_tex))
        shader.CreateInput("bump_factor", Sdf.ValueTypeNames.Float).Set(float(bump))
    if opacity_tex is not None:
        shader.CreateInput("enable_opacity", Sdf.ValueTypeNames.Bool).Set(True)
        shader.CreateInput("enable_opacity_texture", Sdf.ValueTypeNames.Bool).Set(True)
        shader.CreateInput("opacity_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(opacity_tex))
        shader.CreateInput("opacity_threshold", Sdf.ValueTypeNames.Float).Set(0.45)
    if color is not None:
        shader.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("metallic_constant", Sdf.ValueTypeNames.Float).Set(float(metallic))
    shader.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(float(roughness))
    shader.CreateInput("specular_level", Sdf.ValueTypeNames.Float).Set(float(specular))
    mat.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
    mat.CreateDisplacementOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
    mat.CreateVolumeOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
    return mat


def _skin_world_points(
    verts_h: np.ndarray,
    top_idx: np.ndarray,
    top_w: np.ndarray,
    bind_inv: np.ndarray,
    bone_mats_world: np.ndarray,
) -> np.ndarray:
    """Fast 4-pass LBS skinning (zero 4D tensor allocation) returning (N, 3) float32 world points."""
    M = bone_mats_world @ bind_inv  # (B, 4, 4)
    out = np.zeros((len(verts_h), 3), dtype=np.float32)
    for k in range(top_idx.shape[1]):
        idx_k = top_idx[:, k]
        w_k = top_w[:, k : k + 1]
        Mk = M[idx_k, :3, :]
        pk = np.einsum("nij,nj->ni", Mk, verts_h)
        out += w_k * pk
    return out


def attach_wuji_knit_glove(prim, directory: Path, *, required: bool = False) -> bool:
    """Register continuous knit cloth glove overlay + dorsal mount QR decals for `prim`.

    Overlay USD prims are created lazily on the first `Articulation.update` call (after
    `sim.reset()`), matching the exact post-reset stage lifecycle required by Isaac Sim 5.1.
    Glove rendering is fixed on (no env-var opt-out); when `required=True` (`*_with_glove`),
    missing or unpulled `glove_skin.npz` raises immediately instead of falling back to bare shells.
    """
    skin_path = directory / "glove_skin.npz"
    if not skin_path.is_file():
        if required:
            raise FileNotFoundError(
                f"Glove embodiment requires baked knit skin {skin_path}; cannot fall back to ungloved shells."
            )
        return False
    if skin_path.read_bytes().startswith(b"version https://git-lfs"):
        raise RuntimeError(f"Glove skin asset is an unpulled Git LFS pointer: {skin_path}")
    prim_path = str(prim.GetPath())
    _PENDING_SPECS[prim_path] = (prim, directory)
    _install_hooks()
    return True


def _build_overlay(prim, directory: Path) -> bool:
    skin_path = directory / "glove_skin.npz"
    if not prim or not prim.IsValid() or not skin_path.is_file():
        return False

    stage = prim.GetStage()
    prim_path = str(prim.GetPath())
    tag = re.sub(r"[^A-Za-z0-9_]", "_", prim_path.strip("/")) or "robot"
    overlay_root = f"/World/_WujiKnitGloves/{tag}"
    UsdGeom.Xform.Define(stage, "/World/_WujiKnitGloves")
    UsdGeom.Xform.Define(stage, overlay_root)

    data = np.load(skin_path, allow_pickle=False)
    part_keys = [str(k) for k in data["part_keys"]]

    diff_tex, nrm_tex = _ensure_knit_textures()
    knit_mat = _make_omni_pbr(
        stage,
        f"{overlay_root}/Looks/WujiKnitJetBlack",
        diff_tex=diff_tex,
        nrm_tex=nrm_tex,
        metallic=0.0,
        roughness=0.94,
        specular=0.12,
        bump=0.72,
        scale=110.0,
    )
    mount_mat = _make_omni_pbr(
        stage,
        f"{prim_path}/Looks/WujiAnodizedMount",
        color=(0.04, 0.04, 0.045),
        metallic=0.80,
        roughness=0.28,
        specular=0.60,
    )

    for child in prim.GetChildren():
        lname = child.GetName()
        if not lname.startswith(("l_", "r_")):
            continue
        vp = child.GetChild("visuals")
        if not vp:
            continue
        vp.SetInstanceable(False)
        for m in Usd.PrimRange(vp):
            if not m.IsA(UsdGeom.Mesh):
                continue
            pstr = str(m.GetPath())
            if lname in ("l_mount", "r_mount"):
                UsdShade.MaterialBindingAPI.Apply(m).Bind(mount_mat)
            elif "visual_nail" in pstr or "nail_cap" in pstr:
                continue
            else:
                UsdGeom.Imageable(m).MakeInvisible()

    entries = []
    unique_bones: set[str] = set()
    for key in part_keys:
        verts = data[f"{key}__verts"].astype(np.float32)
        faces = data[f"{key}__faces"].astype(np.int32)
        bones = [str(b) for b in data[f"{key}__bones"]]
        top_idx = data[f"{key}__top_idx"].astype(np.int64)
        top_w = data[f"{key}__top_w"].astype(np.float32)
        bind_inv = data[f"{key}__bind_inv"].astype(np.float32)
        verts_h = np.concatenate([verts, np.ones((len(verts), 1), dtype=np.float32)], axis=1)

        gm = UsdGeom.Mesh.Define(stage, f"{overlay_root}/GloveKnit_{key}")
        gm.CreateFaceVertexCountsAttr([3] * len(faces))
        gm.CreateFaceVertexIndicesAttr(faces.reshape(-1).tolist())
        gm.CreateDoubleSidedAttr(True)
        gm.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(verts))
        UsdShade.MaterialBindingAPI.Apply(gm.GetPrim()).Bind(knit_mat)

        unique_bones.update(bones)
        entries.append((gm, verts_h, bones, top_idx, top_w, bind_inv))

    # Build curved dorsal laser-etched QR (near cuff) + large serial (near wrist flange) decals.
    qr_decals = []
    nu, nv = 9, 5
    for side in ("l", "r"):
        mount_bn = f"{side}_mount"
        unique_bones.add(mount_bn)
        sgn = 1.0 if side == "l" else -1.0
        # Curved dorsal wall of {l,r}_mount across x in [-12.5, +12.5] mm, z in [-19.2, -6.5] mm.
        # v=0 -> z=-6.5 mm (wrist flange / bottom of texture = large serial number);
        # v=1 -> z=-19.2 mm (glove cuff / top of texture = DataMatrix QR code).
        # Right hand dorsal faces -Y so screen-right is -X (u=0 -> +X, u=1 -> -X); left hand is mirrored.
        x_lo, x_hi = (0.0125, -0.0125) if side == "r" else (-0.0125, 0.0125)
        us = np.linspace(0.0, 1.0, nu, dtype=np.float32)
        vs = np.linspace(0.0, 1.0, nv, dtype=np.float32)
        pts_list = []
        uv_list = []
        for v in vs:
            z = -0.0065 - 0.0127 * float(v)  # -6.5 mm -> -19.2 mm
            t = (-z - 0.0070) / 0.0120
            y_center = 0.0125 + 0.0012 * t + 0.0022 * t * t + 0.00038  # +0.38 mm outward clearance
            for u in us:
                x = x_lo + (x_hi - x_lo) * float(u)
                y_abs = y_center - 0.0013 * ((x / 0.0120) ** 2)
                pts_list.append([x, sgn * y_abs, z, 1.0])
                uv_list.append(Gf.Vec2f(float(u), float(v)))
        local_grid = np.asarray(pts_list, dtype=np.float32)
        face_indices = []
        for j in range(nv - 1):
            for i in range(nu - 1):
                a = j * nu + i
                b = a + 1
                c = a + nu + 1
                d = a + nu
                face_indices.extend([a, b, c, a, c, d])
        qr_diff, qr_mask = _ensure_mount_qr_texture(side)
        qr_mat = _make_omni_pbr(
            stage,
            f"{overlay_root}/Looks/MountQR_{side}",
            diff_tex=qr_diff,
            opacity_tex=qr_mask,
            metallic=0.75,
            roughness=0.30,
            specular=0.55,
            scale=1.0,
        )
        qm = UsdGeom.Mesh.Define(stage, f"{overlay_root}/MountQR_{side}")
        qm.CreateFaceVertexCountsAttr([3] * (len(face_indices) // 3))
        qm.CreateFaceVertexIndicesAttr(face_indices)
        qm.CreateDoubleSidedAttr(True)
        qm.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(local_grid[:, :3]))
        uvs = UsdGeom.PrimvarsAPI(qm).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        uvs.Set(Vt.Vec2fArray(uv_list))
        UsdShade.MaterialBindingAPI.Apply(qm.GetPrim()).Bind(qr_mat)
        qr_decals.append((qm, mount_bn, local_grid))

    bone_list = sorted(unique_bones)
    bone_prims = {bn: stage.GetPrimAtPath(f"{prim_path}/{bn}") for bn in bone_list}
    if not all(bone_prims.values()):
        return False

    last_state: list[np.ndarray | None] = [None]

    def _read_bone_mats() -> dict[str, np.ndarray]:
        entry = _ARTICULATIONS.get(prim_path)
        robot = entry[0]() if entry is not None else None
        env_idx = entry[1] if entry is not None else 0
        if robot is not None and getattr(robot, "is_initialized", False):
            bpos_all = robot.data.body_pos_w
            bquat_all = robot.data.body_quat_w
            idx_safe = env_idx if 0 <= env_idx < len(bpos_all) else 0
            bpos = bpos_all[idx_safe].detach().cpu().numpy().astype(np.float32)
            bquat = bquat_all[idx_safe].detach().cpu().numpy().astype(np.float32)
            name_to_idx = {n: i for i, n in enumerate(robot.body_names)}
            idxs = [name_to_idx[bn] for bn in bone_list]
            rots = _quat_wxyz_to_rotmat(bquat[idxs])
            mats: dict[str, np.ndarray] = {}
            for k, bn in enumerate(bone_list):
                m = np.eye(4, dtype=np.float32)
                m[:3, :3] = rots[k]
                m[:3, 3] = bpos[idxs[k]]
                mats[bn] = m
            return mats
        cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        return {bn: np.asarray(cache.GetLocalToWorldTransform(bp), dtype=np.float32).T for bn, bp in bone_prims.items()}

    def _update(_event=None) -> None:
        if not prim or not prim.IsValid():
            _ACTIVE_UPDATERS.pop(prim_path, None)
            _ARTICULATIONS.pop(prim_path, None)
            return
        bone_mats = _read_bone_mats()
        state_vec = np.concatenate([bone_mats[bn].ravel() for bn in bone_list])
        if last_state[0] is not None and np.allclose(state_vec, last_state[0], atol=1e-5):
            return
        last_state[0] = state_vec
        for gm, verts_h, bones, top_idx, top_w, bind_inv in entries:
            bm = np.stack([bone_mats[bn] for bn in bones], axis=0)
            pts = _skin_world_points(verts_h, top_idx, top_w, bind_inv, bm)
            gm.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(pts))
        for qm, mount_bn, local_quad in qr_decals:
            wpts = (local_quad @ bone_mats[mount_bn].T)[:, :3].astype(np.float32)
            qm.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(wpts))

    _update()
    _ACTIVE_UPDATERS[prim_path] = _update
    _install_hooks()
    return True


def update_wuji_knit_gloves() -> None:
    """Update skinning for all active Wuji knit gloves on the current stage."""
    for fn in list(_ACTIVE_UPDATERS.values()):
        fn()
