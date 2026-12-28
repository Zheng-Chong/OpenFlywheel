import json
from pathlib import Path
import tempfile

from isaacsim.core.utils.stage import get_current_stage
import numpy as np
from PIL import Image
from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

from env.environment.task_env import TaskEnv
from scripts.objects import towel_wipe
from task.RoboDojo.tasks.g1d_fold_towel import TowelG1dCommon

TEXTURES = Path(tempfile.gettempdir()) / "robodojo_stain"  # towel_wipe.stain_rgba per seed, made on first use


def sauce_material(stage, path, seed, size):
    """The stain's material at `path`: its texture's colour and alpha (cut out off the sauce), glossy as a liquid."""
    png = TEXTURES / f"sauce_{seed}_{size[0]:.3f}x{size[1]:.3f}.png"
    if not png.is_file():
        TEXTURES.mkdir(parents=True, exist_ok=True)
        Image.fromarray(towel_wipe.stain_rgba(seed, size), "RGBA").save(png)
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    st = UsdShade.Shader.Define(stage, f"{path}/st")
    st.CreateIdAttr("UsdPrimvarReader_float2")
    st.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    tex = UsdShade.Shader.Define(stage, f"{path}/texture")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(png))
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(), "result")
    rgb = tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    alpha = tex.CreateOutput("a", Sdf.ValueTypeNames.Float)
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(rgb)
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).ConnectToSource(alpha)
    shader.CreateInput("opacityThreshold", Sdf.ValueTypeNames.Float).Set(0.5)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.08)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.4)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


class WipeTableTowelG1dCommon(TowelG1dCommon):
    """G1-D: wipe the spilt sauce off the table with the folded towel and let go of it on the table.
    The stain (layout "Task": "stain") is a puddle textured onto visual-only squares lying on the tabletop, one per cell
    it covers; each action the cells the towel wipes (scripts/objects/towel_wipe.wiped_now, while a hand holds it) are
    hidden. Geometry and tolerances: scripts/objects/towel_wipe.py; layouts: scripts/g1d/build_asset.py
    (PATTERN_TASKS)."""

    TASK = "g1d_wipe_table_towel"

    PHYSICS_PER_ACTION = 10  # g1d_cloth_sim: 1/300 s steps, 30 Hz actions

    def __init__(self, config, app, **kwargs):
        self.stain = None
        self._steps = 0
        super().__init__(config, app, **kwargs)

    def table_z(self, env_idx):
        room = self.scene_manager.config[f"env{env_idx}"]["Room"]
        params = json.loads((Path(room["usd_path"]).parent / "usd" / "build_params.json").read_text())
        return params["table"]["top_z"] + room["default_pos"][2]

    def reset(self, seed=None, options=None):
        self.stain = None  # the reset's settling steps wipe nothing
        super().reset(seed=seed, options=options)
        stage = get_current_stage()
        self.stain = []
        for env_idx in range(self.num_envs):
            spec = self.scene_manager.config[f"env{env_idx}"]["Task"]["stain"]
            centre, size, cell = np.asarray(spec["centre"], dtype=float), spec["size"], spec["cell"]
            cell_xy = towel_wipe.cells(centre, size, cell, spec.get("seed"))
            z = self.table_z(env_idx) + 0.0004
            root = f"/World/envs/env_{env_idx}/Stain"
            if stage.GetPrimAtPath(root):  # an earlier layout's cells
                for child in stage.GetPrimAtPath(root).GetChildren():
                    if child.IsA(UsdGeom.Gprim):
                        UsdGeom.Imageable(child).MakeInvisible()
            UsdGeom.Xform.Define(stage, root)
            material = sauce_material(stage, f"{root}/Looks/sauce", spec.get("seed", 0), size)
            corner = centre - np.asarray(size) / 2
            prims = []
            for k, xy in enumerate(cell_xy):
                corners = xy + np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * cell / 2
                uv = (corners - corner) / np.asarray(size)
                quad = UsdGeom.Mesh.Define(stage, f"{root}/cell_{k}")
                quad.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(float(x), float(y), z) for x, y in corners]))
                quad.CreateFaceVertexCountsAttr([4])
                quad.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
                quad.CreateNormalsAttr(Vt.Vec3fArray([Gf.Vec3f(0, 0, 1)] * 4))
                quad.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
                st = UsdGeom.PrimvarsAPI(quad).CreatePrimvar(
                    "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
                )
                st.Set(Vt.Vec2fArray([Gf.Vec2f(float(u), float(v)) for u, v in uv]))
                UsdShade.MaterialBindingAPI.Apply(quad.GetPrim()).Bind(material)
                UsdGeom.Imageable(quad).MakeVisible()
                prims.append(quad)
            self.stain.append(
                dict(cells=cell_xy, cell=cell, wiped=np.zeros(len(cell_xy), dtype=bool), prims=prims, last=None)
            )

    def sim_step(self, render: bool = True):
        super().sim_step(render=render)
        self._steps += 1
        if self.stain is None or self._steps % self.PHYSICS_PER_ACTION:
            return
        for env_idx, stain in enumerate(self.stain):
            now = self.grasp.nodes(env_idx).cpu().numpy().astype(float)
            now -= self.scene_manager.env_origins[env_idx].cpu().numpy()
            held = any(self.grasp.held_nodes(env_idx))
            if held and stain["last"] is not None:
                new = towel_wipe.wiped_now(stain["cells"], stain["last"], now, self.table_z(env_idx), stain["cell"])
                for k in np.flatnonzero(new & ~stain["wiped"]):
                    UsdGeom.Imageable(stain["prims"][k]).MakeInvisible()
                stain["wiped"] |= new
            stain["last"] = now

    def wiped(self, env_idx):
        """(passed, metrics) of env `env_idx` now: towel_wipe.done."""
        if self.stain is None:
            return False, {}
        now = (
            self.grasp.nodes(env_idx).cpu().numpy().astype(float)
            - self.scene_manager.env_origins[env_idx].cpu().numpy()
        )
        return towel_wipe.done(self.stain[env_idx]["wiped"], now, self.table_z(env_idx))

    def run_reward(self):
        rm = self.reward_manager
        for env_idx in range(self.num_envs):
            rm.check_single_env(env_idx, [rm.is_stain_wiped(), rm.is_all_gripper_open(open_threshold=self.OPEN)])


class g1d_wipe_table_towel(WipeTableTowelG1dCommon, TaskEnv):
    pass
