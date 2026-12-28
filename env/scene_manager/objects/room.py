from __future__ import annotations

from typing import Any, Dict

from isaacsim.core.prims import SingleGeometryPrim
from isaacsim.core.utils.stage import add_reference_to_stage


class Room(SingleGeometryPrim):
    """Geometry wrapper for the room USD asset."""

    def __init__(
        self,
        prim_path: str | None = None,
        usd_path: str | None = None,
        instance_config: Dict[str, Any] | None = None,
    ):
        """
        Initialize Room object wrapping the room geometry prim.

        Args:
            prim_path: Prim path in Isaac Sim (optional)
            usd_path: USD asset file path (optional, if None will wrap existing prim)
            instance_config: Instance configuration dictionary (optional)
        """
        if prim_path is not None:
            # Load USD asset if usd_path is provided
            if usd_path is not None:
                room_prim = add_reference_to_stage(usd_path=usd_path, prim_path=prim_path)
                if not room_prim or not room_prim.IsValid():
                    raise RuntimeError(f"Failed to load USD from {usd_path} to {prim_path}")

            collision = instance_config.get("collision", True) if instance_config else True
            SingleGeometryPrim.__init__(
                self,
                prim_path=prim_path,
                name=prim_path.split("/")[-1],
                collision=collision,
            )

            if instance_config:
                path_parts = prim_path.split("/")
                self.instance_name = path_parts[-1]
                self.category_name = self.instance_name.rsplit("_", 1)[0]
                pos = instance_config.get("default_pos", [0.0, 0.0, 0])
                rot = instance_config.get("default_ori", [1.0, 0.0, 0.0, 0.0])
                self.set_local_pose(translation=pos, orientation=rot)
                scale = instance_config.get("scale", [1.0, 1.0, 1.0])
                self.set_local_scale(scale)
                if instance_config.get("appearance") or instance_config.get("table_lift"):
                    from isaacsim.core.utils.stage import get_current_stage

                    from env.scene_manager.objects.room_overrides import apply_room_overrides

                    apply_room_overrides(get_current_stage(), prim_path, instance_config)
                if instance_config.get("hide_prims"):
                    hide_room_prims(self.prim, instance_config["hide_prims"])
                if instance_config.get("static_bodies"):
                    freeze_bodies(self.prim)


def hide_room_prims(root, rel_paths):
    """Deactivate selected child prims under `root` (e.g. default table props replaced by task objects)."""
    stage = root.GetStage()
    base = str(root.GetPath()).rstrip("/")
    for rel in rel_paths:
        rel_clean = str(rel).lstrip("/")
        if not rel_clean:
            continue
        p = stage.GetPrimAtPath(f"{base}/{rel_clean}")
        if p and p.IsValid():
            p.SetActive(False)


def freeze_bodies(root):
    """Make every rigid body and articulation under `root` (a Room's doors, car doors, free props) a static collider:
    bodies off, joints off, articulation roots removed. Shots that never touch them then step with the hands' finer
    PhysX settings, which the store's bodies break (real_scene6: per-iteration external forces gave NaN poses at the
    first reset)."""
    from pxr import PhysxSchema, Usd, UsdPhysics

    for prim in Usd.PrimRange(root):
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
            if prim.HasAPI(PhysxSchema.PhysxArticulationAPI):
                prim.RemoveAPI(PhysxSchema.PhysxArticulationAPI)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
        if prim.IsA(UsdPhysics.Joint):
            UsdPhysics.Joint(prim).CreateJointEnabledAttr(False)
