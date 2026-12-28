"""Joints of the fixed-base articulations a Room USD brings along (car doors, room doors, drawers: real_scene6). They
are not scene-manager objects: the Room stays on the stage between episodes, so whatever a task opened stays open
unless the task puts it back, and a task reads or writes the joints through a PhysX articulation view of its own."""

from isaacsim.core.simulation_manager import SimulationManager
import numpy as np
from pxr import Usd, UsdPhysics
import torch


class RoomJoints:
    """Every articulation root under `room_prim` (the env's Room prim path), by its path relative to the Room."""

    def __init__(self, stage, room_prim, device):
        self.room, self.device = room_prim, device
        prim = stage.GetPrimAtPath(room_prim)
        self.roots = [
            str(p.GetPath())[len(room_prim) + 1 :]
            for p in Usd.PrimRange(prim)
            if p.HasAPI(UsdPhysics.ArticulationRootAPI)
        ]
        self.views = {}
        self.idx = torch.tensor([0], dtype=torch.int32, device=device)

    def view(self, rel):
        if rel not in self.views:
            self.views[rel] = SimulationManager.get_physics_sim_view().create_articulation_view(f"{self.room}/{rel}")
        return self.views[rel]

    def names(self, rel):
        return list(self.view(rel).shared_metatype.dof_names)

    def positions(self, rel):
        """Joint positions (rad, m) of articulation `rel`, in names(rel) order."""
        return self.view(rel).get_dof_positions()[0].cpu().numpy()

    def position(self, rel, joint):
        return float(self.positions(rel)[self.names(rel).index(joint)])

    def set(self, rel, values=None):
        """Put articulation `rel`'s joints at `values` ({joint: position}; the rest closed, at 0) and at rest."""
        view = self.view(rel)
        q = np.zeros(len(self.names(rel)), dtype=np.float32)
        for joint, value in (values or {}).items():
            q[self.names(rel).index(joint)] = value
        view.set_dof_positions(torch.tensor(q[None], device=self.device), self.idx)
        view.set_dof_velocities(torch.zeros((1, len(q)), device=self.device), self.idx)

    def damp(self, rel, damping, max_force=1000.0):
        """Viscous damping (N m s/rad on hinges) on all of articulation `rel`'s joints, as a real door's hinge friction
        and check strap: an undamped door the hand starts pulling swings out freely (into the robot, 11-16)."""
        n = len(self.names(rel))
        view = self.view(rel)
        view.set_dof_stiffnesses(torch.zeros((1, n), device=self.device), self.idx)
        view.set_dof_dampings(torch.full((1, n), float(damping), device=self.device), self.idx)
        view.set_dof_max_forces(torch.full((1, n), float(max_force), device=self.device), self.idx)

    def drive(self, rel, targets, stiffness, damping):
        """Position-drive articulation `rel`'s joints to `targets` ({joint: position}, the rest held where they are)
        with `stiffness` / `damping` on every joint; stiffness 0 frees them again (a door the task swings itself)."""
        view, names = self.view(rel), self.names(rel)
        q = torch.tensor(self.positions(rel)[None], dtype=torch.float32, device=self.device)
        for joint, value in targets.items():
            q[0, names.index(joint)] = value
        n = len(names)
        view.set_dof_stiffnesses(torch.full((1, n), float(stiffness), device=self.device), self.idx)
        view.set_dof_dampings(torch.full((1, n), float(damping), device=self.device), self.idx)
        view.set_dof_position_targets(q, self.idx)

    def close_all(self):
        for rel in self.roots:
            self.set(rel)


class RoomBodies:
    """The Room's free rigid props (real_scene6 Background/Props/...), by their paths relative to the Room: like its
    joints they stay where the last episode left them, so a task that moves one puts it where it wants it."""

    def __init__(self, room_prim, device):
        self.room, self.device = room_prim, device
        self.views = {}
        self.idx = torch.tensor([0], dtype=torch.int32, device=device)

    def view(self, rel):
        if rel not in self.views:
            self.views[rel] = SimulationManager.get_physics_sim_view().create_rigid_body_view(f"{self.room}/{rel}")
        return self.views[rel]

    def pose(self, rel):
        """World position and xyzw quaternion of prop `rel`."""
        t = self.view(rel).get_transforms()[0].cpu().numpy()
        return t[:3], t[3:]

    def place(self, rel, pos, quat_xyzw=(0.0, 0.0, 0.0, 1.0)):
        """Put prop `rel` at world `pos` (turned by `quat_xyzw`), at rest."""
        view = self.view(rel)
        pose = torch.tensor([[*pos, *quat_xyzw]], dtype=torch.float32, device=self.device)
        view.set_transforms(pose, self.idx)
        view.set_velocities(torch.zeros((1, 6), device=self.device), self.idx)

    def set_mass(self, rel, mass):
        """Prop `rel`'s mass (kg); PhysX takes masses on the CPU, whatever the sim device."""
        view = self.view(rel)
        masses = view.get_masses().cpu().clone()
        masses[:] = float(mass)
        view.set_masses(masses, self.idx.cpu())
