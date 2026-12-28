"""Lightweight URDF 3D Fingertip IK & Unified Task-Agnostic Hand Controller (Synergy + 3D Retargeting).

Implements the two-tier dexterous hand control architecture across all registered hands in
``scripts/dexhands/hand_registry.py`` (``wuji_hand2_1`` 20D, ``wuji_hand2_2`` 20D, ``sharpa_wave`` 22D,
``inspire_rh56dftp`` 6D active + 6D mimic):

  1. Macro / Standard Grasps (``SynergyCommand``):
     Task-agnostic ``(grasp_type, alpha in [0, 1], object_span_m, virtual_penetration_frac, wrap_style)``
     mapped via ``DexHandSpec`` synergy templates + actuator-aware virtual penetration (Wuji compliant
     5-8% virtual penetration; Sharpa W01 SE proximal-weighted ``MCP_FE``/``CMC_FE`` preload) + optional
     ``cradle_symmetric`` 4-finger backing before symmetric opposition (preventing thumb push-off tilt).

  2. Fine / Tool / Precision Manipulation (``FingertipCommand`` -> ``FingertipIKSolver``):
     Task-agnostic 3D fingertip pad targets ``{finger: pos_3d}`` (in ``ee_frame`` or ``world`` frame) +
     optional pad normals & inward virtual-penetration squeeze, solved per-finger in ``< 0.5 ms`` via
     decoupled active-set analytical-Jacobian Gauss-Newton with mimic-joint chain-rule support,
     physiological DIP-PIP arc coupling, and strict ``human_limits.clip_hand_human`` enforcement.

Pure-CPU at import and runtime (zero ``isaacsim``, ``omni``, ``pxr``, or ``mujoco`` imports).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from scripts.dexhands import human_limits as hl
from scripts.dexhands.hand_registry import DEXHAND_FINGERS, DexHandSpec, get_dexhand_spec
from scripts.dexhands.wholebody_ik import _as_rotation, _tf_matrix

WrapStyle = Literal["cradle_symmetric", "thumb_lead", "synchronous"]
IdleFingerMode = Literal["tuck", "preshape", "open", "keep"]


@dataclass(frozen=True)
class _FingerJointStep:
    origin: np.ndarray  # (4, 4)
    axis: np.ndarray | None  # (3,) unit axis if moving
    prismatic: bool
    active_idx: int | None  # index into active hand DOF vector (0..dof-1)
    multiplier: float = 1.0
    offset: float = 0.0


@dataclass(frozen=True)
class FingertipIKResult:
    """Result of a 3D fingertip IK solve across 1..5 fingers."""

    ok: bool
    q_hand: np.ndarray  # (dof,) rad, strictly within human_limits & contract limits
    tip_positions_ee: dict[str, np.ndarray]  # {finger: (3,) in ee_frame}
    tip_normals_ee: dict[str, np.ndarray]  # {finger: (3,) unit pad normal in ee_frame}
    per_finger_err_m: dict[str, float]  # {finger: Euclidean error in m}
    max_err_m: float


class FingertipIKSolver:
    """Decoupled per-finger analytical-Jacobian 3D fingertip pad IK for any ``DexHandSpec``.

    Supports direct-drive/independent hands (Wuji 20D, Sharpa 22D) as well as mimic-coupled hands
    (Inspire 6D) with exact mimic chain-rule Jacobians, physiological DIP-PIP coupling regularization,
    and mandatory ``human_limits.clip_hand_human`` bounds.
    """

    def __init__(
        self,
        spec_or_name: str | DexHandSpec = "wuji_hand2_1",
        *,
        side: str = "right",
        human_profile: str | None = None,
    ) -> None:
        if side not in ("left", "right"):
            raise ValueError(f"side must be 'left' or 'right', got {side!r}")
        self.spec = spec_or_name if isinstance(spec_or_name, DexHandSpec) else get_dexhand_spec(spec_or_name)
        self.side = side
        self.human_profile = human_profile
        self.ee_frame = self.spec.ee_frame(side)

        jnames, lowers, uppers = self.spec.load_joint_limits(side=side)
        self.joint_names = jnames
        self.dof = len(jnames)
        self.hw_limits = np.column_stack([np.asarray(lowers, float), np.asarray(uppers, float)])

        # Effective anatomical + hardware intersection bounds
        q_lo = hl.clip_hand_human(
            self.hw_limits[:, 0],
            self.hw_limits,
            hand_type=self.spec.name,
            joint_names=self.joint_names,
            side=self.side,
            profile=self.human_profile,
        )
        q_hi = hl.clip_hand_human(
            self.hw_limits[:, 1],
            self.hw_limits,
            hand_type=self.spec.name,
            joint_names=self.joint_names,
            side=self.side,
            profile=self.human_profile,
        )
        self.limits = np.column_stack([np.minimum(q_lo, q_hi), np.maximum(q_lo, q_hi)])

        active_index = {name: idx for idx, name in enumerate(self.joint_names)}
        xml_root = ET.parse(self.spec.urdf_path).getroot()
        joints_by_child: dict[str, ET.Element] = {}
        for j in xml_root.findall("joint"):
            ch = j.find("child")
            if ch is not None:
                joints_by_child[ch.attrib["link"]] = j

        # Pad offsets & outward pad normals in contact-link local frame (mirrored on right if needed)
        # Note: HandRig / URDF contact links already mirror geometry on right_*, while pad_local follows spec
        mirror_mat = (
            self.spec.hand_mirror_matrix() if (side == "right" and self.spec.name == "sharpa_wave") else np.eye(3)
        )
        self._pad_local: dict[str, np.ndarray] = {}
        self._pad_normal_local: dict[str, np.ndarray] = {}
        self._finger_steps: dict[str, tuple[_FingerJointStep, ...]] = {}
        self._finger_active_cols: dict[str, tuple[int, ...]] = {}
        self._pip_dip_pairs: dict[str, tuple[int, int] | None] = {}

        cmap = self.spec.contact_link_map(side)
        for finger in DEXHAND_FINGERS:
            tip_link = cmap[finger]
            raw_chain: list[ET.Element] = []
            cur = tip_link
            while cur != self.ee_frame:
                if cur not in joints_by_child:
                    raise RuntimeError(f"Cannot trace finger {finger!r} from {self.ee_frame!r} to {tip_link!r}")
                j = joints_by_child[cur]
                raw_chain.append(j)
                cur = j.find("parent").attrib["link"]

            steps: list[_FingerJointStep] = []
            cols_ordered: list[int] = []
            for j in reversed(raw_chain):
                orig_el = j.find("origin")
                xyz = (
                    np.fromstring(orig_el.attrib.get("xyz", "0 0 0"), sep=" ", dtype=np.float64)
                    if orig_el is not None
                    else np.zeros(3, dtype=np.float64)
                )
                rpy = (
                    np.fromstring(orig_el.attrib.get("rpy", "0 0 0"), sep=" ", dtype=np.float64)
                    if orig_el is not None
                    else np.zeros(3, dtype=np.float64)
                )
                jtype = j.attrib.get("type", "fixed")
                moving = jtype in ("revolute", "prismatic", "continuous")
                axis = None
                a_idx: int | None = None
                mult = 1.0
                offs = 0.0
                if moving:
                    ax_el = j.find("axis")
                    raw_ax = (
                        np.fromstring(ax_el.attrib.get("xyz", "0 0 1"), sep=" ", dtype=np.float64)
                        if ax_el is not None
                        else np.array([0.0, 0.0, 1.0], dtype=np.float64)
                    )
                    axis = raw_ax / max(float(np.linalg.norm(raw_ax)), 1e-12)
                    jname = j.attrib["name"]
                    mimic_el = j.find("mimic")
                    if jname in active_index:
                        a_idx = active_index[jname]
                    elif mimic_el is not None and mimic_el.attrib.get("joint") in active_index:
                        a_idx = active_index[mimic_el.attrib["joint"]]
                        mult = float(mimic_el.attrib.get("multiplier", 1.0))
                        offs = float(mimic_el.attrib.get("offset", 0.0))
                    if a_idx is not None and a_idx not in cols_ordered:
                        cols_ordered.append(a_idx)
                steps.append(
                    _FingerJointStep(
                        origin=_tf_matrix(xyz, rpy),
                        axis=axis,
                        prismatic=(jtype == "prismatic"),
                        active_idx=a_idx,
                        multiplier=mult,
                        offset=offs,
                    )
                )
            self._finger_steps[finger] = tuple(steps)
            self._finger_active_cols[finger] = tuple(cols_ordered)

            raw_pad = np.asarray(
                self.spec.thumb_pad_local if finger == "thumb" else self.spec.finger_pad_local,
                dtype=np.float64,
            )
            raw_nrm = np.asarray(self.spec.pad_normal_local, dtype=np.float64)
            raw_nrm = raw_nrm / max(float(np.linalg.norm(raw_nrm)), 1e-12)
            self._pad_local[finger] = mirror_mat @ raw_pad
            self._pad_normal_local[finger] = mirror_mat @ raw_nrm

            # Detect PIP & DIP indices for natural distal phalanx arc coupling on 4 non-thumb fingers
            pip_i: int | None = None
            dip_i: int | None = None
            for col in cols_ordered:
                low_n = self.joint_names[col].lower()
                if low_n.endswith("pip"):
                    pip_i = col
                elif low_n.endswith("dip"):
                    dip_i = col
            self._pip_dip_pairs[finger] = (pip_i, dip_i) if (pip_i is not None and dip_i is not None) else None

    def sanitize_q(self, q_hand: Sequence[float] | np.ndarray) -> np.ndarray:
        """Clip ``q_hand`` strictly to hardware AND ``human_limits.py`` anatomical bounds."""
        return hl.clip_hand_human(
            np.asarray(q_hand, dtype=np.float64).reshape(self.dof),
            self.hw_limits,
            hand_type=self.spec.name,
            joint_names=self.joint_names,
            side=self.side,
            profile=self.human_profile,
        )

    def fk_finger(
        self,
        finger: str,
        q_hand: Sequence[float] | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(tip_pos_ee, tip_normal_ee, jac_pos, jac_rot)`` wrt ``_finger_active_cols[finger]``."""
        q = np.asarray(q_hand, dtype=np.float64).reshape(self.dof)
        cols = self._finger_active_cols[finger]
        col_to_local = {c: k for k, c in enumerate(cols)}

        t = np.eye(4, dtype=np.float64)
        step_records: list[tuple[int, np.ndarray, np.ndarray, bool, float]] = []
        for step in self._finger_steps[finger]:
            t = t @ step.origin
            if step.axis is not None and step.active_idx is not None:
                val = step.multiplier * float(q[step.active_idx]) + step.offset
                w_pos = t[:3, 3].copy()
                w_ax = t[:3, :3] @ step.axis
                step_records.append((col_to_local[step.active_idx], w_pos, w_ax, step.prismatic, step.multiplier))
                m = np.eye(4, dtype=np.float64)
                if step.prismatic:
                    m[:3, 3] = step.axis * val
                else:
                    m[:3, :3] = Rotation.from_rotvec(step.axis * val).as_matrix()
                t = t @ m

        tip_pos = t[:3, 3] + t[:3, :3] @ self._pad_local[finger]
        tip_nrm = t[:3, :3] @ self._pad_normal_local[finger]

        n_c = len(cols)
        jac_p = np.zeros((3, n_c), dtype=np.float64)
        jac_r = np.zeros((3, n_c), dtype=np.float64)
        for loc_k, j_pos, j_ax, is_prism, mult in step_records:
            if is_prism:
                jac_p[:, loc_k] += mult * j_ax
            else:
                jac_p[:, loc_k] += mult * np.cross(j_ax, tip_pos - j_pos)
                jac_r[:, loc_k] += mult * j_ax
        return tip_pos, tip_nrm, jac_p, jac_r

    def fk_all_tips(
        self,
        q_hand: Sequence[float] | np.ndarray,
        *,
        ee_pos_w: Sequence[float] | np.ndarray | None = None,
        ee_rot_w: Rotation | Sequence[float] | np.ndarray | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Return ``(tip_positions, tip_normals)`` for all 5 fingers in ``ee_frame`` (or ``world`` if given)."""
        q = np.asarray(q_hand, dtype=np.float64).reshape(self.dof)
        r_w = _as_rotation(ee_rot_w) if ee_rot_w is not None else None
        p_w = np.asarray(ee_pos_w, dtype=np.float64).reshape(3) if ee_pos_w is not None else None
        pos_map: dict[str, np.ndarray] = {}
        nrm_map: dict[str, np.ndarray] = {}
        for f in DEXHAND_FINGERS:
            tp, tn, _, _ = self.fk_finger(f, q)
            if r_w is not None and p_w is not None:
                tp = p_w + r_w.apply(tp)
                tn = r_w.apply(tn)
            pos_map[f] = tp
            nrm_map[f] = tn
        return pos_map, nrm_map

    def idle_template(self, mode: IdleFingerMode) -> np.ndarray:
        """Return sanitized full-hand template for non-targeted fingers."""
        if mode == "tuck":
            base = np.asarray(self.spec.tripod_pinch_open_q, dtype=np.float64).copy()
            tuck_tail = np.asarray(self.spec.tuck_ring_pinky_q, dtype=np.float64)
            if len(tuck_tail) == self.dof:
                base = tuck_tail
            elif 0 < len(tuck_tail) < self.dof:
                base[self.dof - len(tuck_tail) :] = tuck_tail
            return self.sanitize_q(base)
        if mode == "preshape":
            return self.sanitize_q(self.spec.tripod_pinch_open_q)
        return self.sanitize_q(np.zeros(self.dof, dtype=np.float64))

    def solve(
        self,
        tip_targets: Mapping[str, Sequence[float] | np.ndarray],
        *,
        tip_normals: Mapping[str, Sequence[float] | np.ndarray] | None = None,
        frame: Literal["ee", "world"] = "ee",
        ee_pos_w: Sequence[float] | np.ndarray | None = None,
        ee_rot_w: Rotation | Sequence[float] | np.ndarray | None = None,
        seed_q: Sequence[float] | np.ndarray | None = None,
        idle_fingers: IdleFingerMode = "tuck",
        squeeze_m: float = 0.0,
        normal_weight: float = 0.025,
        dip_pip_ratio: float = 0.70,
        dip_pip_weight: float = 0.06,
        max_iters: int = 35,
        tol_m: float = 0.0025,
    ) -> FingertipIKResult:
        """Solve 3D fingertip pad targets to anatomical joint angles in ``< 0.5 ms``.

        Args:
            tip_targets: ``{finger_name: [x, y, z]}`` for 1..5 fingers (``'thumb'``, ``'index'``, ...).
            tip_normals: Optional desired outward pad normal unit vectors per finger.
            frame: ``'ee'`` (coordinates in ``spec.ee_frame(side)``) or ``'world'`` (requires ``ee_pos_w/ee_rot_w``).
            squeeze_m: Virtual penetration distance (m) shifting each active fingertip inward toward the
                pinch centroid to generate compliant PD contact force (recommended ``0.002..0.005`` m).
            idle_fingers: Posture for fingers omitted from ``tip_targets``
                (``'tuck'``, ``'preshape'``, ``'open'``, ``'keep'``).
        """
        if frame == "world":
            if ee_pos_w is None or ee_rot_w is None:
                raise ValueError("ee_pos_w and ee_rot_w are required when frame='world'")
            p_ee = np.asarray(ee_pos_w, dtype=np.float64).reshape(3)
            r_ee_inv = _as_rotation(ee_rot_w).inv()
            targets_ee = {
                f: r_ee_inv.apply(np.asarray(pt, dtype=np.float64).reshape(3) - p_ee) for f, pt in tip_targets.items()
            }
            normals_ee = (
                {f: r_ee_inv.apply(np.asarray(nv, dtype=np.float64).reshape(3)) for f, nv in tip_normals.items()}
                if tip_normals
                else {}
            )
        else:
            targets_ee = {f: np.asarray(pt, dtype=np.float64).reshape(3).copy() for f, pt in tip_targets.items()}
            normals_ee = (
                {f: np.asarray(nv, dtype=np.float64).reshape(3).copy() for f, nv in tip_normals.items()}
                if tip_normals
                else {}
            )

        # Optional inward virtual penetration toward centroid of active target tips
        if abs(float(squeeze_m)) > 1e-7 and len(targets_ee) >= 2:
            centroid = np.mean(np.stack(list(targets_ee.values()), axis=0), axis=0)
            for f, pt in list(targets_ee.items()):
                inward = centroid - pt
                dist = float(np.linalg.norm(inward))
                if dist > 1e-5:
                    targets_ee[f] = pt + min(float(squeeze_m), 0.45 * dist) * (inward / dist)

        base_idle = (
            self.sanitize_q(seed_q)
            if (idle_fingers == "keep" and seed_q is not None)
            else self.idle_template(idle_fingers if idle_fingers != "keep" else "preshape")
        )
        q_work = base_idle.copy()
        q_seed = self.sanitize_q(seed_q) if seed_q is not None else self.idle_template("preshape")
        for f in targets_ee:
            if f not in DEXHAND_FINGERS:
                raise ValueError(f"Unknown finger {f!r}; expected one of {DEXHAND_FINGERS}")
            for col in self._finger_active_cols[f]:
                q_work[col] = q_seed[col]

        # Solve each targeted finger independently (zero inter-branch coupling in serial palm tree)
        for f, p_des in targets_ee.items():
            cols = list(self._finger_active_cols[f])
            if not cols:
                continue
            lo = self.limits[cols, 0]
            hi = self.limits[cols, 1]
            qf = np.clip(q_work[cols], lo, hi)
            qf_pref = 0.5 * (lo + hi)
            col_to_local = {c: k for k, c in enumerate(cols)}
            pd_pair = self._pip_dip_pairs[f]
            n_des = normals_ee.get(f)
            if n_des is not None:
                n_des = n_des / max(float(np.linalg.norm(n_des)), 1e-12)

            for _ in range(int(max_iters)):
                q_work[cols] = qf
                tp, tn, jp, jr = self.fk_finger(f, q_work)
                ep = p_des - tp
                if float(np.linalg.norm(ep)) <= tol_m and n_des is None:
                    break

                rows_j = [jp]
                rows_e = [ep]
                if n_des is not None and normal_weight > 0.0:
                    # d(tn)/dq = -skew(tn) @ jr  -> align tn with n_des via tn x n_des rotation axis
                    en = float(normal_weight) * np.cross(tn, n_des)
                    rows_j.append(float(normal_weight) * jr)
                    rows_e.append(en)
                if pd_pair is not None and dip_pip_weight > 0.0:
                    lp = col_to_local[pd_pair[0]]
                    ld = col_to_local[pd_pair[1]]
                    row_c = np.zeros((1, len(cols)), dtype=np.float64)
                    row_c[0, ld] = float(dip_pip_weight)
                    row_c[0, lp] = -float(dip_pip_weight) * float(dip_pip_ratio)
                    ec = float(dip_pip_weight) * (float(dip_pip_ratio) * qf[lp] - qf[ld])
                    rows_j.append(row_c)
                    rows_e.append(np.array([ec], dtype=np.float64))

                j_mat = np.vstack(rows_j)
                e_vec = np.concatenate(rows_e)

                free = (hi - lo) >= 1e-7
                dq = np.zeros(len(cols), dtype=np.float64)
                for _ in range(2):
                    idx_f = np.flatnonzero(free)
                    if len(idx_f) == 0:
                        break
                    jf = j_mat[:, idx_f]
                    h_mat = jf.T @ jf + (0.012**2) * np.eye(len(idx_f))
                    pinv = np.linalg.solve(h_mat, jf.T)
                    bias_f = 0.015 * (qf_pref[idx_f] - qf[idx_f])
                    dq_f = pinv @ e_vec + (np.eye(len(idx_f)) - pinv @ jf) @ bias_f
                    dq = np.zeros(len(cols), dtype=np.float64)
                    dq[idx_f] = dq_f
                    stuck = ((qf <= lo + 1e-6) & (dq < 0.0)) | ((qf >= hi - 1e-6) & (dq > 0.0))
                    if not np.any(stuck & free):
                        break
                    free &= ~stuck

                max_step = float(np.max(np.abs(dq))) if len(dq) else 0.0
                if max_step > 0.28:
                    dq = dq * (0.28 / max_step)
                qf = np.clip(qf + dq, lo, hi)
            q_work[cols] = qf

        q_final = self.sanitize_q(q_work)
        tips_ee, nrms_ee = self.fk_all_tips(q_final)
        errs = {f: float(np.linalg.norm(targets_ee[f] - tips_ee[f])) for f in targets_ee}
        max_e = max(errs.values()) if errs else 0.0
        # Inspire has 1-2 active DOFs per finger (1D curve), so allow looser 12 mm planar projection tol
        ok_tol = max(float(tol_m), 0.014 if self.dof <= 8 else 0.006)
        return FingertipIKResult(
            ok=bool(max_e <= ok_tol),
            q_hand=q_final,
            tip_positions_ee=tips_ee,
            tip_normals_ee=nrms_ee,
            per_finger_err_m=errs,
            max_err_m=max_e,
        )


@dataclass(frozen=True)
class SynergyCommand:
    """Task-agnostic macro grasp command driven by scalar closure ``alpha in [0, 1]``."""

    grasp_type: str = "power_cylindrical"  # power_cylindrical | power_spherical | tripod_pinch | handle_hook
    alpha: float = 0.0  # 0.0 = open preshape, 1.0 = full contact + virtual penetration
    object_span_m: float = 0.060  # object diameter / width in meters
    virtual_penetration_frac: float = 0.07  # 5-8% extra flexion penetration for compliant PD holding force
    wrap_style: WrapStyle = "cradle_symmetric"


@dataclass(frozen=True)
class FingertipCommand:
    """Task-agnostic fine-manipulation 3D fingertip target command."""

    tip_targets: Mapping[str, Sequence[float] | np.ndarray]
    tip_normals: Mapping[str, Sequence[float] | np.ndarray] | None = None
    frame: Literal["ee", "world"] = "ee"
    squeeze_m: float = 0.003
    idle_fingers: IdleFingerMode = "tuck"


class UnifiedHandController:
    """Unified controller bridging ``SynergyCommand`` (macro) and ``FingertipCommand`` (fine 3D IK).

    Automatically applies hand-specific physical actuator tuning:
      - **Wuji 2.1 / 2.2 (20D direct-drive)**: smooth 5-8% virtual penetration across flexion joints,
        strict ``>= 0`` zero-hyperextension & ``[-48, +20] deg`` thumb abduction guard.
      - **Sharpa Wave / W01 SE (22D)**: proximal-weighted preload (distributing virtual penetration
        into stiffer ``MCP_FE`` & ``thumb CMC_FE`` along ``sign(q_closed - q_open)`` so compliant
        distal ``PIP/DIP`` joints never buckle or invert ``thumb_IP``).
      - **Inspire RH56DFTP (6D mimic)**: calibrated active-joint closure scaling.
    """

    SPAN_BOUNDS_BY_TYPE: Mapping[str, tuple[float, float]] = {
        "power_cylindrical": (0.042, 0.095),
        "power_spherical": (0.045, 0.095),
        "tripod_pinch": (0.008, 0.070),
        "handle_hook": (0.014, 0.048),
    }

    def __init__(
        self,
        spec_or_name: str | DexHandSpec = "wuji_hand2_1",
        *,
        side: str = "right",
        human_profile: str | None = None,
    ) -> None:
        self.ik = FingertipIKSolver(spec_or_name, side=side, human_profile=human_profile)
        self.spec = self.ik.spec
        self.side = side
        self.dof = self.ik.dof

    def resolve_synergy_keyframes(
        self,
        grasp_type: str = "power_cylindrical",
        object_span_m: float = 0.060,
        virtual_penetration_frac: float = 0.07,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(q_preshape, q_closed_with_penetration)`` for ``(grasp_type, object_span_m)``."""
        lo_w, hi_w = self.SPAN_BOUNDS_BY_TYPE.get(grasp_type, (0.035, 0.090))
        # t = 0 -> largest object span; t = 1 -> smallest/tightest object span
        size_t = float(np.clip((hi_w - float(object_span_m)) / max(hi_w - lo_w, 1e-6), 0.0, 1.0))

        if grasp_type == "tripod_pinch":
            q_open = np.asarray(self.spec.tripod_pinch_open_q, dtype=np.float64)
            q_full = np.asarray(self.spec.tripod_pinch_closed_q, dtype=np.float64)
            # Blend closed depth with object thickness (thicker object stops slightly earlier, +penetration)
            close_blend = float(np.clip(0.55 + 0.45 * size_t + float(virtual_penetration_frac), 0.35, 1.12))
            q_pre = self.ik.sanitize_q(q_open)
            q_tgt = q_open + close_blend * (q_full - q_open)
            # Keep tucked ring/pinky fixed on tripod_pinch
            n_act = int(self.spec.pinch_active_joints)
            if n_act < self.dof:
                q_tgt[n_act:] = q_open[n_act:]
            return q_pre, self._apply_actuator_preload(q_pre, q_tgt, float(virtual_penetration_frac))

        tpl = getattr(self.spec, grasp_type, None)
        if tpl is None:
            tpl = self.spec.power_cylindrical
        q_pre = self.ik.sanitize_q(np.asarray(tpl.preshape_q, dtype=np.float64))
        q_t0 = np.asarray(tpl.target_t0_q, dtype=np.float64)
        q_t1 = np.asarray(tpl.target_t1_q, dtype=np.float64)
        q_nom = q_t0 + size_t * (q_t1 - q_t0)
        return q_pre, self._apply_actuator_preload(q_pre, q_nom, float(virtual_penetration_frac))

    def _apply_actuator_preload(
        self,
        q_pre: np.ndarray,
        q_nom: np.ndarray,
        pen_frac: float,
    ) -> np.ndarray:
        """Apply actuator-aware virtual penetration without flipping distal phalanges."""
        pf = float(np.clip(pen_frac, 0.0, 0.25))
        if pf <= 1e-6:
            return self.ik.sanitize_q(q_nom)

        delta = q_nom - q_pre
        weights = np.ones(self.dof, dtype=np.float64)
        # Never push abduction/adduction joints into extra penetration (prevents finger scissoring)
        for aa_i in self.spec.mcp_aa_indices:
            if 0 <= aa_i < self.dof:
                weights[aa_i] = 0.0

        if self.spec.name == "sharpa_wave":
            # Sharpa W01 SE proximal-weighted preload: weight proximal MCP_FE / thumb CMC_FE 1.35x,
            # distal PIP/DIP/IP 0.55x strictly along sign(q_nom - q_pre)
            for idx, jn in enumerate(self.ik.joint_names):
                low = jn.lower()
                if "mcp_fe" in low or "cmc_fe" in low:
                    weights[idx] = 1.35
                elif "pip" in low or "dip" in low or low.endswith("_ip"):
                    weights[idx] = 0.55
                elif "_aa" in low:
                    weights[idx] = 0.0
        elif "wuji" in self.spec.name:
            # Wuji direct-drive compliant wrap: keep thumb_cmc_abd steady so O-ring opposition stays circular
            if self.dof >= 20:
                weights[1] = 0.0

        q_pen = q_nom + pf * weights * delta
        return self.ik.sanitize_q(q_pen)

    def evaluate_synergy(self, cmd: SynergyCommand) -> np.ndarray:
        """Map ``SynergyCommand`` at scalar ``alpha in [0, 1]`` to sanitized joint targets."""
        q_pre, q_closed = self.resolve_synergy_keyframes(
            grasp_type=cmd.grasp_type,
            object_span_m=cmd.object_span_m,
            virtual_penetration_frac=cmd.virtual_penetration_frac,
        )
        a = float(np.clip(cmd.alpha, 0.0, 1.0))
        th_n = int(self.spec.thumb_joint_count)

        if cmd.wrap_style == "synchronous" or cmd.grasp_type == "tripod_pinch":
            return self.ik.sanitize_q(q_pre + a * (q_closed - q_pre))

        if cmd.wrap_style == "thumb_lead":
            # Thumb opposes early (reaches 1.0 by alpha=0.65); 4 fingers ramp smoothly across [0.15, 1.0]
            a_th = float(np.clip(a / 0.65, 0.0, 1.0))
            a_fg = float(np.clip((a - 0.15) / 0.85, 0.0, 1.0))
        else:
            # Default "cradle_symmetric" (anti-push-off):
            # 4 fingers establish a backing cradle slightly ahead (reaching 50% at alpha=0.38) while thumb
            # opposes without shoving; from alpha in [0.40, 1.0], both sides close symmetrically together!
            a_fg = float(np.clip(1.25 * a if a < 0.40 else 0.50 + (a - 0.40) / 0.60 * 0.50, 0.0, 1.0))
            a_th = float(np.clip(0.85 * a if a < 0.40 else 0.34 + (a - 0.40) / 0.60 * 0.66, 0.0, 1.0))

        q_out = q_pre.copy()
        q_out[:th_n] = q_pre[:th_n] + a_th * (q_closed[:th_n] - q_pre[:th_n])
        q_out[th_n:] = q_pre[th_n:] + a_fg * (q_closed[th_n:] - q_pre[th_n:])
        return self.ik.sanitize_q(q_out)

    def compute_command(
        self,
        cmd: SynergyCommand | FingertipCommand,
        *,
        seed_q: Sequence[float] | np.ndarray | None = None,
        ee_pos_w: Sequence[float] | np.ndarray | None = None,
        ee_rot_w: Rotation | Sequence[float] | np.ndarray | None = None,
    ) -> np.ndarray:
        """Unified entry point converting either ``SynergyCommand`` or ``FingertipCommand`` to ``q_hand``."""
        if isinstance(cmd, SynergyCommand):
            return self.evaluate_synergy(cmd)
        res = self.ik.solve(
            cmd.tip_targets,
            tip_normals=cmd.tip_normals,
            frame=cmd.frame,
            ee_pos_w=ee_pos_w,
            ee_rot_w=ee_rot_w,
            seed_q=seed_q,
            idle_fingers=cmd.idle_fingers,
            squeeze_m=cmd.squeeze_m,
        )
        return res.q_hand


__all__ = [
    "FingertipCommand",
    "FingertipIKResult",
    "FingertipIKSolver",
    "IdleFingerMode",
    "SynergyCommand",
    "UnifiedHandController",
    "WrapStyle",
]
