"""Lay out Dynamic/shoelace/00001 (bow knot) for asset_client submit and its platform preview for publish.

The asset is imported unchanged from the bow-solver-20261104 export (bow_knot_20261112.zip), not generated here.
RUN holds src/ (object.usdz, visual_snapshot.usdc, metadata.json from the package), smoke/ (check_shoelace_bowknot.py
output) and media/ (render_model.py output). MESH_SHA256 hashes the rest link centres /rope/link_000..223 (prim
translations, float32, m, asset frame); REGISTRATION_SHA256 is deformables.registration_fingerprint of the platform
spec.json (mass_g None, dimensions_mm free text).

Usage: python scripts/objects/import_shoelace_bowknot.py RUN SUBMIT_ROOT
"""

import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import uuid

RUN = Path(sys.argv[1])
SUBMIT = Path(sys.argv[2])
OID = "Dynamic/shoelace/00001"
MESH_SHA256 = "e0a131256c727197d64de93ce067b1f48aed66334c6ccde56559136b20396264"
REGISTRATION_SHA256 = "2e0a2a73cafe5a01762566a4dcf4567015d001e56bd7e51947ba7cbf899a3f54"

src = json.loads((RUN / "src/metadata.json").read_text())
smoke = json.loads((RUN / "smoke/smoke_report.json").read_text())
m = smoke["metrics"]
asset = SUBMIT / "Assets/Object/Real2Sim" / OID
asset.mkdir(parents=True, exist_ok=False)
for name in ("object.usdz", "visual_snapshot.usdc"):
    shutil.copy2(RUN / "src" / name, asset / name)
usdz_sha = hashlib.sha256((asset / "object.usdz").read_bytes()).hexdigest()

lo, hi = src["geometry"]["bounds_m"]
size = src["physics"]["size"]
corners = [[(lo, hi)[i][0], (lo, hi)[j][1], (lo, hi)[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)]
known_issues = [
    "High-frequency oscillation when the tail is pulled with 10 N (source run bow-solver-20261104: ~860 Hz "
    "component, per-step peak segment speed ~21 m/s); not re-run here.",
    "Settle smoke test 2026-11-12: positions at rest (<= 3 um per 20 ms over the last 0.5 s) while PhysX keeps "
    "reporting rigid-body speeds of ~0.28 m/s (1.14 m/s right after reset); cause not identified.",
    "Material parameters (mass, friction, joint stiffness) are estimates from the source simulation, not calibrated "
    "on the real shoelace.",
    "Bow shape is the simulation's final frame, not a scan of a real tied bow; knot topology not independently "
    "validated.",
]
meta = {
    "uuid": str(uuid.uuid5(uuid.NAMESPACE_URL, "robodojo:Real2Sim/" + OID)),
    "physics": src["physics"],
    "geometry": {
        "aligned_bbox": {"vertices": corners, "extents": size},
        "oriented_bbox": {"vertices": corners, "extents": size},
        "bbox": size,
        "center": src["geometry"]["center"],
        "bounds_m": [lo, hi],
    },
    "active": {},
    "passive": {},
    "backend": "isaac_physx_rigid_chain",
    "deformable": {
        "family": "rope",
        "mesh_sha256": MESH_SHA256,
        "mesh_sha256_of": "rest link centres /rope/link_000..link_223 (prim translations, float32, m, asset frame, "
        "link order)",
    },
    "schema": "maximal-coordinate chain: one UsdPhysics rigid body per link /rope/link_### (capsule-like collider, "
    "visual cylinder + sphere), UsdPhysics D6 joints /rope/joint_### between neighbours, fixed joints "
    "/rope/eyelet_99 and /rope/eyelet_125 to the kinematic body /rope/anchor_frame (no articulation, no "
    "PhysicsScene inside the asset)",
    "default_prim": "/rope",
    "units": "m",
    "up_axis": "Z",
    "links": src["links"],
    "anchors": src["anchors"],
    "requires": src["requires"],
    "static_view_file": "visual_snapshot.usdc",
    "real_material_calibrated": False,
    "status": "experimental_known_pull_jitter",
    "known_issues": known_issues,
    "source": {
        "run": src["source_run"],
        "state": src["source_state"],
        "package": "bow_knot_20261112.zip (object.usdz, visual_snapshot.usdc unchanged)",
        "physical_object": "yellow-blue shoelace (registrant-confirmed); shape from simulation, no photos",
    },
    "smoke_test": "platform preview/smoke_report.json (2026-11-12, SceneManager dynamic loader, 2 s settle)",
    "object_sha256": usdz_sha,
}
(asset / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
desc = {
    "caption": {
        "name": ["shoelace bow", "bow knot", "鞋带蝴蝶结"],
        "color": ["yellow", "blue"],
        "material": ["shoelace", "rope"],
        "size": ["16 cm long", "about 3 mm thick"],
        "function": ["untying", "pulling a tail", "tying practice"],
    },
    "description": [
        "Yellow and blue shoelace tied into a bow, about 160 x 35 x 22 mm and 2 g; PhysX chain of 224 rigid 3 mm "
        "segments held at the knot by an internal anchor. Experimental: jitters when a tail is pulled, material "
        "not calibrated."
    ],
}
(asset / "description.json").write_text(json.dumps(desc, indent=4, ensure_ascii=False) + "\n")

ev = "preview/smoke_report.json"
checks = {
    "geometry_mass": {
        "status": "pass",
        "evidence": f"{ev}: project factory loads 224 dynamic links (224 x 9 mg = 2.016 g), 223 D6 + 2 fixed joints, "
        "anchors on links 99/125 to kinematic /rope/anchor_frame; link bbox t0 "
        f"{m['bbox_t0_mm']} mm; per-link CCD, 255/1 solver iterations as authored",
    },
    "deformation": {
        "status": "fail",
        "evidence": "source run bow-solver-20261104 (evidence/README.md, comparison.json): 10 N tail pull shows "
        "high-frequency oscillation (~860 Hz component, per-step peak segment speed ~21 m/s); not fixed, not re-run "
        "on this package",
    },
    "contact": {
        "status": "pass",
        "evidence": f"{ev}: 2 s on a fixed table (TGS, dt 0.5 ms, scene CCD, CPU PhysX): finite, lowest link centre "
        f"{m['min_centre_z_m'] * 1000:.2f} mm (= radius), centroid drift {m['centroid_drift_mm']:.2f} mm, max link "
        f"displacement {m['segment_displacement_mm']['max']:.2f} mm, max adjacent-distance change "
        f"{m['max_adjacent_distance_change_mm']:.3f} mm",
    },
    "self_collision": {"status": "pending", "evidence": "not tested separately on this package"},
    "reset_state": {
        "status": "pending",
        "evidence": f"{ev}: after world.reset() link positions return to t0 within "
        f"{m['reset_max_position_error_mm']:.3f} mm, but reported link speed is {m['reset_max_speed_m_s']:.2f} m/s "
        "(expected 0); not passed",
    },
    "shutdown": {"status": "pending", "evidence": "not run as a separate check (test processes exited, GPU freed)"},
    "material_fit": {"status": "pending", "evidence": "not calibrated: mass/friction/joint parameters are estimates"},
    "bend_twist": {"status": "pending", "evidence": "bending and twist not tested on this package"},
}
check = {
    "mesh_sha256": MESH_SHA256,
    "registration_sha256": REGISTRATION_SHA256,
    "material_calibrated": False,
    "status_label": "experimental_known_pull_jitter",
    "checks": checks,
    "diagnostics": {
        "settle_2s": {
            "criteria": smoke["criteria"],
            "checks": smoke["checks"],
            "settle_passed": smoke["settle_passed"],
            "final_max_reported_speed_m_s": m["final_max_speed_m_s"],
            "peak_reported_speed_m_s": m["peak_max_speed_m_s"],
            "position_change_last_0_5s_um_per_20ms_max": 3,
            "note": "positions at rest but reported PhysX speeds stay ~0.28 m/s; cause not identified",
        },
        "realtime_factor": m["realtime_factor"],
        "loader": smoke["loader"],
    },
    "known_issues": known_issues,
    "notes": {
        "pull_stability": "known failing (source run); no pulling test in this smoke test",
        "physics_dt": "requires TGS, 0.5 ms, scene CCD, external forces every iteration (metadata.requires)",
    },
    "run_dir": str(RUN),
    "checked_at": time.strftime("%Y-%m-%d %H:%M:%S"),
}
prev = RUN / "publish_preview"
prev.mkdir(exist_ok=False)
shutil.copy2(RUN / "media" / OID / "preview/00_model.png", prev / "00_model.png")
for f in (
    "01_rest_t0_oblique.png",
    "01_rest_t0_side.png",
    "02_settle_2s_oblique.png",
    "02_settle_2s_side.png",
    "smoke_report.json",
):
    shutil.copy2(RUN / "smoke" / f, prev / f)
(prev / "deformable_check.json").write_text(json.dumps(check, indent=1, ensure_ascii=False) + "\n")
print("asset", sorted(p.name for p in asset.iterdir()), "preview", sorted(p.name for p in prev.iterdir()))
