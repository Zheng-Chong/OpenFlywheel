"""Unit & loopback integration tests for 61-D stereo EWAM eval server & client.

Covers:
  1. 61-D state packing & action unpacking (including mobile-base zero-velocity lock & NaN/dim guards).
  2. Horizontal stereo stitching (480x640 -> 288x768 exact 0.6x zero-padding, CHW/JPEG decode, non-4:3 pad).
  3. Norm-stats loading (`--norm-stats` override, std floor, `"observation.state"` vs `"state"` keys, dim errors).
  4. Action chunk upsampling (`16 -> 48` at stride 3, state-anchored vs unanchored, horizon truncation, NaN guard).
  5. Checkpoint & config resolution (`pytorch_model_0.bin`, `mp_rank_00_model_states.pt`, `config.json`, YAML).
  6. Live loopback WebSocket server (`serve_ewam_g1d_dex61.serve` + `/healthz`) driven by
     `remote_policy_dex61.run_episode` on BOTH Pick and Place mock envs:
       - Place invokes `plugin.Episode(env)` BEFORE frame 0 `env.get_obs()`.
       - Policy-agnostic `plugin.audit(priv, quality)` runs for both passing and failing episodes.
       - Sidecar JSON is strictly valid (NaNs sanitized) and contains expected audit metrics.
"""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path
import socket
import threading
from types import SimpleNamespace
import urllib.request

import numpy as np
from PIL import Image
import pytest

from scripts.datagen.plugins import (
    g1d_pick_beverage_row_sharpa as pick_plugin,
    g1d_place_beverage_sharpa as place_plugin,
)
from scripts.g1d import remote_policy_dex61 as client, serve_ewam_g1d_dex61 as srv


def _make_obs(seed: int = 0, *, left_val: int = 40, right_val: int = 200) -> dict:
    rng = np.random.default_rng(seed)
    return {
        "state": {
            "left_arm_joint_state": rng.uniform(-1.0, 1.0, size=(7,)).astype(np.float32),
            "left_ee_joint_state": rng.uniform(0.0, 1.0, size=(22,)).astype(np.float32),
            "right_arm_joint_state": rng.uniform(-1.0, 1.0, size=(7,)).astype(np.float32),
            "right_ee_joint_state": rng.uniform(0.0, 1.0, size=(22,)).astype(np.float32),
            "waist_joint_state": np.array([0.02, 0.15], dtype=np.float32),
            "lift_joint_state": np.array([0.18], dtype=np.float32),
        },
        "vision": {
            "cam_head": {"color": np.full((480, 640, 3), left_val, dtype=np.uint8)},
            "cam_head_right": {"color": np.full((480, 640, 3), right_val, dtype=np.uint8)},
        },
    }


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_pack_unpack_61d_roundtrip_and_mobile_lock():
    obs = _make_obs(7)
    vec = client.pack_state61(obs)
    assert vec.shape == (61,)
    assert vec.dtype == np.float32
    np.testing.assert_allclose(vec[0:7], obs["state"]["left_arm_joint_state"])
    np.testing.assert_allclose(vec[7:29], obs["state"]["left_ee_joint_state"])
    np.testing.assert_allclose(vec[29:36], obs["state"]["right_arm_joint_state"])
    np.testing.assert_allclose(vec[36:58], obs["state"]["right_ee_joint_state"])
    np.testing.assert_allclose(vec[58:60], obs["state"]["waist_joint_state"])
    np.testing.assert_allclose(vec[60:61], obs["state"]["lift_joint_state"])

    act_fixed = client.unpack_action61(vec, mobile_base=False)
    assert "base_velocity" not in act_fixed
    assert act_fixed["left_arm_joint_state"].shape == (7,)
    assert act_fixed["left_ee_joint_state"].shape == (22,)
    assert act_fixed["right_arm_joint_state"].shape == (7,)
    assert act_fixed["right_ee_joint_state"].shape == (22,)
    assert len(act_fixed["waist_joint_state"]) == 2
    assert len(act_fixed["lift_joint_state"]) == 1
    np.testing.assert_allclose(act_fixed["waist_joint_state"], [0.02, 0.15], atol=1e-6)
    np.testing.assert_allclose(act_fixed["lift_joint_state"], [0.18], atol=1e-6)

    act_mobile = client.unpack_action61(vec, mobile_base=True)
    assert act_mobile["base_velocity"] == [0.0, 0.0]

    # Hand-limit clamping keeps out-of-range flow-matching predictions inside URDF limits
    lim = np.column_stack([np.zeros(22), np.full(22, 0.5)])
    extreme = vec.copy()
    extreme[7:29] = -0.25
    extreme[36:58] = 1.75
    clamped_row, n_clipped = client.clamp_action61(extreme, hand_limits={"left": lim, "right": lim})
    assert n_clipped == 2
    np.testing.assert_allclose(clamped_row[7:29], 0.0)
    np.testing.assert_allclose(clamped_row[36:58], 0.5)
    act_clamped = client.unpack_action61(extreme, hand_limits={"left": lim, "right": lim})
    np.testing.assert_allclose(act_clamped["left_ee_joint_state"], 0.0)
    np.testing.assert_allclose(act_clamped["right_ee_joint_state"], 0.5)

    # Error paths: missing key, wrong dim, non-finite
    bad_obs = _make_obs(1)
    del bad_obs["state"]["lift_joint_state"]
    with pytest.raises(KeyError, match="lift_joint_state"):
        client.pack_state61(bad_obs)

    bad_vec = vec.copy()
    bad_vec[12] = np.nan
    with pytest.raises(ValueError, match="NaN|Inf"):
        client.unpack_action61(bad_vec)

    with pytest.raises(ValueError, match="61-D"):
        client.unpack_action61(np.zeros((16,), dtype=np.float32))


def test_stereo_horizontal_stitch_and_jpeg_decode():
    left = np.full((480, 640, 3), (10, 20, 30), dtype=np.uint8)
    right = np.full((480, 640, 3), (200, 150, 100), dtype=np.uint8)
    canvas = srv.stitch_stereo_horizontal(left, right, (288, 768))
    assert canvas.shape == (288, 768, 3)
    assert canvas.dtype == np.uint8
    # Exact 0.6x scale of 480x640 -> 288x384 has zero black border
    assert np.all(canvas[:, :384] == np.array([10, 20, 30], dtype=np.uint8))
    assert np.all(canvas[:, 384:] == np.array([200, 150, 100], dtype=np.uint8))

    # Non-4:3 input (square 200x200) must get centered horizontal black padding inside 288x384 panel
    sq = np.full((200, 200, 3), 255, dtype=np.uint8)
    padded = srv.resize_with_padding(sq, (288, 384))
    assert padded.shape == (288, 384, 3)
    assert int(padded[:, 0].max()) == 0
    assert int(padded[:, 383].max()) == 0
    assert int(padded[144, 192, 0]) == 255

    # JPEG bytes & CHW float [0, 1] decode
    buf = io.BytesIO()
    Image.fromarray(left).save(buf, format="JPEG", quality=95)
    dec_jpg = srv.decode_frame(buf.getvalue())
    assert dec_jpg.shape == (480, 640, 3) and dec_jpg.dtype == np.uint8

    chw = np.full((3, 64, 80), 0.5, dtype=np.float32)
    dec_chw = srv.decode_frame(chw)
    assert dec_chw.shape == (64, 80, 3) and dec_chw.dtype == np.uint8
    assert abs(int(dec_chw[0, 0, 0]) - 127) <= 1


def test_norm_stats_loading_and_roundtrip(tmp_path: Path):
    mean_a = np.linspace(-0.5, 0.5, 61, dtype=np.float32)
    std_a = np.full((61,), 0.2, dtype=np.float32)
    std_a[21] = 1e-6  # below floor -> floored to 1e-4
    mean_s = mean_a + 0.05
    std_s = std_a.copy()

    stats_file = tmp_path / "stage2_beverage_norm_stats.json"
    stats_file.write_text(
        json.dumps(
            {
                "action": {"mean": mean_a.tolist(), "std": std_a.tolist()},
                "observation.state": {"mean": mean_s.tolist(), "std": std_s.tolist()},
            }
        ),
        encoding="utf-8",
    )
    a_norm, s_norm = srv.load_norm_stats(stats_file)
    assert a_norm.dim == 61 and s_norm.dim == 61
    assert np.isclose(a_norm.std[21], 1e-4)

    x = np.linspace(-0.2, 0.8, 61, dtype=np.float32)
    z = a_norm.normalize(x)
    x_rec = a_norm.denormalize(z)
    np.testing.assert_allclose(x_rec, x, atol=1e-5)

    # Optional clip on normalized state
    z_clip = s_norm.normalize(x + 10.0, clip=5.0)
    assert float(z_clip.max()) <= 5.0 and float(z_clip.min()) >= -5.0

    # Negative std must be rejected rather than silently floored
    with pytest.raises(ValueError, match="non-negative"):
        srv.StandardNormalizer(np.zeros(61, dtype=np.float32), np.full(61, -0.1, dtype=np.float32))

    # Wrong dim raises
    bad_file = tmp_path / "bad_dim.json"
    bad_payload = {
        "action": {"mean": [0.0] * 16, "std": [1.0] * 16},
        "state": {"mean": [0.0] * 16, "std": [1.0] * 16},
    }
    bad_file.write_text(json.dumps(bad_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="!= expected 61"):
        srv.load_norm_stats(bad_file)


def test_upsample_action_chunk_16_to_48():
    state = np.zeros((61,), dtype=np.float32)
    # Linear ramp: action i sits at t = 3*(i+1) with value 3*(i+1)
    chunk16 = np.stack([np.full((61,), 3.0 * (i + 1), dtype=np.float32) for i in range(16)], axis=0)

    dense = srv.upsample_action_chunk(state, chunk16, downsample_rate=3, horizon=48, include_current_state=True)
    assert dense.shape == (48, 61)
    expected = np.arange(1, 49, dtype=np.float32)[:, None] * np.ones((1, 61), dtype=np.float32)
    np.testing.assert_allclose(dense, expected, atol=1e-5)

    # Horizon truncation
    short = srv.upsample_action_chunk(state, chunk16, downsample_rate=3, horizon=24, include_current_state=True)
    assert short.shape == (24, 61)
    np.testing.assert_allclose(short, expected[:24], atol=1e-5)

    # Unanchored mode
    unanchored = srv.upsample_action_chunk(state, chunk16, downsample_rate=3, horizon=48, include_current_state=False)
    assert unanchored.shape == (48, 61)
    np.testing.assert_allclose(unanchored[0], chunk16[0], atol=1e-5)
    np.testing.assert_allclose(unanchored[-1], chunk16[-1], atol=1e-5)

    # Non-finite guard
    bad = chunk16.copy()
    bad[5, 3] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        srv.upsample_action_chunk(state, bad, downsample_rate=3)


def test_resolve_checkpoint_and_config(tmp_path: Path):
    ckpt_dir = tmp_path / "checkpoint_step_40000"
    ckpt_dir.mkdir()
    bin_file = ckpt_dir / "pytorch_model_0.bin"
    bin_file.write_bytes(b"dummy")
    cfg_file = ckpt_dir / "config.json"
    cfg_file.write_text(json.dumps({"common": {"state_dim": 61, "action_dim": 61}}), encoding="utf-8")

    assert srv.resolve_checkpoint_file(ckpt_dir) == bin_file
    assert srv.resolve_checkpoint_file(bin_file) == bin_file
    cfg = srv.load_model_config(None, ckpt_dir)
    assert cfg["common"]["action_dim"] == 61

    ds_dir = tmp_path / "ds_ckpt"
    (ds_dir / "pytorch_model").mkdir(parents=True)
    pt_file = ds_dir / "pytorch_model" / "mp_rank_00_model_states.pt"
    pt_file.write_bytes(b"dummy")
    assert srv.resolve_checkpoint_file(ds_dir) == pt_file


class _MockPolicy:
    """In-memory 61-D stereo policy exercising codec, stitch, norm-stats, and upsampling."""

    def __init__(self, *, return_nan: bool = False) -> None:
        self.calls: list[dict] = []
        self.return_nan = return_nan

    def metadata(self) -> dict:
        return {
            "policy": "MockEWAM61",
            "action_dim": 61,
            "state_dim": 61,
            "action_horizon": 48,
            "chunk_size": 16,
            "global_downsample_rate": 3,
            "fast_path": False,
        }

    def predict(self, obs: dict):
        left, right = srv.extract_stereo_images(obs)
        canvas = srv.stitch_stereo_horizontal(left, right, (288, 768))
        assert canvas.shape == (288, 768, 3)
        st = np.asarray(obs["observation/state"], dtype=np.float32).reshape(61)
        self.calls.append({"prompt": obs.get("prompt"), "state_shape": st.shape, "canvas_shape": canvas.shape})
        if self.return_nan:
            bad = np.zeros((48, 61), dtype=np.float32)
            bad[0, 0] = np.nan
            return bad, {"infer_ms": 1.0}
        chunk16 = np.stack([st + 0.001 * (i + 1) for i in range(16)], axis=0).astype(np.float32)
        actions = srv.upsample_action_chunk(st, chunk16, downsample_rate=3, horizon=48)
        return actions, {"infer_ms": 2.5, "denoise_ms": 1.8}


class _MockEnv:
    def __init__(self, *, layout_id: int, seed: int, instruction: str, mobile: bool = True) -> None:
        self.current_env_seed_map = [layout_id]
        self.eval_seed = seed
        self.step_lim = 200
        self.end_on_success = True
        self.success = [False]
        self.task_success = [False]
        self.end_flag = [False]
        self.events: list[str] = []
        self.taken_actions: list[dict] = []
        self.scene_manager = SimpleNamespace(
            layout_manager=SimpleNamespace(saved_layouts=[{"Instruction": instruction}])
        )
        self.robot_manager = SimpleNamespace(
            robot_list=[SimpleNamespace(type="target", body_dims={"waist_joint_state": 2}, mobile=mobile)]
        )
        self._obs = _make_obs(seed + layout_id)

    def get_obs(self) -> dict:
        self.events.append("get_obs")
        return self._obs

    def take_action(self, action: dict) -> None:
        self.events.append("take_action")
        self.taken_actions.append(action)
        # Update obs state to reflect commanded 61-D target
        self._obs = {
            **self._obs,
            "state": {
                "left_arm_joint_state": np.asarray(action["left_arm_joint_state"], dtype=np.float32),
                "left_ee_joint_state": np.asarray(action["left_ee_joint_state"], dtype=np.float32),
                "right_arm_joint_state": np.asarray(action["right_arm_joint_state"], dtype=np.float32),
                "right_ee_joint_state": np.asarray(action["right_ee_joint_state"], dtype=np.float32),
                "waist_joint_state": np.asarray(action["waist_joint_state"], dtype=np.float32),
                "lift_joint_state": np.asarray(action["lift_joint_state"], dtype=np.float32),
            },
        }


def _start_loopback_server(policy: _MockPolicy):
    port = _find_free_port()
    loop = asyncio.new_event_loop()
    ready = threading.Event()
    task_holder: list[asyncio.Task] = []
    err_holder: list[BaseException] = []

    def _run():
        asyncio.set_event_loop(loop)
        ready_async = asyncio.Event()

        async def _main():
            t = asyncio.create_task(srv.serve(policy, "127.0.0.1", port, ready_event=ready_async))
            task_holder.append(t)
            done, _ = await asyncio.wait(
                [asyncio.create_task(ready_async.wait()), t],
                return_when=asyncio.FIRST_COMPLETED,
            )
            if t in done and t.exception() is not None:
                err_holder.append(t.exception())
                ready.set()
                return
            ready.set()
            try:
                await t
            except asyncio.CancelledError:
                pass

        try:
            loop.run_until_complete(_main())
        except BaseException as exc:
            err_holder.append(exc)
            ready.set()

    th = threading.Thread(target=_run, daemon=True)
    th.start()
    assert ready.wait(timeout=5.0), "mock server failed to start"
    if err_holder:
        raise RuntimeError(f"mock server crashed on startup: {err_holder[0]}") from err_holder[0]

    def _stop():
        if task_holder:
            loop.call_soon_threadsafe(task_holder[0].cancel)
        th.join(timeout=3.0)
        loop.close()

    return port, _stop


def test_loopback_place_init_order_and_policy_agnostic_audit_and_scoring(tmp_path: Path):
    policy = _MockPolicy()
    port, stop = _start_loopback_server(policy)
    try:
        # 1) Verify /healthz endpoint
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
            assert resp.status == 200
            assert resp.read().strip() == b"OK"

        # 2) Mock Place plugin verifying Episode(env) runs BEFORE frame 0 env.get_obs(),
        # gets full STEP_LIM headroom during standing-hold prep (> max_steps!), and runs real place_plugin.audit
        class _MockPlaceEpisode:
            def __init__(self, env):
                assert env.step_lim >= place_plugin.STEP_LIM, (
                    f"Episode prep needs full STEP_LIM headroom before max_steps cap, got {env.step_lim}"
                )
                env.events.append("episode_init_prepare_standing_hold")
                self.reject = None
                self.n = 0

            def step(self) -> bool:
                self.n += 1
                return False  # mid-train style rollout that fails strict audit

            def privileged(self) -> dict:
                return {
                    "frames": self.n,
                    "is_round_table": 1,
                    "fixed_base_align": 1,
                    "policy_agnostic_eval": 1,
                    "final_phase_ok": 1,
                    "target_beverage_code": 0,
                    "target_mass_kg": 0.365,
                    "start_dz_m": 0.19,
                    "tail_max_dz_m": 0.14,  # still aloft -> triggers real place_plugin.audit failure!
                    "tail_max_tilt_deg": 1.2,
                    "release_drift_xy_m": 0.0,
                    "waist_yaw_max_abs_deg": 0.4,
                    "min_arm_hand_table_clearance_m": 0.05,
                    "chair_monitor_active": 1,
                    "min_chair_clearance_m": float("nan"),  # must be sanitized to null in JSON!
                    "base_motion_m": 0.0,
                    "min_tail_body_hand_openness": 0.3,
                    "min_tail_idle_hand_openness": 0.95,
                    "max_tail_waist_err_rad": 0.01,
                    "max_tail_lift_err_m": 0.002,
                    "max_tail_body_arm_err_rad": 0.03,
                    "max_tail_idle_arm_err_rad": 0.02,
                }

            def summary(self) -> dict:
                return {
                    **self.privileged(),
                    "target_beverage": "sprite",
                    "scene_profile": "round_lounge_table_place",
                    "final_phase": "start_hold",
                }

        mock_place_plugin = SimpleNamespace(
            TASK=place_plugin.TASK,
            ACCEPTANCE=place_plugin.ACCEPTANCE,
            STEP_LIM=place_plugin.STEP_LIM,
            HOLD=place_plugin.HOLD,
            Episode=_MockPlaceEpisode,
            audit=place_plugin.audit,
        )

        place_env = _MockEnv(
            layout_id=0,
            seed=9510,
            instruction="Place the Sprite can smoothly onto the clean round oak tabletop.",
            mobile=True,
        )
        sidecars_root = tmp_path / "sidecars"
        place_out = sidecars_root / place_plugin.TASK / "g1d_sharpa_wave_w01_se" / "9510" / "rep0"
        place_res = client.run_episode(
            place_env,
            mock_place_plugin,
            place_out,
            {
                "server": f"ws://127.0.0.1:{port}",
                "env_cfg": "g1d_sharpa_wave_w01_se",
                "plugin": "g1d_place_beverage_sharpa",
                "seed": 9510,
                "max_steps": 70,
                "exec_steps": 24,
                "smooth_sigma": 0.0,
                "blend_steps": 0,
                "deterministic": True,
            },
        )
        # Critical ordering assertion: Place Episode(env) ran BEFORE frame 0 get_obs()!
        assert place_env.events[0] == "episode_init_prepare_standing_hold"
        assert place_env.events[1] == "get_obs"
        assert place_res["frames"] == 70
        assert place_res["chunks"] == 3  # ceil(70 / 24)
        assert place_res["accepted"] is False
        assert place_res["audit_passed"] is False
        assert "not seated flat" in str(place_res["audit_error"])
        assert place_res["min_chair_clearance_m"] is None  # NaN sanitized cleanly
        assert place_res["action_stats"]["all_finite"] is True
        assert all(a["base_velocity"] == [0.0, 0.0] for a in place_env.taken_actions)
        assert policy.calls[0]["prompt"].startswith("Place the Sprite can")

        # 3) Mock Pick plugin that passes strict policy-agnostic pick_plugin.audit for HOLD frames!
        class _MockPickEpisode:
            def __init__(self, env):
                env.events.append("pick_episode_init")
                self.reject = None
                self.n = 0

            def step(self) -> bool:
                self.n += 1
                return self.n > 60  # passes for HOLD=15 frames starting at frame 61 -> early stops at 75!

            def privileged(self) -> dict:
                return {
                    "frames": self.n,
                    "is_round_table": 1,
                    "fixed_base_align": 1,
                    "policy_agnostic_eval": 1,
                    "final_phase_ok": 1,
                    "target_beverage_code": 0,
                    "target_mass_kg": 0.365,
                    "min_can_mass_live_kg": 0.365,
                    "min_water_mass_live_kg": 0.550,
                    "target_dz_end": 0.19,
                    "target_tilt_end_deg": 0.8,
                    "hold_slip_m": 0.001,
                    "post_release_drop_m": 0.0,
                    "pregrasp_target_xy_m": 0.0005,
                    "pregrasp_target_tilt_deg": 0.2,
                    "max_other_xy_m": 0.0004,
                    "max_other_z_m": 0.0003,
                    "max_other_tilt_deg": 0.2,
                    "pick_hand_peak_force_n": 6.0,
                    "body_hand_peak_force_n": 8.0,
                    "waist_yaw_max_abs_deg": 0.5,
                    "min_arm_hand_table_clearance_m": 0.032,
                    "min_inter_hand_clearance_m": 0.045,
                    "chair_monitor_active": 1,
                    "min_chair_clearance_m": 0.025,
                    "base_motion_m": 0.001,
                    "base_displacement_m": 0.06,
                    "base_yaw_final_deg": 0.0,
                }

            def summary(self) -> dict:
                return {
                    **self.privileged(),
                    "target_beverage": "sprite",
                    "scene_profile": "round_lounge_table",
                    "final_phase": "init",
                }

        mock_pick_plugin = SimpleNamespace(
            TASK=pick_plugin.TASK,
            ACCEPTANCE=pick_plugin.ACCEPTANCE,
            STEP_LIM=pick_plugin.STEP_LIM,
            HOLD=pick_plugin.HOLD,
            Episode=_MockPickEpisode,
            audit=pick_plugin.audit,
        )
        pick_env = _MockEnv(
            layout_id=0,
            seed=9500,
            instruction="Pick up a tall slim green Sprite can from the three columns of beverages.",
            mobile=True,
        )
        pick_out = sidecars_root / pick_plugin.TASK / "g1d_sharpa_wave_w01_se" / "9500" / "rep0"
        pick_res = client.run_episode(
            pick_env,
            mock_pick_plugin,
            pick_out,
            {
                "server": f"ws://127.0.0.1:{port}",
                "env_cfg": "g1d_sharpa_wave_w01_se",
                "plugin": "g1d_pick_beverage_row_sharpa",
                "seed": 9500,
                "max_steps": 200,
                "smooth_sigma": 1.0,
                "blend_steps": 4,
            },
        )
        assert pick_res["frames"] == 75  # 60 + HOLD(15) early stop!
        assert pick_res["accepted"] is True
        assert pick_res["audit_passed"] is True
        assert pick_res["audit_error"] is None
        assert pick_res["audit_metrics"]["accepted"] is True
        assert (pick_out / "episode_000000.npz").is_file()

        # 4) Verify generated sidecars are valid JSON with expected audit metrics
        pick_sc = json.loads((pick_out / "episode_000000.json").read_text(encoding="utf-8"))
        place_sc = json.loads((place_out / "episode_000000.json").read_text(encoding="utf-8"))
        assert pick_sc["accepted"] is True and pick_sc["audit_passed"] is True
        assert place_sc["accepted"] is False and place_sc["audit_passed"] is False
        assert place_sc["min_chair_clearance_m"] is None

    finally:
        stop()


def test_place_failure_classification_and_server_guards():
    # T5 embedding validation rejects bad shape or NaNs
    good_t5 = np.zeros((32, 4096), dtype=np.float32)
    assert srv.validate_t5_embedding(good_t5, source="ok") is good_t5
    with pytest.raises(ValueError, match="Bad T5 embedding shape"):
        srv.validate_t5_embedding(np.zeros((32, 1024), dtype=np.float32), source="bad_dim")
    with pytest.raises(ValueError, match="Bad T5 embedding shape"):
        srv.validate_t5_embedding(np.zeros((513, 4096), dtype=np.float32), source="too_long")
    bad_nan = good_t5.copy()
    bad_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        srv.validate_t5_embedding(bad_nan, source="nan")

    # GPU T5 KV cache eviction caps distinct cached prompts
    fake_fast = SimpleNamespace(_ctx_cache={"p1": [1], "p2": [2]})
    srv._bound_ctx_cache(fake_fast, "p3", max_entries=2)
    assert list(fake_fast._ctx_cache.keys()) == ["p2"]
    srv._bound_ctx_cache(fake_fast, "p2", max_entries=2)
    assert list(fake_fast._ctx_cache.keys()) == ["p2"]

    # Freed WAN weights detector catches partial FastEwam free_original corruption
    def _mock_wan_model(numel: int):
        q = SimpleNamespace(weight=SimpleNamespace(numel=lambda: numel))
        blk = SimpleNamespace(self_attn=SimpleNamespace(q=q))
        return SimpleNamespace(video_model=SimpleNamespace(wan_model=SimpleNamespace(blocks=[blk])))

    assert srv._wan_weights_freed(_mock_wan_model(16)) is False
    assert srv._wan_weights_freed(_mock_wan_model(0)) is True


def test_loopback_trace_command_records_clamped_hand_targets(tmp_path: Path):
    """Verify trace['command'] and action_stats reflect post-clamp hand targets while trace['raw'] preserves raw."""

    class _OutOfBoundsPolicy(_MockPolicy):
        def predict(self, obs: dict):
            st = np.asarray(obs["observation/state"], dtype=np.float32).reshape(61)
            chunk = np.repeat(st[None, :], 48, axis=0)
            chunk[:, 7:29] = -0.75  # below lower hand limit 0.0
            chunk[:, 36:58] = 1.95  # above upper hand limit 0.5
            return chunk, {"infer_ms": 1.0}

    policy = _OutOfBoundsPolicy()
    port, stop = _start_loopback_server(policy)
    try:
        lim = np.column_stack([np.zeros(22), np.full(22, 0.5)])
        env = _MockEnv(layout_id=0, seed=9500, instruction="Pick Sprite.", mobile=False)
        env.robot_manager = SimpleNamespace(
            robot_list=[
                SimpleNamespace(type="target", arm_name="left_arm", hand_limits=lambda: lim),
                SimpleNamespace(type="target", arm_name="right_arm", hand_limits=lambda: lim),
            ]
        )
        out_dir = tmp_path / "clamp_trace"
        res = client.run_episode(
            env,
            None,
            out_dir,
            {"server": f"ws://127.0.0.1:{port}", "max_steps": 6, "blend_steps": 2},
        )
        assert res["action_stats"]["hand_limit_clips"] == 12  # 2 hands x 6 steps
        npz = np.load(out_dir / "episode_000000.npz")
        np.testing.assert_allclose(npz["raw"][:, 7:29], -0.75)
        np.testing.assert_allclose(npz["raw"][:, 36:58], 1.95)
        np.testing.assert_allclose(npz["command"][:, 7:29], 0.0)
        np.testing.assert_allclose(npz["command"][:, 36:58], 0.5)
    finally:
        stop()


def test_loopback_rejects_non_finite_server_actions(tmp_path: Path):
    policy = _MockPolicy(return_nan=True)
    port, stop = _start_loopback_server(policy)
    try:
        env = _MockEnv(layout_id=0, seed=9500, instruction="Pick Sprite.", mobile=False)
        with pytest.raises(RuntimeError, match="policy server error"):
            client.run_episode(
                env,
                None,
                tmp_path / "nan_test",
                {"server": f"ws://127.0.0.1:{port}", "max_steps": 5},
            )
    finally:
        stop()
