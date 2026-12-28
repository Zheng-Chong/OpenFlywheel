import argparse
from datetime import datetime
import importlib
import json
import os
import sys

from env import sim_backend

MAX_INPROC_RESTARTS = 3

# AppLauncher pre-parses before adding --device; it must not abbreviate --device_id.
parser = argparse.ArgumentParser(allow_abbrev=False)
parser.add_argument("--task_name", type=str)
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to spawn.")
parser.add_argument(
    "--env_cfg_type",
    type=str,
    required=True,
    help="config file name for evaluation",
)
parser.add_argument("--device_id", type=int, required=True, help="the device id for current process")
parser.add_argument(
    "--policy_name",
    type=str,
    required=True,
    help="XPolicyLab module name for deployment",
)
parser.add_argument("--port", type=int, required=True, help="the port for the policy WebSocket server")
parser.add_argument(
    "--host",
    type=str,
    default="localhost",
    help="IP address or hostname of the policy server. Defaults to localhost.",
)
parser.add_argument(
    "--protocol",
    choices=("ws",),
    default="ws",
    help=(
        "Env-to-policy transport. 'ws' is the default WebSocket protocol "
        "(msgpack frames over ws://host:port); also set as protocol: ws in deploy.yml."
    ),
)
parser.add_argument(
    "--policy_server_url",
    type=str,
    default="",
    help=(
        "Full WebSocket URL for the policy server (e.g. ws://127.0.0.1:9999). "
        "Built from --host and --port when omitted."
    ),
)
parser.add_argument(
    "--additional_info",
    type=str,
    required=True,
    help="additional information for the evaluation",
)


parser.add_argument("--seed", type=int, required=True, help="policy seed for eval")
parser.add_argument(
    "--policy_module",
    type=str,
    default="",
    help=(
        "Run eval_one_episode from this module in-process, with no policy server, instead of "
        "XPolicyLab.policy.<policy_name>.deploy (scripted experts, data collection, replay)"
    ),
)
parser.add_argument(
    "--layout_ids", type=str, default="", help="Comma-separated layout ids of the seed folder to run (default: all)"
)
parser.add_argument(
    "--allow_train_layouts",
    action="store_true",
    help="Allow a seed folder marked as training layouts (split.json); data collection and replay only",
)
parser.add_argument(
    "--no-video",
    "--no_video",
    dest="no_video",
    action="store_true",
    help="Skip ffmpeg MP4 video streaming and saving (also enabled by OFW_NO_VIDEO=1).",
)
parser.add_argument(
    "--camera",
    action="append",
    default=[],
    help=(
        "Also record a third-person RTX camera at this view of the scene's views.json (comma-separated or repeated; "
        "or inline 'eye=x,y,z;target=x,y,z;fov=60'), as episode_<n>_demo_<view>_<tag>.mp4 "
        "(src/eval_client/demo_camera.py)"
    ),
)
parser.add_argument("--camera_size", type=str, default="1920x1080", help="WxH of the --camera videos")
parser.add_argument(
    "--camera_pip", type=str, default="", help="Robot camera (e.g. cam_head) inset into extra demo_<view>_pip videos"
)
parser.add_argument(
    "--claim_pool",
    type=str,
    default="",
    help="Path to a flock-protected dynamic layout_id pool file (also read from OFW_CLAIM_POOL).",
)
parser.add_argument(
    "--eval_queue",
    type=str,
    default="",
    help="Path to a flock-protected persistent multi-seed/repeat EvalQueue JSON file (also read from OFW_EVAL_QUEUE).",
)
parser.add_argument(
    "--sim_backend",
    choices=sim_backend.BACKENDS,
    default=None,
    help=(
        f"Simulator: {', '.join(sim_backend.BACKENDS)} (default: isaacsim). "
        f"Falls back to ${sim_backend.OFW_ENV_VAR} / ${sim_backend.ENV_VAR}, then `backend:` of the sim config."
    ),
)

# Safe to import before AppLauncher: env is a namespace package (no __init__)
# and GLOBAL_CONFIGS only imports os, so this pulls in no app-dependent code.
from env.global_configs import BENCHMARK, ENV_CONFIG_PATH, ROOT_DIR


def _sim_config_of(env_cfg_type):
    """The sim yml the eval config points at (read before any app starts), or {}."""
    import yaml

    try:
        with open(os.path.join(ENV_CONFIG_PATH, f"{env_cfg_type}.yml"), encoding="utf-8") as f:
            sim_name = ((yaml.safe_load(f) or {}).get("config") or {}).get("sim")
        with open(os.path.join(ENV_CONFIG_PATH, "sim", f"{sim_name}.yml"), encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except (OSError, TypeError):
        return {}


_pre_args, _ = parser.parse_known_args()
SIM_BACKEND = sim_backend.select(_pre_args.sim_backend, _sim_config_of(_pre_args.env_cfg_type))
print(f"[main] simulation backend: {SIM_BACKEND}")

if sim_backend.uses_kit(SIM_BACKEND):
    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(parser)
    # IsaacLab 3 dropped these CLI flags but its Kit launcher still reads them from the launcher args.
    _known_flags = {flag for action in parser._actions for flag in action.option_strings}
    for _flag in ("--headless", "--enable_cameras"):
        if _flag not in _known_flags:
            parser.add_argument(_flag, action="store_true")
else:
    # The launch scripts pass Kit's flags whatever the backend; non-Kit backends accept and ignore Kit-only flags.
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--enable_cameras", action="store_true")
    parser.add_argument("--kit_args", type=str, default="")
    parser.add_argument("--device", type=str, default=sim_backend.default_device(SIM_BACKEND))
args_cli = parser.parse_args()

task_registry = importlib.import_module(f"task.{BENCHMARK}.task_registry")


class PhysXBrokenError(Exception):
    pass


class PhysXFatalError(Exception):
    pass


def get_monitor():
    return None


def _physx_monitor_needed(task_name) -> bool:
    """Enable the PhysX log monitor only for tasks whose Config declares a
    non-empty `Articulation` section (those bodies trigger the PhysX
    "Invalid PhysX transform" / CUDA failures we recover from). Read with a
    lightweight yaml load before AppLauncher; any failure falls back to
    enabled (fail-safe).
    """
    cfg_path = task_registry.task_config_path(os.path.join(ROOT_DIR, "task", BENCHMARK, "config"), task_name)
    try:
        import yaml

        with open(cfg_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        return bool(cfg.get("Articulation"))
    except Exception:
        return True


# Fix the run id for this entire eval invocation (across all in-process
# os.execv self-restarts and bash-level retries). When eval_policy.sh
# launches us it exports ROBODOJO_RUN_ID up-front; if a developer runs
# main.py directly we generate one here and propagate it via the
# environment so subsequent execv calls see the same value.
if not os.environ.get("ROBODOJO_RUN_ID"):
    os.environ["ROBODOJO_RUN_ID"] = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

enable_monitor = sim_backend.supports("physx_monitor", SIM_BACKEND) and _physx_monitor_needed(args_cli.task_name)
print(f"[main] PhysX monitor enabled={enable_monitor} (task={args_cli.task_name})")
if enable_monitor:
    # Start before AppLauncher so Kit inherits the redirected stdout/stderr fds.
    from src.eval_client.physx_warning_monitor import (
        PhysXBrokenError,
        PhysXFatalError,
        get_monitor,
    )

    get_monitor().start(enabled=True)


class _NoApp:
    """simulation_app of a backend without a Kit app."""

    def update(self):
        pass

    def close(self):
        pass

    def is_running(self):
        return True


def add_single_gpu_kit_args(args):
    """Render on one GPU: multi-GPU rendering makes every client allocate memory on all GPUs.

    CUDA_VISIBLE_DEVICES does not hide GPUs from Vulkan, so with one GPU visible the renderer is pointed at it
    explicitly (it would default to GPU 0); with all visible, AppLauncher renders on --device's GPU.
    """
    kit = [args.kit_args or "", "--/renderer/multiGpu/enabled=false"]
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if visible.isdigit() and "--/renderer/activeGpu=" not in kit[0]:
        kit += [f"--/renderer/activeGpu={visible}", "--/physics/cudaDevice=0"]
    args.kit_args = " ".join(kit).strip()


if sim_backend.uses_kit(SIM_BACKEND):
    # Camera frames must not lag physics: make each Kit update wait for its frame.
    from env.camera_manager.capture.render_sync import add_zero_delay_kit_args

    add_zero_delay_kit_args(args_cli)
    add_single_gpu_kit_args(args_cli)

    # launch omniverse app
    app_launcher = AppLauncher(args_cli)
    simulation_app = app_launcher.app
else:
    from env.backends import registry as backend_registry

    backend_registry.prepare_backend_runtime(SIM_BACKEND)
    simulation_app = _NoApp()

from omegaconf import OmegaConf

from env.global_configs import *
from src.eval_client.eval_env import create_eval_env
from utils.cluttered_generator import UnStableError
from utils.load_file import load_yaml
from utils.pipeline_utils import *

BENCHMARK_PATH = os.path.join(ROOT_DIR, "task", BENCHMARK)


def _eval_batch_from_deploy(policy_name):
    deploy_yml_path = os.path.join(ROOT_DIR, "XPolicyLab", "policy", policy_name, "deploy.yml")
    deploy_yml = load_yaml(deploy_yml_path) if os.path.isfile(deploy_yml_path) else {}
    return bool(deploy_yml.get("eval_batch", False))


def _resume_manifest_path(eval_cfg, run_id):
    """Mirror of EvalEnv.resume_manifest_path() so we can load BEFORE
    constructing the env. Keeping the layout aligned avoids drift between
    the writer and reader paths.
    """
    return os.path.join(
        "eval_result",
        BENCHMARK,
        eval_cfg["task_name"],
        eval_cfg["policy_name"],
        eval_cfg["config_name"],
        f"{eval_cfg.get('seed', 0)}_{eval_cfg.get('additional_info', '')}",
        f"_resume_{run_id}.json",
    )


def _load_resume_manifest(eval_cfg, run_id):
    """Return parsed manifest dict, or None if no resume is in progress."""
    path = _resume_manifest_path(eval_cfg, run_id)
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as fp:
            data = json.load(fp)
    except Exception as e:
        print(f"[main] failed to load resume manifest at {path}: {e}; ignoring.")
        return None
    print(
        f"[main] resuming from manifest {path} "
        f"(success={data.get('success_nums')} fail={data.get('fail_nums')} "
        f"completed={len(data.get('completed_layout_ids') or [])} "
        f"abandoned={len(data.get('abandoned_layout_ids') or [])} "
        f"restart_count={data.get('restart_count', 0)})"
    )
    return data


def _delete_resume_manifest(env):
    """Best-effort cleanup at normal completion. Failure is non-fatal."""
    if getattr(getattr(env, "seed_manager", None), "queue", None) is not None:
        return
    try:
        path = env.resume_manifest_path()
    except Exception:
        return
    try:
        if os.path.exists(path):
            os.unlink(path)
            print(f"[main] removed resume manifest {path} (eval completed)")
    except Exception as e:
        print(f"[main] failed to unlink resume manifest {path}: {e}")


def _close_model_client(env):
    """Best-effort graceful close for policy communication."""
    try:
        model_client = getattr(env, "model_client", None)
        close = getattr(model_client, "close", None)
        if callable(close):
            close()
    except Exception as e:
        print(f"[main] failed to close model client: {e}")


def _release_claimed_seeds(env):
    """Best-effort release of any dynamic LayoutPool claims held by this process.

    Must run before os.execv (which keeps the same PID, so dead-PID reaping would not
    reclaim the layout) and before os._exit / process exit.
    """
    try:
        seed_manager = getattr(env, "seed_manager", None)
        release_current = getattr(seed_manager, "release_current", None)
        if callable(release_current):
            release_current()
    except Exception as e:
        print(f"[main] failed to release claimed seeds: {e}")


def _restart_or_exit(env, simulation_app, fatal_msg):
    """Persist progress and either os.execv-restart or sys.exit(99).

    Bounded by ROBODOJO_FATAL_RESTART_COUNT env var so a persistent hardware
    failure cannot put us in an infinite loop. The bash retry loop in
    eval_policy.sh provides a second layer of bounded restarts.
    """
    if _is_datagen_worker():
        # run_batch supervises these workers. Kit shutdown can terminate the
        # process with status 0 before an in-process execv/retry is reached.
        _exit_for_shell_restart(env, fatal_msg)
    _finish_worker_output(env)
    restart_count = int(os.environ.get("ROBODOJO_FATAL_RESTART_COUNT", "0")) + 1
    try:
        env.persist_resume_manifest(restart_count=restart_count)
    except Exception as e:
        print(f"[FATAL] persist_resume_manifest failed: {e}")
    print(
        f"[FATAL] PhysX kernel failure detected: {fatal_msg}; persisted manifest. "
        f"In-process restart attempt {restart_count}/{MAX_INPROC_RESTARTS}."
    )
    try:
        simulation_app.close()
    except Exception:
        pass
    if restart_count <= MAX_INPROC_RESTARTS:
        os.environ["ROBODOJO_FATAL_RESTART_COUNT"] = str(restart_count)
        if getattr(getattr(env, "seed_manager", None), "queue", None) is not None:
            import re as _re

            base_rid = _re.sub(r"-r\d+$", "", os.environ.get("ROBODOJO_RUN_ID", ""))
            os.environ["ROBODOJO_RUN_ID"] = f"{base_rid}-r{restart_count}"
        print(f"[FATAL] os.execv self-restart with run_id={os.environ.get('ROBODOJO_RUN_ID')}")
        sys.stdout.flush()
        sys.stderr.flush()
        os.execv(sys.executable, [sys.executable] + sys.argv)
    print(f"[FATAL] in-process restart cap reached ({MAX_INPROC_RESTARTS}); exiting with rc=99 for bash-level retry.")
    sys.exit(99)


def _is_datagen_worker():
    return bool(os.environ.get("OFW_DATAGEN") or os.environ.get("ROBODOJO_DATAGEN"))


def _finish_worker_output(env):
    """Kit shutdown/_exit/execv need not run Python atexit; surface late I/O failures here."""
    try:
        finish = getattr(env, "finish_episode_writes", None)
        if finish is not None:
            finish()
    finally:
        _release_claimed_seeds(env)


def _exit_for_shell_restart(env, fatal_msg):
    """Persist progress, then let eval_policy.sh restart a fresh process."""
    _finish_worker_output(env)
    restart_count = int(os.environ.get("ROBODOJO_FATAL_RESTART_COUNT", "0"))
    try:
        env.persist_resume_manifest(restart_count=restart_count)
    except Exception as e:
        print(f"[FATAL] persist_resume_manifest failed: {e}")
    print(f"[FATAL] PhysX requested shell-level restart: {fatal_msg}; exiting with rc=99 for bash-level retry.")
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(99)


def main():
    """Assemble the env config, build the eval env, and run the eval loop with
    PhysX crash/resume recovery until the requested episode count is reached.
    """
    task_name = args_cli.task_name
    num_envs = args_cli.num_envs
    eval_cfg_name = args_cli.env_cfg_type
    eval_cfg = load_yaml(os.path.join(ENV_CONFIG_PATH, eval_cfg_name + ".yml"))
    eval_cfg["task_name"] = task_name
    eval_cfg["num_envs"] = num_envs
    eval_cfg["device_id"] = args_cli.device_id
    eval_batch = _eval_batch_from_deploy(args_cli.policy_name)
    eval_cfg["eval_batch"] = eval_batch
    eval_cfg["policy_name"] = args_cli.policy_name
    eval_cfg["additional_info"] = args_cli.additional_info
    eval_cfg["seed"] = args_cli.seed
    eval_cfg["physx_monitor_enabled"] = enable_monitor
    eval_cfg["layout_ids"] = [int(i) for i in args_cli.layout_ids.split(",") if i.strip()]
    eval_cfg["allow_train_layouts"] = args_cli.allow_train_layouts
    eval_cfg["no_video"] = bool(args_cli.no_video)
    eval_cfg["demo_cameras"] = {"views": args_cli.camera, "size": args_cli.camera_size, "pip": args_cli.camera_pip}
    if args_cli.claim_pool:
        eval_cfg["claim_pool"] = args_cli.claim_pool
    if args_cli.eval_queue:
        eval_cfg["eval_queue"] = args_cli.eval_queue

    deploy_cfg = {}
    deploy_cfg["policy_name"] = args_cli.policy_name
    deploy_cfg["policy_module"] = args_cli.policy_module
    deploy_cfg["port"] = args_cli.port
    deploy_cfg["host"] = args_cli.host
    deploy_cfg["protocol"] = args_cli.protocol
    deploy_cfg["policy_server_url"] = args_cli.policy_server_url or f"ws://{args_cli.host}:{args_cli.port}"
    deploy_cfg["evaluation_id"] = os.environ["ROBODOJO_RUN_ID"]
    deploy_cfg["trial_id"] = f"{task_name}-{os.environ['ROBODOJO_RUN_ID']}"
    deploy_cfg["action_case_id"] = f"{task_name}_case"
    deploy_cfg["repeat_index"] = None
    env_cfg = OmegaConf.create(
        {
            "sim": load_yaml(os.path.join(ENV_CONFIG_PATH, "sim", eval_cfg["config"]["sim"] + ".yml")),
            "scene": load_yaml(
                os.path.join(
                    ENV_CONFIG_PATH,
                    "scene",
                    eval_cfg["config"]["scene"] + ".yml",
                )
            ),
            "camera": load_yaml(
                os.path.join(
                    ENV_CONFIG_PATH,
                    "camera",
                    eval_cfg["config"]["camera"] + ".yml",
                )
            ),
            "robot": load_yaml(
                os.path.join(
                    ENV_CONFIG_PATH,
                    "robot",
                    eval_cfg["config"]["robot"] + ".yml",
                )
            ),
            "task_env": load_yaml(task_registry.task_config_path(os.path.join(BENCHMARK_PATH, "config"), task_name)),
            "eval_cfg": eval_cfg,
            "deploy_cfg": deploy_cfg,
        }
    )
    capped_num_envs = resolve_random_task_num_envs(task_name, num_envs, env_cfg.sim)
    if capped_num_envs != num_envs:
        print(f"[main] Random task {task_name}: num_envs capped {num_envs} -> {capped_num_envs} ")
    num_envs = capped_num_envs
    if not eval_batch and num_envs != 1:
        print(
            f"[main] eval_batch=false in XPolicyLab/policy/{args_cli.policy_name}/deploy.yml; "
            f"forcing num_envs {num_envs} -> 1"
        )
        num_envs = 1
    eval_cfg["num_envs"] = num_envs
    OmegaConf.update(env_cfg, "sim.scene.num_envs", num_envs, force_add=True)
    OmegaConf.update(env_cfg, "eval_cfg.num_envs", num_envs, force_add=True)
    env_cfg = process_randomization(env_cfg)
    env_cfg, eval_num = process_config(env_cfg, task_name=task_name)

    if os.environ.get("EVAL_NUM"):
        _env_eval_num = os.environ.get("EVAL_NUM")
        if str(_env_eval_num).lower() != "native":
            eval_num = min(int(_env_eval_num), int(eval_num))
    eval_cfg["eval_num"] = eval_num

    OmegaConf.update(
        env_cfg,
        "camera.default_frequency",
        eval_cfg["observation"].get("collect_freq", 0),
        force_add=True,
    )

    env_cfg.sim.seed = [0 for _ in range(num_envs)]
    run_id = os.environ["ROBODOJO_RUN_ID"]
    uses_eval_queue = bool(eval_cfg.get("eval_queue") or os.environ.get("OFW_EVAL_QUEUE"))
    resume_state = None if uses_eval_queue else _load_resume_manifest(eval_cfg, run_id)
    env = create_eval_env(env_cfg, simulation_app, resume_state=resume_state)
    if hasattr(env.seed_manager, "total_items"):
        eval_num = max(int(eval_num), int(env.seed_manager.total_items))
        eval_cfg["eval_num"] = eval_num
    eval_time = env.success_nums + env.fail_nums
    if uses_eval_queue:
        env.env_seeds = env.seed_manager.get_seeds(max_count=env.num_envs)
    elif eval_time >= eval_num:
        # Already complete on resume - nothing left to do.
        env.env_seeds = None
    else:
        env.env_seeds = env.seed_manager.get_seeds(max_count=eval_num - eval_time)
    strict_datagen = _is_datagen_worker()
    unhandled_errors = 0
    consecutive_errors = 0
    while env.env_seeds is not None:
        retry_round = False
        episode_had_error = False
        if enable_monitor:
            get_monitor().reset()
        bad_envs = None
        try:
            env.reset(seed=env.env_seeds)
            env.run_eval()
            env.seed_manager.eval_step()
            consecutive_errors = 0

        except PhysXFatalError as e:
            # Unrecoverable: GPU/CUDA context is dead. Persist progress
            # and re-exec (or sys.exit(99) for bash to restart).
            if not enable_monitor:
                raise
            if get_monitor().requires_shell_restart():
                _exit_for_shell_restart(env, str(e))
            _restart_or_exit(env, simulation_app, str(e))

        except PhysXBrokenError as e:
            # Monitor caught the warning in time.
            episode_had_error = True
            bad_envs = sorted(e.broken_envs)

        except UnStableError:
            episode_had_error = True
            getattr(env.seed_manager, "mark_unstable", env.seed_manager.eval_step)()
            consecutive_errors = 0
        except Exception as e:
            episode_had_error = True
            import traceback

            print(
                f"[Eval] unhandled exception during reset/run_eval: {type(e).__name__}: {e}",
                flush=True,
            )
            traceback.print_exc()
            if enable_monitor and get_monitor().is_fatal():
                fatal_msg = get_monitor().get_fatal_message() or str(e)
                if get_monitor().requires_shell_restart():
                    _exit_for_shell_restart(env, fatal_msg)
                _restart_or_exit(env, simulation_app, fatal_msg)
            bad = {i for i in get_monitor().get_broken_envs() if i < env.num_envs} if enable_monitor else set()
            if bad:
                print(
                    f"[PhysX] downstream exception {type(e).__name__} with "
                    f"monitor broken_envs={sorted(bad)}; treating as PhysX break."
                )
                bad_envs = sorted(bad)
            else:
                unhandled_errors += 1
                consecutive_errors += 1
                if strict_datagen:
                    break
                if uses_eval_queue:
                    mark_broken = getattr(env.seed_manager, "mark_broken", None)
                    qmap = getattr(env, "current_env_queue_item_map", None) or {}
                    if callable(mark_broken):
                        mark_broken(set(qmap.values()) if qmap else None)
                    else:
                        _release_claimed_seeds(env)
                    if consecutive_errors >= MAX_INPROC_RESTARTS:
                        print(
                            f"[Eval] {consecutive_errors} consecutive unhandled errors in persistent queue mode; "
                            "exiting so supervisor can verify policy server health.",
                            flush=True,
                        )
                        break
                else:
                    env.seed_manager.eval_step()

        if bad_envs is not None:
            # Abandon broken-env seeds, refill from the seed queue, and
            # retry this round iff there is at least one real seed left.
            bad_seeds = env.get_seeds_for_envs(bad_envs)
            env.abandoned_seeds.update(bad_seeds)
            qmap = getattr(env, "current_env_queue_item_map", None) or {}
            mark_broken = getattr(env.seed_manager, "mark_broken", None)
            if callable(mark_broken):
                if qmap:
                    bad_qids = {qmap[i] for i in bad_envs if i in qmap}
                    mark_broken(bad_qids)
                else:
                    mark_broken(bad_seeds)

            replacements = env.seed_manager.get_seeds(max_count=len(bad_envs)) or []
            bad_env_set = set(bad_envs)
            new_batch = [None] * env.num_envs
            seed_source = qmap if qmap else env.current_env_seed_map
            for env_idx, seed in seed_source.items():
                if env_idx not in bad_env_set:
                    new_batch[env_idx] = seed
            for k, env_idx in enumerate(bad_envs):
                if k < len(replacements):
                    new_batch[env_idx] = replacements[k]
            env.env_seeds = new_batch

            real_remaining = sum(1 for s in env.env_seeds if s is not None)
            print(
                f"[PhysX] broken envs={bad_envs} -> abandon seeds={sorted(bad_seeds)}; "
                f"refill from queue={replacements}; new batch={env.env_seeds}; "
                f"real_remaining={real_remaining}"
            )
            env.close()
            if real_remaining == 0:
                print("[PhysX] no real seeds remaining in this batch, advancing.")
                retry_round = False
            else:
                retry_round = True

        if retry_round:
            continue

        print(f"Success nums: {env.success_nums}, Fail nums: {env.fail_nums}, Unstable nums: {env.unstable_nums}")
        eval_time = env.success_nums + env.fail_nums
        if not uses_eval_queue and eval_time >= eval_num:
            break

        next_max = env.num_envs if uses_eval_queue else (eval_num - eval_time)
        env.env_seeds = env.seed_manager.get_seeds(max_count=next_max)
        if env.env_seeds is None:
            print("No more seeds to run, exiting.")
            break

        can_soft = (
            not episode_had_error
            and callable(getattr(env, "can_soft_reset", None))
            and env.can_soft_reset(env.env_seeds)
        )
        if not can_soft:
            env.close()

    _finish_worker_output(env)
    _delete_resume_manifest(env)
    _close_model_client(env)
    env.close()
    if strict_datagen and unhandled_errors:
        raise RuntimeError(f"Datagen worker had {unhandled_errors} unhandled error(s)")
    simulation_app.close()
    if uses_eval_queue and consecutive_errors >= MAX_INPROC_RESTARTS:
        sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        if not _is_datagen_worker():
            raise
        # Both a final writer exception and a foreground error must survive Kit's
        # exit handlers. Claims left by an unexpected crash are dead-PID reaped.
        import traceback

        traceback.print_exc()
        try:
            # A failure outside the guarded rollout (e.g. getting the next
            # claim) may still have the *previous* episode in its write slot.
            collector = sys.modules.get("scripts.datagen.collect")
            if collector is not None:
                collector.close_episode_writes()
        except Exception:
            traceback.print_exc()
        finally:
            sys.stderr.flush()
            sys.stdout.flush()
            os._exit(1)
