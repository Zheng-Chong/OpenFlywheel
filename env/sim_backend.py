"""Which simulator runs the environment.

    isaacsim         Isaac Sim + IsaacLab 2.x, PhysX, RTX cameras (the benchmark's reference backend, default)
    isaaclab_newton  IsaacLab 3.x with Newton physics (MuJoCo-Warp / Steel), RTX cameras through Isaac Sim 6
    mujoco           MuJoCo 4 on the CPU, no Kit app; cameras through mujoco.Renderer (env/backends/mujoco/)
    genesis          Genesis GPU/CPU physics, no Kit app (env/backends/genesis/, spike in scripts/prototypes/)

The choice is made once per process, before any env module is imported: `--sim_backend` / `--sim-backend` of the
CLI, else OFW_SIM_BACKEND, else ROBODOJO_SIM_BACKEND, else `backend:` of the sim config (env_cfg/sim/*.yml), else
isaacsim. Only stdlib here: the eval client and cluster tools read it before deciding whether to launch Kit.
"""

from dataclasses import dataclass
import os

ISAACSIM = "isaacsim"
ISAACLAB_NEWTON = "isaaclab_newton"
MUJOCO = "mujoco"
GENESIS = "genesis"
BACKENDS = (ISAACSIM, ISAACLAB_NEWTON, MUJOCO, GENESIS)
OFW_ENV_VAR = "OFW_SIM_BACKEND"
ENV_VAR = "ROBODOJO_SIM_BACKEND"
SOLVER_ENV_VAR = "OFW_SIM_SOLVER"
LEGACY_NEWTON_SOLVER_ENV_VAR = "ROBODOJO_NEWTON_SOLVER"


@dataclass(frozen=True)
class BackendMeta:
    name: str
    uses_kit: bool
    default_solver: str
    topology_mode: str  # "dynamic_rebuild" | "static_pool"
    capabilities: frozenset[str]
    default_sif: str | None
    max_workers_per_gpu: int
    default_device: str = "cuda:0"
    physics_engine: str = "physx"
    domain_solvers: tuple[tuple[str, str], ...] = ()
    experimental_domain_solvers: tuple[tuple[str, str], ...] = ()

    def solver_for_domain(self, domain: str, *, include_experimental: bool = False) -> str | None:
        key = str(domain).strip().lower()
        for dom, solver in self.domain_solvers:
            if dom == key:
                return solver
        if include_experimental:
            for dom, solver in self.experimental_domain_solvers:
                if dom == key:
                    return solver
        return None


BACKEND_META: dict[str, BackendMeta] = {
    ISAACSIM: BackendMeta(
        name=ISAACSIM,
        uses_kit=True,
        default_solver="physx",
        topology_mode="dynamic_rebuild",
        capabilities=frozenset(
            {
                "rigid",
                "articulation",
                "granular",
                "fluid",
                "cloth",
                "deformable",
                "raytrace",
                "rtx_lidar",
                "physx_monitor",
                "batch_gpu",
            }
        ),
        default_sif="/shared/images/common/robodojo-isaac-v2.sif",
        max_workers_per_gpu=4,
        default_device="cuda:0",
        physics_engine="physx",
        domain_solvers=(
            ("rigid", "physx"),
            ("articulation", "physx"),
            ("granular", "physx_rigid"),
            ("fluid", "physx_pbd"),
            ("cloth", "physx_pbd"),
            ("deformable", "physx_fem"),
        ),
    ),
    ISAACLAB_NEWTON: BackendMeta(
        name=ISAACLAB_NEWTON,
        uses_kit=True,
        default_solver="mujoco_warp",
        topology_mode="static_pool",
        capabilities=frozenset({"rigid", "granular", "raytrace", "batch_gpu"}),
        default_sif="/shared/images/common/robodojo-newton-v1.sif",
        max_workers_per_gpu=4,
        default_device="cuda:0",
        physics_engine="newton",
        domain_solvers=(
            ("rigid", "mujoco_warp"),
            ("granular", "mujoco_warp"),
        ),
    ),
    MUJOCO: BackendMeta(
        name=MUJOCO,
        uses_kit=False,
        default_solver="mujoco_cpu",
        topology_mode="dynamic_rebuild",
        capabilities=frozenset({"rigid", "articulation"}),
        default_sif="/shared/images/common/sim-base-v1.sif",
        max_workers_per_gpu=8,
        default_device="cpu",
        physics_engine="mujoco",
        domain_solvers=(
            ("rigid", "mujoco_cpu"),
            ("articulation", "mujoco_cpu"),
        ),
    ),
    GENESIS: BackendMeta(
        name=GENESIS,
        uses_kit=False,
        default_solver="genesis_rigid",
        topology_mode="static_pool",
        capabilities=frozenset({"rigid", "articulation", "batch_gpu"}),
        default_sif="/shared/images/common/ofw-genesis-v1.sif",
        max_workers_per_gpu=8,
        default_device="cuda:0",
        physics_engine="genesis",
        domain_solvers=(
            ("rigid", "genesis_rigid"),
            ("articulation", "genesis_rigid"),
        ),
        experimental_domain_solvers=(
            ("fluid", "sph"),
            ("cloth", "pbd"),
            ("deformable", "fem"),
            ("granular", "mpm"),
        ),
    ),
}


def validate(name):
    if name not in BACKENDS:
        raise ValueError(f"unknown simulation backend {name!r}; choose one of {', '.join(BACKENDS)}")
    return name


def select(name=None, sim_config=None):
    """Fix the process's backend: `name` if given, else OFW_SIM_BACKEND, else ROBODOJO_SIM_BACKEND,
    else sim_config['backend'], else isaacsim. Sets both env vars so new and legacy code agree."""
    chosen = (
        name or os.environ.get(OFW_ENV_VAR) or os.environ.get(ENV_VAR) or (sim_config or {}).get("backend") or ISAACSIM
    )
    chosen = validate(chosen)
    os.environ[OFW_ENV_VAR] = chosen
    os.environ[ENV_VAR] = chosen
    return chosen


def current():
    return validate(os.environ.get(OFW_ENV_VAR) or os.environ.get(ENV_VAR) or ISAACSIM)


def meta(name=None) -> BackendMeta:
    return BACKEND_META[validate(name or current())]


def current_solver(name=None) -> str:
    chosen = validate(name or current())
    explicit = os.environ.get(SOLVER_ENV_VAR)
    if explicit:
        return explicit.strip().lower()
    if chosen == ISAACLAB_NEWTON:
        legacy = os.environ.get(LEGACY_NEWTON_SOLVER_ENV_VAR)
        if legacy:
            return legacy.strip().lower()
    return BACKEND_META[chosen].default_solver


def uses_kit(name=None):
    """Whether the backend runs inside an Isaac Sim (Kit) app: it needs AppLauncher before any isaaclab import."""
    return BACKEND_META[validate(name or current())].uses_kit


def uses_physx(name=None) -> bool:
    """Whether the backend's primary physics engine is PhysX."""
    return BACKEND_META[validate(name or current())].physics_engine == "physx"


def uses_newton(name=None) -> bool:
    """Whether the backend's primary physics engine is IsaacLab Newton (re-imports USD stage on reload)."""
    return BACKEND_META[validate(name or current())].physics_engine == "newton"


def default_device(name=None) -> str:
    """Default compute device for the given (or active) simulation backend."""
    return BACKEND_META[validate(name or current())].default_device


def domain_solver(domain: str, name=None, *, include_experimental: bool = False) -> str | None:
    """Return the solver backing vertical physics ``domain`` on ``name``, or ``None`` if unsupported."""
    return BACKEND_META[validate(name or current())].solver_for_domain(
        domain,
        include_experimental=include_experimental,
    )


def supports(capability: str, name=None) -> bool:
    return capability in meta(name).capabilities


def require_capabilities(required, name=None) -> None:
    backend = validate(name or current())
    missing = sorted(set(required) - BACKEND_META[backend].capabilities)
    if missing:
        raise NotImplementedError(
            f"simulation backend {backend!r} does not support required capabilities: {', '.join(missing)}"
        )
