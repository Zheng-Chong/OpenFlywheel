"""TaskEnv entry point for the Isaac Sim / IsaacLab backends (``isaacsim``, ``isaaclab_newton``).

Re-exports ``env.environment.isaac_task_env.TaskEnv`` so ``env.backends.registry`` maps every
backend uniformly to ``env.backends.<backend>.task_env:*`` while preserving full class identity
with existing Isaac code paths.
"""

from env.environment.isaac_task_env import TaskEnv as IsaacTaskEnv

__all__ = ["IsaacTaskEnv"]
