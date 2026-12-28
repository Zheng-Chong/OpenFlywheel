"""TaskEnv of the process's simulation backend (env/sim_backend.py); every task inherits it from here."""

from env.backends.registry import get_task_env_class

TaskEnv = get_task_env_class()

__all__ = ["TaskEnv"]
