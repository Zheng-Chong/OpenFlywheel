"""Shared factory/base helper for the dexterous-hand block plugins (Sharpa Wave & Wuji Hand 2.1)."""

from __future__ import annotations

from typing import Any, Callable

from scripts.datagen import dexhand_policy, early_abort


def make_block_episode_cls(
    base_episode_cls: type,
    hand_module: Any,
    action_fn_name: str,
    *,
    module_name: str = "",
    track_mobile_info: bool = False,
    step_lim_slack_after_init: int = 0,
    expert_mode_fn: Callable[[], str] | None = None,
) -> type:
    """Return an ``Episode`` subclass wrapping a base block plugin for a dexterous hand.

    Looks up ``getattr(hand_module, action_fn_name)`` dynamically in ``actions()`` so monkeypatching
    ``blocks_wuji.<fn>`` / ``blocks_sharpa.<fn>`` in tests and runtime hooks continues to work.
    """
    resolve_mode = expert_mode_fn or dexhand_policy.resolve_expert_mode

    class Episode(base_episode_cls):  # type: ignore[misc,valid-type]
        def __init__(self, env: Any) -> None:
            super().__init__(env)
            if step_lim_slack_after_init:
                # Preserve mobile approach slack after base.Episode sets env.step_lim dynamically (e.g. block_patterns)
                env.step_lim = int(env.step_lim) + step_lim_slack_after_init
            self.expert_mode = resolve_mode()
            self.dexhand_stage_outcomes: list[Any] = []
            self.stage_runner: Any = None
            if track_mobile_info:
                self.mobile_info: dict[str, Any] = {}
            self._gen: Any = None

        def _on_stage_summary(self, summary: Any, outcomes: Any) -> None:
            self.stage_runner = summary
            self.dexhand_stage_outcomes = list(outcomes)

        def actions(self):
            self.env._dexhand_stage_callback = self._on_stage_summary
            action_fn = getattr(hand_module, action_fn_name)
            if track_mobile_info:
                self._gen = action_fn(self.env, expert_mode=self.expert_mode, info_out=self.mobile_info)
            else:
                self._gen = action_fn(self.env, expert_mode=self.expert_mode)
            return self._gen

        def summary(self):
            if getattr(self, "_gen", None) is not None:
                try:
                    self._gen.close()
                except Exception:
                    pass
                self._gen = None
            out = super().summary()
            if self.stage_runner is None and hasattr(self.env, "_dexhand_stage_summary"):
                self.stage_runner = self.env._dexhand_stage_summary
            if not self.dexhand_stage_outcomes and hasattr(self.env, "_dexhand_stage_outcomes"):
                self.dexhand_stage_outcomes = list(self.env._dexhand_stage_outcomes)
            extra: dict[str, Any] = {
                "hand_name": hand_module.detect_env_hand_name(self.env),
                "expert_mode": self.expert_mode,
                "stage_attribution": early_abort.build_episode_stage_attribution(self),
            }
            if track_mobile_info and "mobile_approach" in self.mobile_info:
                extra["mobile_approach"] = self.mobile_info["mobile_approach"]
            out.update(extra)
            return out

    Episode.__name__ = "Episode"
    Episode.__qualname__ = "Episode"
    if module_name:
        Episode.__module__ = module_name
    return Episode


__all__ = ["make_block_episode_cls"]
