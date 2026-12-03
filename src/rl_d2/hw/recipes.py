"""Hardware-track recipes.

``hw_v3`` is the released recipe: the hardware task trained with the v1 speedrun's
Track A machinery (rollout and PPO update as CUDA graphs, KL target 0.02,
left-right symmetry augmentation, 8 epochs, bf16 autocast). ``hw_v3_stock`` is the
same task on the unmodified rsl_rl runner, kept as the fallback and as the
"what did the graphs buy" comparison for this task.

Two earlier recipes were run and are recorded in ``runs/hw-01/training`` and
``docs/hardware/design-notes.md``. They differ from ``hw_v3`` in the default pose,
which lives in ``rl_d2.hw.spec``, so they are reproduced from their commits, not
from this file:

  hw_v1  commit dc76c3c  Unitree HOME pose, foot friction 0.35-2.0
  hw_v2  commit 31238b0  Unitree HOME pose, foot friction 0.25-2.6

The yaw-weight change from Track A is not carried over: that was tuned against the
v1 bar on mjlab's stock rewards, and this task uses Unitree's reward set.
"""

from __future__ import annotations

from rl_d2.train.recipes import Recipe, register


def _agent_cfg():
  import mjlab.tasks  # noqa: F401  (populates the registry)
  from mjlab.tasks.registry import load_rl_cfg

  from rl_d2.train.recipes import TASK_ID

  agent = load_rl_cfg(TASK_ID)  # mjlab's G1 PPO config: 512-256-128 ELU, adaptive LR
  agent.logger = "tensorboard"
  agent.experiment_name = "g1_hw"
  agent.max_iterations = 100_000  # runs end on the wall-clock budget, not on this
  return agent


def _env_cfg(level: str = "train_v3", num_envs: int = 4096):
  from rl_d2.hw.env_cfg import make_hw_env_cfg

  cfg = make_hw_env_cfg(level)
  cfg.scene.num_envs = num_envs
  return cfg


@register
def hw_v3() -> Recipe:
  agent = _agent_cfg()
  agent.algorithm.desired_kl = 0.02
  agent.algorithm.num_learning_epochs = 8
  return Recipe(
    "hw_v3", _env_cfg(), agent, runner="fast",
    options={"fused_adam": True, "symmetry": True, "amp": "bf16", "turn_frac": 0.15},
  )


@register
def hw_v3_stock() -> Recipe:
  return Recipe("hw_v3_stock", _env_cfg(), _agent_cfg(), runner="stock")
