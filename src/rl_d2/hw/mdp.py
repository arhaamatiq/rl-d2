"""Observation and reward terms for the hardware task.

``phase``, ``feet_gait``, ``stand_still``, ``body_orientation_l2`` and
``foot_height`` are ported from unitree_rl_mjlab (Unitree Robotics, Apache-2.0,
commit f954f6e, ``src/tasks/velocity/mdp``), the configuration Unitree deploys on
a real G1. The only change is the command deadband: Unitree applies it when the
command is sampled; here it is applied where the command is read, so the stock
mjlab command term (which the CUDA-graph runner patches) stays untouched and the
policy still never sees a command inside the deadband.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import quat_apply_inverse

from rl_d2.hw import spec

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def _total(command: torch.Tensor) -> torch.Tensor:
  return torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])


def command_deadband(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """The velocity command with everything inside the deadband set to zero."""
  command = env.command_manager.get_command(command_name)
  assert command is not None
  active = (_total(command) > spec.COMMAND_DEADBAND).unsqueeze(1)
  return command * active


# ----------------------------------------------------------------------------------
# Observations
# ----------------------------------------------------------------------------------


def phase(env: ManagerBasedRlEnv, period: float, command_name: str) -> torch.Tensor:
  """Gait clock as (sin, cos); zero while the command asks the robot to stand."""
  global_phase = (env.episode_length_buf * env.step_dt) % period / period
  out = torch.zeros(env.num_envs, 2, device=env.device)
  out[:, 0] = torch.sin(global_phase * torch.pi * 2.0)
  out[:, 1] = torch.cos(global_phase * torch.pi * 2.0)
  command = env.command_manager.get_command(command_name)
  assert command is not None
  stand = _total(command) <= spec.COMMAND_DEADBAND
  return torch.where(stand.unsqueeze(1), torch.zeros_like(out), out)


def foot_height(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  return asset.data.site_pos_w[:, asset_cfg.site_ids, 2] - env.scene.env_origins[:, 2:3]


# ----------------------------------------------------------------------------------
# Rewards
# ----------------------------------------------------------------------------------


def track_linear_velocity(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  command = command_deadband(env, command_name)
  actual = asset.data.root_link_lin_vel_b
  xy_error = torch.sum(torch.square(command[:, :2] - actual[:, :2]), dim=1)
  z_error = torch.square(actual[:, 2])
  return torch.exp(-(xy_error + 2 * z_error) / std**2)


def track_angular_velocity(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  command = command_deadband(env, command_name)
  actual = asset.data.root_link_ang_vel_b
  z_error = torch.square(command[:, 2] - actual[:, 2])
  xy_error = torch.sum(torch.square(actual[:, :2]), dim=1)
  return torch.exp(-(z_error + 0.05 * xy_error) / std**2)


def body_orientation_l2(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  """Squared horizontal component of gravity in the named body's frame."""
  asset: Entity = env.scene[asset_cfg.name]
  body_quat_w = asset.data.body_link_quat_w[:, asset_cfg.body_ids, :]
  gravity_w = asset.data.gravity_vec_w[:, None, :].expand(-1, body_quat_w.shape[1], -1)
  projected = quat_apply_inverse(body_quat_w, gravity_w)
  return projected[..., :2].square().sum(dim=-1).mean(dim=-1)


class feet_gait:
  """Fraction of feet whose contact state matches the gait clock (0 when standing).

  A class so the per-foot phase offsets live on the device from construction: a
  tensor built from a Python tuple inside the step would be a host-to-device copy,
  which a CUDA graph capture cannot record.
  """

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    self.offsets = torch.tensor(cfg.params["offset"], device=env.device, dtype=torch.float32).view(1, -1)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    period: float,
    offset: tuple[float, ...],
    threshold: float,
    command_name: str,
    sensor_name: str,
  ) -> torch.Tensor:
    del offset  # resolved in __init__
    sensor: ContactSensor = env.scene[sensor_name]
    is_contact = sensor.data.current_contact_time > 0
    global_phase = ((env.episode_length_buf * env.step_dt) / period).unsqueeze(1)
    is_stance = ((global_phase + self.offsets) % 1.0) < threshold
    reward = (is_stance == is_contact).float().mean(dim=1)
    command = env.command_manager.get_command(command_name)
    assert command is not None
    return reward * (_total(command) > spec.COMMAND_DEADBAND).float()

  def reset(self, env_ids=None) -> None:
    del env_ids


def feet_clearance(
  env: ManagerBasedRlEnv,
  target_height: float,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Swing-foot height error weighted by foot speed (flat ground: height above z = 0)."""
  asset: Entity = env.scene[asset_cfg.name]
  foot_z = asset.data.site_pos_w[:, asset_cfg.site_ids, 2] - env.scene.env_origins[:, 2:3]
  speed = torch.norm(asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2], dim=-1)
  cost = torch.sum(torch.abs(foot_z - target_height) * speed, dim=1)
  command = env.command_manager.get_command(command_name)
  assert command is not None
  return cost * (_total(command) > spec.COMMAND_DEADBAND).float()


def stand_still(
  env: ManagerBasedRlEnv,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Squared joint deviation from the default pose while commanded to stand."""
  asset: Entity = env.scene[asset_cfg.name]
  diff = (
    asset.data.joint_pos[:, asset_cfg.joint_ids]
    - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
  )
  cost = torch.sum(torch.square(diff), dim=1)
  command = env.command_manager.get_command(command_name)
  assert command is not None
  return cost * (_total(command) <= spec.COMMAND_DEADBAND).float()


def stand_still_velocity(
  env: ManagerBasedRlEnv,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Squared joint speed while commanded to stand: a quiet stand, not a shuffle."""
  asset: Entity = env.scene[asset_cfg.name]
  cost = torch.sum(torch.square(asset.data.joint_vel[:, asset_cfg.joint_ids]), dim=1)
  command = env.command_manager.get_command(command_name)
  assert command is not None
  return cost * (_total(command) <= spec.COMMAND_DEADBAND).float()
