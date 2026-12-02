"""The training environment and the Arena controller must describe the same robot.

Builds the hardware task on CPU with no randomization and checks, against
``rl_d2.hw.spec`` and against ``deploy/arena/controller``:

  * joint order, default pose, gains, torque limits and physics rate in the compiled model;
  * the action -> joint target map, one action dimension at a time;
  * that the controller's observation vector equals the environment's actor
    observation for the same robot state, command, clock and previous action;
  * that mjlab's G1 and the builder kit's G1 are the same mechanism (joint order,
    axes, ranges, link frames and masses), when a kit is available.

A mismatch in any of these is the kind of bug that only shows up on the robot.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from rl_d2.hw import spec
from rl_d2.hw.bundle import write_zero_bundle

REPO = Path(__file__).resolve().parents[1]
KIT = REPO / "deploy" / "arena" / ".kit" / "g1-builder-kit"
sys.path.insert(0, str(REPO / "deploy" / "arena"))


@pytest.fixture(scope="module")
def env():
  from mjlab.envs import ManagerBasedRlEnv

  from rl_d2.hw.env_cfg import make_hw_env_cfg

  cfg = make_hw_env_cfg("nominal")
  cfg.scene.num_envs = 2
  cfg.seed = 3
  e = ManagerBasedRlEnv(cfg=cfg, device="cpu")
  yield e
  e.close()


def _joint_of_actuator(model, i):
  return model.joint(int(model.actuator_trnid[i, 0])).name.split("/")[-1]


def test_compiled_model_matches_spec(env):
  robot = env.scene["robot"]
  assert tuple(robot.joint_names) == spec.JOINT_NAMES
  assert torch.allclose(robot.data.default_joint_pos[0], torch.tensor(spec.DEFAULT_POSE), atol=1e-6)
  m = env.sim.mj_model
  assert m.nu == spec.NUM_JOINTS
  by_joint = {_joint_of_actuator(m, i): i for i in range(m.nu)}
  for j, name in enumerate(spec.JOINT_NAMES):
    a = by_joint[name]
    assert m.actuator_gainprm[a, 0] == pytest.approx(spec.HOST_KP[j]), name
    assert -m.actuator_biasprm[a, 1] == pytest.approx(spec.HOST_KP[j]), name
    assert -m.actuator_biasprm[a, 2] == pytest.approx(spec.HOST_KD[j]), name
    assert m.actuator_forcerange[a, 1] == pytest.approx(spec.EFFORT_LIMIT[j]), name
    dof = m.joint(int(m.actuator_trnid[a, 0])).dofadr[0]
    assert m.dof_armature[dof] == pytest.approx(spec.PLANT_ARMATURE), name
    assert m.dof_frictionloss[dof] == pytest.approx(spec.PLANT_FRICTIONLOSS), name
    lo, hi = spec.HOST_POSITION_LIMITS[j]
    assert tuple(m.jnt_range[int(m.actuator_trnid[a, 0])]) == pytest.approx((lo, hi), abs=2e-5), name
  assert env.step_dt == pytest.approx(spec.CONTROL_DT)
  om = env.observation_manager
  assert tuple(om.active_terms["actor"]) == tuple(n for n, _ in spec.OBS_LAYOUT)
  assert [int(np.prod(d)) for d in om.group_obs_term_dim["actor"]] == [w for _, w in spec.OBS_LAYOUT]


def test_action_maps_to_the_named_joint(env):
  """Action i moves joint i's target by ACTION_SCALE[i] and nothing else."""
  robot = env.scene["robot"]
  env.reset()
  default = torch.tensor(spec.DEFAULT_POSE)
  for i in range(spec.NUM_JOINTS):
    action = torch.zeros(2, spec.NUM_JOINTS)
    action[:, i] = 0.2
    env.action_manager.process_action(action)
    env.action_manager.apply_action()
    target = robot.data.joint_pos_target[0]
    expected = default.clone()
    expected[i] += 0.2 * spec.ACTION_SCALE[i]
    assert torch.allclose(target, expected, atol=1e-6), spec.JOINT_NAMES[i]
    # A huge action stops at the joint limit, as it does behind Arena's checker.
    for sign, bound in ((-1.0, 0), (1.0, 1)):
      action[:, i] = sign * 1000.0
      env.action_manager.process_action(action)
      env.action_manager.apply_action()
      assert float(robot.data.joint_pos_target[0, i]) == pytest.approx(
        spec.HOST_POSITION_LIMITS[i][bound], abs=1e-6), spec.JOINT_NAMES[i]


def test_controller_observation_equals_training_observation(env, tmp_path):
  from controller.core import ControllerCore, projected_gravity

  write_zero_bundle(tmp_path)
  core = ControllerCore(str(tmp_path), log=lambda _text: None)
  robot = env.scene["robot"]
  term = env.command_manager.get_term("twist")
  obs, _ = env.reset()
  rng = np.random.default_rng(0)
  commands = [(0.0, 0.0, 0.0), (0.4, 0.0, 0.0), (0.05, 0.02, 0.0), (0.0, 0.0, -0.5), (0.3, -0.2, 0.4)]
  worst = 0.0
  for k in range(40):
    cmd = commands[(k // 8) % len(commands)]
    term.vel_command_b[:] = torch.tensor(cmd)
    term.time_left[:] = 1.0e9  # never resample during the test
    for flag in (term.is_heading_env, term.is_standing_env, term.is_world_env, term.is_forward_env):
      flag[:] = False
    action = torch.as_tensor(rng.normal(0.0, 0.4, size=(2, spec.NUM_JOINTS)), dtype=torch.float32)
    obs, _, terminated, truncated, _ = env.step(action)
    if bool((terminated | truncated)[0]):
      continue  # the post-reset observation belongs to a new episode
    q = robot.data.joint_pos[0].numpy().astype(np.float64)
    dq = robot.data.joint_vel[0].numpy().astype(np.float64)
    quat = robot.data.root_link_quat_w[0].numpy().astype(np.float64)
    gyro = env.scene["robot/imu_ang_vel"].data[0].numpy().astype(np.float64)
    core.command[:] = cmd
    core.last_action = action[0].numpy().astype(np.float64)
    core.clock_s = float(env.episode_length_buf[0]) * env.step_dt
    mine = core._observation(q, dq, gyro, projected_gravity(quat))
    theirs = obs["actor"][0].numpy().astype(np.float64)
    worst = max(worst, float(np.max(np.abs(mine - theirs))))
    np.testing.assert_allclose(mine, theirs, atol=2e-5, err_msg=f"step {k} command {cmd}")
    # And the controller's joint targets equal the environment's for the same action.
    np.testing.assert_allclose(core.targets_from_action(action[0].numpy()),
                               robot.data.joint_pos_target[0].numpy(), atol=1e-6)
  assert worst < 2e-5


@pytest.mark.skipif(not KIT.is_dir(), reason="builder kit not fetched")
def test_mjlab_g1_and_kit_g1_are_the_same_mechanism(env):
  """Same joint order, axes, ranges, parent chain, link offsets and masses."""
  import mujoco

  kit_xml = KIT / "packages/policy_safety/src/policy_safety/robots/g1/g1_robot.xml"
  kit = mujoco.MjModel.from_xml_path(str(kit_xml))
  ours = env.sim.mj_model

  def find(model, name):
    for j in range(model.njnt):
      if model.joint(j).name.split("/")[-1] == name:
        return j
    raise KeyError(name)

  def body_name(model, b):
    return model.body(b).name.split("/")[-1]

  for name in spec.JOINT_NAMES:
    a, b = find(ours, name), find(kit, name)
    np.testing.assert_allclose(ours.jnt_axis[a], kit.jnt_axis[b], atol=1e-6, err_msg=name)
    np.testing.assert_allclose(ours.jnt_range[a], kit.jnt_range[b], atol=2e-5, err_msg=name)
    ba, bb = int(ours.jnt_bodyid[a]), int(kit.jnt_bodyid[b])
    assert body_name(ours, ba) == body_name(kit, bb), name
    assert body_name(ours, int(ours.body_parentid[ba])) == body_name(kit, int(kit.body_parentid[bb])), name
    np.testing.assert_allclose(ours.body_pos[ba], kit.body_pos[bb], atol=1e-5, err_msg=name)
    np.testing.assert_allclose(np.abs(ours.body_quat[ba]), np.abs(kit.body_quat[bb]), atol=1e-5, err_msg=name)
    assert ours.body_mass[ba] == pytest.approx(kit.body_mass[bb], rel=1e-3), name
  # Unitree SDK order is the order of the kit's actuators.
  kit_order = [kit.joint(int(kit.actuator_trnid[i, 0])).name for i in range(kit.nu)]
  assert tuple(kit_order) == spec.JOINT_NAMES
  # Same total mass, so the same weight on the feet.
  def robot_mass(model):
    return float(sum(model.body_mass[b] for b in range(1, model.nbody) if "terrain" not in model.body(b).name))
  assert robot_mass(ours) == pytest.approx(robot_mass(kit), rel=2e-3)
