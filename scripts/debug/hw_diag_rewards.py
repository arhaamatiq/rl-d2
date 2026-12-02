"""Mean per-step reward by term under random actions (what PPO sees at iteration 0)."""
import sys

import torch
from mjlab.envs import ManagerBasedRlEnv

from rl_d2.hw.env_cfg import make_hw_env_cfg

std = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
cfg = make_hw_env_cfg("train"); cfg.scene.num_envs = 1024
env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
obs, _ = env.reset()
rm = env.reward_manager
names = rm.active_terms
tot = torch.zeros(len(names), device="cuda:0"); n = 0; dones = 0
torch.manual_seed(0)
for _k in range(150):
    a = torch.randn(1024, 29, device="cuda:0") * std
    obs, rew, term, trunc, info = env.step(a)
    tot += rm._step_reward.mean(dim=0); n += 1; dones += int(term.sum())
print(f"action std {std}: terminations/step {dones/n:.1f} of 1024 -> mean episode length {1024*n/max(dones,1):.1f} steps")
per = (tot / n)
for name, v in sorted(zip(names, per.tolist(), strict=False), key=lambda x: x[1]):
    print(f"  {name:26s} {v*env.step_dt:+.4f} per step  (rate {v:+.3f}/s)")
print("  sum per step", float(per.sum() * env.step_dt))
