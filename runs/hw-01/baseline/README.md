# Baseline: the builder kit's own template controller

`template/policy.py` from kit `e93c492-v1`, built with the kit's `template/Dockerfile`
and run through the kit's `sim.sh` unmodified, before any RL-D2 code was involved.
It holds the pose it first measures.

| command | pose | status | reason | stopped at | handoff |
|---|---|---|---|---|---|
| `bash sim.sh --seconds 60` | standing | violation | `checked_command_expired` | 3.88 s | 2.0 s |
| `bash sim.sh --seconds 60 --counterfactuals` | standing | violation | `fall` | 4.47 s | 2.0 s |
| | seated | violation | `base_angular_speed_limit` | 0.60 s | none |
| | supine | violation | `base_angular_speed_limit` | 0.36 s | none |
| | prone | violation | `base_angular_speed_limit` | 0.35 s | none |
| | left side | violation | `base_angular_speed_limit` | 0.47 s | none |
| | right side | violation | `base_angular_speed_limit` | 0.42 s | none |

Observations:

* The first standing run was stopped by a timing deadline inside the simulator, not by
  anything the robot did. The second shows what the template actually does: it falls
  2.5 s after handoff, because holding a fixed pose is not balancing.
* In the five non-standing poses the stop happens before any handoff
  (`policy_handoff_at_secs: null`), while the host's own startup controller is driving
  the robot. So the kit's own template does not reach `simulation_checks_complete`
  under `--counterfactuals`. The likely reason is that the startup controller acts
  before a submission has authority, which would make the mode unreachable for any
  controller with this kit version; that reading has not been confirmed by HIM. See
  `docs/hardware/design-notes.md`, H11.

Traces (47 MB each) are not kept; reports, guards and controller logs are. The only edit
to those files: the absolute output directory in `builder-check.json` and `summary.json`
is replaced by `<kit-output>`.
