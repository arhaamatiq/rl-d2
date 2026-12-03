"""Collect every number of a hardware run from its artifacts into summary.json and Markdown.

  python3 deploy/arena/tools/summarize_run.py runs/hw-01

Reads what the other tools wrote under the run directory (image.json, selftest.json,
stress_eval/, harness/, the kit simulator's reports) and prints the result tables the
run README quotes. Nothing is typed by hand, so the README cannot drift from the
artifacts. Standard library only.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def load(path: Path):
  return json.loads(path.read_text()) if path.exists() else None


def fmt(x, digits=3):
  return "n/a" if x is None else f"{x:.{digits}f}"


def results(run: Path, sub: str, pattern: str) -> list[Path]:
  """Result files in run/sub/, or directly in run/ (the layout of builds before hw-01's last)."""
  return sorted((run / sub).glob(pattern)) or sorted(run.glob(pattern))


def stress_row(name: str, d: dict) -> str:
  walk = max(s["lin_err_mean"] for s in d["segments"] if abs(s["command"][0]) > 0)
  turn = max(s["yaw_err_mean"] for s in d["segments"] if abs(s["command"][2]) > 0)
  stand = max(s["lin_err_mean"] for s in d["segments"] if not any(s["command"]))
  return (f"| {name} | {d['envs']} | {d['falls']} | {d['thrash_stops']} | {d['base_spin_stops']} | "
          f"{fmt(walk)} | {fmt(turn)} | {fmt(stand)} |")


def main() -> None:
  run = Path(sys.argv[1])
  out: dict = {"run": run.name}
  lines: list[str] = []

  image, selftest = load(run / "image.json"), load(run / "selftest.json")
  if image:
    out["image"] = image
    lines += ["### Identity", "", "| | |", "|---|---|",
              f"| repository commit of the image build | `{image['repository_commit']}` |",
              f"| image id | `{image['image_id']}` |",
              f"| platform, entrypoint | {image['platform']}, `{' '.join(image['entrypoint'])}` |",
              f"| `submission.tar` sha256 | `{image['submission_tar_sha256']}` |",
              f"| `submission.tar` size | {image['submission_tar_bytes'] / 1e6:.1f} MB |",
              f"| policy (`policy.npz`) sha256 | `{image['policy_sha256']}` |", ""]
  if selftest:
    out["selftest"] = selftest
    lines += ["### Inference inside the arm64 container", "",
              f"Python {selftest['python']}, NumPy {selftest['numpy']}, network {selftest['layer_sizes']}.", "",
              "| | mean | 99th percentile | max | deadline |", "|---|---|---|---|---|",
              f"| policy forward pass | {selftest['inference_ms']['mean']:.3f} ms | {selftest['inference_ms']['p99']:.3f} ms | "
              f"{selftest['inference_ms']['max']:.3f} ms | 200 ms |",
              f"| whole controller tick | {selftest['tick_ms']['mean']:.3f} ms | {selftest['tick_ms']['p99']:.3f} ms | "
              f"{selftest['tick_ms']['max']:.3f} ms | 200 ms |", ""]

  # ---- training --------------------------------------------------------------------
  rows = []
  for scan_path in sorted(run.glob("training/*/hw_bar_scan.json")):
    scan, meta = load(scan_path), load(scan_path.parent / "run.json")
    cps = scan["checkpoints"]
    late = [c for c in cps if c["t_train_s"] >= 600]
    first = scan["first_pass"]
    clock = (meta or {}).get("clock", {})
    rows.append({
      "run": scan_path.parent.name, "recipe": (meta or {}).get("recipe"), "seed": (meta or {}).get("seed"),
      "commit": (meta or {}).get("commit"), "gpu": (meta or {}).get("gpu"),
      "startup_s": clock.get("first_iter_start"), "total_wall_s": clock.get("done"),
      "first_pass_wall_min": None if first is None else first["t_wall_s"] / 60,
      "first_pass_train_min": None if first is None else first["t_train_s"] / 60,
      "first_pass_iteration": None if first is None else first["iteration"],
      "checkpoints": len(cps), "passes_after_10min": sum(c["passed"] for c in late),
      "evals_after_10min": len(late),
      "pooled_failures_after_10min": sum(c["failures"] for c in late),
      "pooled_robots_after_10min": 2048 * len(late),
    })
  if rows:
    out["training"] = rows
    lines += ["### Training runs: first passage of the simulation qualification threshold", "",
              "The threshold requires zero failures among 2,048 simulated robots, which is at the noise floor of "
              "a batch that size: a run first passes early and most of its later checkpoints then miss by a few "
              "robots. The time below is therefore a first-passage time, not a convergence time, and the pooled "
              "failure rate is the steadier figure.", "",
              "| run | recipe | seed | cold start | first checkpoint to pass: wall clock | training time only | iteration | "
              "checkpoints past 10 min that pass | pooled failures, checkpoints past 10 min |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
      rate = 100 * r["pooled_failures_after_10min"] / max(r["pooled_robots_after_10min"], 1)
      lines.append(
        f"| `{r['run']}` | {r['recipe']} | {r['seed']} | {fmt(r['startup_s'], 0)} s | "
        f"{fmt(r['first_pass_wall_min'], 1)} min | {fmt(r['first_pass_train_min'], 1)} min | {r['first_pass_iteration']} | "
        f"{r['passes_after_10min']} of {r['evals_after_10min']} | "
        f"{r['pooled_failures_after_10min']} of {r['pooled_robots_after_10min']} ({rate:.2f}%) |")
    lines.append("")

  # ---- stress evaluation of the released checkpoint ---------------------------------
  stress = [(p.stem, load(p)) for p in results(run, "stress_eval", "stress_eval*.json")]
  if stress:
    def mode(d):
      hold, budget, host = (bool(d.get(k)) for k in ("heading_hold", "torque_projection", "host_clip"))
      if hold and budget and host:
        return "as deployed"
      if hold and host:
        return "host clip, no torque budget"
      if hold:
        return "heading hold only"
      return "plain schedule"

    rank = {"as deployed": 0, "host clip, no torque budget": 1, "heading hold only": 2, "plain schedule": 3}
    groups: dict = {}
    for _, d in stress:
      groups.setdefault((mode(d), d["level"], bool(d["pushes"])), []).append(d)
    order = sorted(groups, key=lambda k: (rank[k[0]], k[2], k[1] != "stress"))
    out["stress"] = []
    lines += ["### Released checkpoint in mjlab (GPU), test schedule", "",
              "Every count is of simulated robot instances (seeds × 2,048). "
              "`stress` is wider than training in every physical and sensor parameter except foot friction; `train` is the "
              "training randomization without its pushes. \"As deployed\" is the robot behind Arena's host: the "
              "controller's heading hold and torque budget, then the host's own projection of every target "
              "to 90% of the joint's rating. \"Host clip, no torque budget\" is the same without the controller's "
              "budget, to show what that budget costs. \"Plain schedule\" is the training environment's own "
              "actuator model (torque capped, no host clip), which is how the qualification threshold was frozen.", "",
              "| schedule | randomization | pushes | simulated robots | falls | thrash stops | base-rotation stops | failure rate | "
              "walk error m/s | turn error rad/s | stand error m/s | seeds |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key in order:
      ds = groups[key]
      n = sum(d["envs"] for d in ds)
      falls, thrash, spin = (sum(d[k] for d in ds) for k in ("falls", "thrash_stops", "base_spin_stops"))
      walk = max(max(s_["lin_err_mean"] for s_ in d["segments"] if abs(s_["command"][0]) > 0) for d in ds)
      turn = max(max(s_["yaw_err_mean"] for s_ in d["segments"] if abs(s_["command"][2]) > 0) for d in ds)
      stand = max(max(s_["lin_err_mean"] for s_ in d["segments"] if not any(s_["command"])) for d in ds)
      seeds = sorted(d["seed"] for d in ds)
      row = {"mode": key[0], "level": key[1], "pushes": key[2], "robots": n, "falls": falls,
             "thrash_stops": thrash, "base_spin_stops": spin, "seeds": seeds,
             "walk_err": walk, "turn_err": turn, "stand_err": stand}
      out["stress"].append(row)
      seed_text = f"{seeds[0]}–{seeds[-1]}" if len(seeds) > 1 else str(seeds[0])
      lines.append(
        f"| {key[0]} | {key[1]} | {'0.5 m/s kicks' if key[2] else 'none'} | {n} | "
        f"{falls} | {thrash} | {spin} | {100 * (falls + thrash + spin) / n:.3f}% | {fmt(walk)} | {fmt(turn)} | "
        f"{fmt(stand)} | {seed_text} |")
    lines.append("")
    deployed = [d for d in groups.get(("as deployed", "stress", False), []) if d.get("end_pose")]
    if deployed:
      lines += ["Where the surviving robots are at the end of the schedule, as deployed (5th to 95th percentile "
                "over each batch; ahead and left of the start, heading relative to the start):", "",
                "| randomization | ahead m | left m | heading rad |", "|---|---|---|---|"]
      for level in ("train", "stress"):
        ds = [d for d in groups.get(("as deployed", level, False), []) if d.get("end_pose")]
        if ds:
          e = ds[0]["end_pose"]
          lines.append(f"| {level} | {e['ahead_m']['p05']:.2f} to {e['ahead_m']['p95']:.2f} | "
                       f"{e['left_m']['p05']:+.2f} to {e['left_m']['p95']:+.2f} | "
                       f"{e['heading_rad']['p05']:+.2f} to {e['heading_rad']['p95']:+.2f} |")
      lines.append("")
    margin_src = groups.get(("as deployed", "stress", False)) or groups.get(("plain schedule", "stress", False))
    if margin_src:
      m = sorted(margin_src, key=lambda d: d["seed"])[0]["margins"]
      lines += ["Margins over the surviving robots of the first stress batch (worst robot, and typical):", "",
                "| quantity | worst | typical | limit |", "|---|---|---|---|",
                f"| peak joint torque, fraction of profile rating | {fmt(m['torque_peak_fraction_of_limit']['worst'], 2)} "
                f"({m['torque_peak_fraction_of_limit']['joint']}) | {fmt(m['torque_peak_fraction_of_limit']['p50'], 2)} median | "
                "training caps torque at 0.90 of the rating, the host's clip |",
                f"| distance to a joint limit (negative: past the modelled limit) | "
                f"{fmt(m['joint_limit_margin_rad']['worst'])} rad "
                f"({m['joint_limit_margin_rad']['joint']}) | {fmt(m['joint_limit_margin_rad']['p01'])} rad, 1st percentile | 0 |",
                f"| peak joint speed, fraction of rating | {fmt(m['joint_speed_peak_fraction_of_rating']['worst'], 2)} "
                f"({m['joint_speed_peak_fraction_of_rating']['joint']}) | "
                f"{fmt(m['joint_speed_peak_fraction_of_rating']['p99'], 2)}, 99th percentile | 1.0 (a warning on Arena) |",
                f"| thrash score, momentary | {fmt(m['thrash_weighted_rms']['worst'], 2)} | "
                f"{fmt(m['thrash_weighted_rms']['p50'], 2)} median, {fmt(m['thrash_weighted_rms']['p99'], 2)} 99th | "
                "1.5 held for 0.5 s |",
                f"| base angular speed | {fmt(m['base_angular_speed_rad_s']['worst'], 2)} rad/s | | 6.0 rad/s |",
                f"| pelvis tilt | {fmt(m['tilt_rad']['worst'], 2)} rad | {fmt(m['tilt_rad']['p99'], 2)} rad, 99th | 1.0 rad |", ""]

  # ---- kit plant, in-process ----------------------------------------------------------
  harness = {p.stem: load(p) for p in results(run, "harness", "harness_*.json")}
  if harness:
    lines += ["### Arena's plant and checker, in-process replica", ""]
    sens = {q_.stem: load(q_) for q_ in sorted((run / "sensitivity").glob("harness_*.json"))}
    pooled = {**harness, **sens}
    cohorts = [
      ("standard perturbations, three pushes per session", ["harness_seeds", "harness_seeds_1000_up"], True),
      ("harder pushes", ["harness_seeds_hard", "harness_seeds_hard_1000_up"], True),
      ("no pushes", ["harness_no_pushes"], True),
      ("no pushes, 1 and 2 extra control steps of latency",
       ["harness_no_pushes_latency_plus_1_step", "harness_no_pushes_latency_plus_2_steps"], False),
      ("harder pushes, 1 and 2 extra control steps of latency",
       ["harness_seeds_hard_1000_up_latency_plus_1_step", "harness_seeds_hard_1000_up_latency_plus_2_steps"], False),
    ]

    def tally(names):
      rs = [r for n_ in names for r in pooled.get(n_, [])]
      over = sum(1 for r in rs if r["margins"] and r["margins"].get("request_commands_over_rating", 0) > 0)
      return len(rs), sum(r["passed"] for r in rs), over

    rows_c = [(label, tally(names), core) for label, names, core in cohorts if any(n_ in pooled for n_ in names)]
    if rows_c:
      out["cohorts"] = [{"cohort": label, "sessions": t[0], "passed": t[1],
                         "sessions_with_a_command_over_a_rating": t[2], "in_matrix": core} for label, t, core in rows_c]
      core_t = [t for _, t, core in rows_c if core]
      lines += ["Perturbed sessions by cohort. The qualification matrix is the first three rows; the latency rows "
                "add delay beyond the simulator's own and are reported apart from it.", "",
                "| cohort | sessions | passed | sessions with a command over a joint's torque rating |",
                "|---|---|---|---|"]
      for label, t, core in rows_c:
        if not core and core_t:
          lines.append(f"| **qualification matrix** | **{sum(t_[0] for t_ in core_t)}** | "
                       f"**{sum(t_[1] for t_ in core_t)}** | **{sum(t_[2] for t_ in core_t)}** |")
          core_t = []
        lines.append(f"| {label} | {t[0]} | {t[1]} | {t[2]} |")
      if core_t:
        lines.append(f"| **qualification matrix** | **{sum(t_[0] for t_ in core_t)}** | "
                     f"**{sum(t_[1] for t_ in core_t)}** | **{sum(t_[2] for t_ in core_t)}** |")
      lines.append("")
    lines += ["Per result file. Handoff columns are the worst values in the 3 s after the host hands over, command still \"stand\".",
              "",
              "| case | runs | pass | peak torque / rating | thrash peak (limit 1.5) | tilt peak rad | "
              "handoff tilt rad | handoff speed m/s | handoff drift m | runs with warnings |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    out["harness"] = {}
    ankle: dict = {}
    for name, res in harness.items():
      ok = [r for r in res if r["margins"]]
      passed = sum(r["passed"] for r in res)
      torque = max((r["margins"]["torque_peak_fraction_of_limit"] for r in ok), default=None)
      thrash = max((r["margins"]["thrash_peak_weighted_rms"] for r in ok), default=None)
      tilt = max((r["margins"]["tilt_peak_rad"] for r in ok), default=None)
      h_tilt = max((r["margins"].get("handoff_tilt_peak_rad", 0.0) for r in ok), default=None)
      h_speed = max((r["margins"].get("handoff_speed_peak_mps", 0.0) for r in ok), default=None)
      h_drift = max((r["margins"].get("handoff_drift_m", 0.0) for r in ok), default=None)
      warn = sum(1 for r in res if r["warnings"])
      statuses = sorted({r["status"] for r in res})
      jl = min((r["margins"]["joint_limit_margin_rad"] for r in ok), default=None)
      # Torque: what the submitted commands asked for when they reached the host, and what
      # the plant was then asked for between commands (every 2 ms), as fractions of rating.
      request = max((r["margins"].get("request_torque_peak_fraction_of_rating", 0.0) for r in ok), default=None)
      over_runs = sum(1 for r in ok if r["margins"].get("request_commands_over_rating", 0) > 0)
      over_cmds = sum(r["margins"].get("request_commands_over_rating", 0) for r in ok)
      demand = max((r["margins"].get("plant_demand_peak_fraction_of_rating", 0.0) for r in ok), default=None)
      demand_ms = sorted(r["margins"].get("plant_demand_over_rating_ms", 0) for r in ok) or [0]
      out["harness"][name] = {"runs": len(res), "passed": passed, "torque": torque, "thrash": thrash,
                              "tilt": tilt, "handoff_tilt": h_tilt, "handoff_speed": h_speed,
                              "handoff_drift": h_drift, "runs_with_warnings": warn, "statuses": statuses,
                              "joint_limit_margin_min": jl, "request_torque_peak_fraction": request,
                              "runs_with_a_command_over_rating": over_runs, "commands_over_rating": over_cmds,
                              "plant_demand_peak_fraction": demand,
                              "plant_demand_over_rating_ms_median": demand_ms[len(demand_ms) // 2],
                              "plant_demand_over_rating_ms_max": demand_ms[-1]}
      ankle[name] = (request, over_runs, over_cmds, demand, demand_ms[len(demand_ms) // 2], demand_ms[-1], jl)
      lines.append(f"| {name.replace('harness_', '').replace('_', ' ')} | {len(res)} | {passed} | {fmt(torque, 2)} | "
                   f"{fmt(thrash, 2)} | {fmt(tilt, 2)} | {fmt(h_tilt, 2)} | {fmt(h_speed, 2)} | {fmt(h_drift, 2)} | {warn} |")
    lines.append("")
    lines += ["Torque, as fractions of each joint's rating (the tightest joint is ankle pitch throughout). "
              "\"Requested\" is the PD demand of each submitted command at the moment the host receives it: "
              "above 1.0 the simulator records a warning, and the kit's checker can be configured to stop. "
              "\"In the plant\" is the demand between commands, every 2 ms, after the host's own clip at 0.9.", "",
              "| case | requested, worst command | runs with a command over the rating | such commands | "
              "in the plant, peak | time over the rating per run: median | worst run | "
              "smallest joint-limit margin (negative: past the limit) |",
              "|---|---|---|---|---|---|---|---|"]
    for name, (request, over_runs, over_cmds, demand, med, worst, jl) in ankle.items():
      lines.append(f"| {name.replace('harness_', '').replace('_', ' ')} | {fmt(request, 2)} | {over_runs} | {over_cmds} | "
                   f"{fmt(demand, 2)} | {med} ms | {worst} ms | {fmt(jl)} rad |")
    lines.append("")
    sensitivity = sens
    if sensitivity:
      out["sensitivity"] = {}
      lines += ["Outside the matrix: the hardest pushes together with extra latency. Sessions fail here, and "
                "commands reach the host over a rating, because the joint state the controller budgeted against "
                "is one or two control steps old by the time the command arrives.", "",
                "| case | runs | pass | runs with a command over a rating | requested, worst command | tilt peak rad |",
                "|---|---|---|---|---|---|"]
      for name, res in sensitivity.items():
        ok = [r for r in res if r["margins"]]
        row = {"runs": len(res), "passed": sum(r["passed"] for r in res),
               "runs_with_a_command_over_rating": sum(1 for r in ok if r["margins"]["request_commands_over_rating"] > 0),
               "request_torque_peak_fraction": max(r["margins"]["request_torque_peak_fraction_of_rating"] for r in ok),
               "tilt": max(r["margins"]["tilt_peak_rad"] for r in ok)}
        out["sensitivity"][name] = row
        lines.append(f"| {name.replace('harness_', '').replace('_', ' ')} | {row['runs']} | {row['passed']} | "
                     f"{row['runs_with_a_command_over_rating']} | {fmt(row['request_torque_peak_fraction'], 2)} | "
                     f"{fmt(row['tilt'], 2)} |")
      lines.append("")
    quiet = harness.get("harness_no_pushes")
    if quiet and all(r.get("tracking") for r in quiet):
      labels = ["stand 10 s", "walk 0.3 m/s, 5 s", "walk 0.5 m/s, 4 s", "stand 3 s", "turn left 0.4 rad/s, 6 s",
                "stand 3 s", "turn right 0.4 rad/s, 6 s"]

      def q(values, p):
        values = sorted(values)
        return values[min(len(values) - 1, int(p * len(values)))]

      lines += [f"Where the robot is at the end of each schedule segment, {len(quiet)} sessions with sensor and "
                "plant offsets and nobody pushing (5th to 95th percentile, and the extremes):", "",
                "| end of | ahead m | left m | left m, extremes | heading rad |", "|---|---|---|---|---|"]
      path = []
      for i, label in enumerate(labels):
        poses = [r["tracking"][i]["end_pose"] for r in quiet if len(r["tracking"]) > i and "end_pose" in r["tracking"][i]]
        if not poses:
          continue
        xs, ys, yaw = ([pose[k] for pose in poses] for k in range(3))
        path.append({"segment": label, "ahead": [q(xs, .05), q(xs, .95), max(xs)], "left": [q(ys, .05), q(ys, .95)],
                     "left_extremes": [min(ys), max(ys)], "heading": [q(yaw, .05), q(yaw, .95)]})
        lines.append(f"| {label} | {q(xs, .05):.2f} to {q(xs, .95):.2f} (max {max(xs):.2f}) | {q(ys, .05):+.2f} to {q(ys, .95):+.2f} | "
                     f"{min(ys):+.2f} / {max(ys):+.2f} | {q(yaw, .05):+.2f} to {q(yaw, .95):+.2f} |")
      out["path_no_pushes"] = path
      lines.append("")
    nominal = harness.get("harness_nominal")
    if nominal and nominal[0].get("tracking"):
      r = nominal[0]
      out["nominal_tracking"] = r["tracking"]
      out["nominal_final_position"] = r["final_position"]
      lines += ["Tracking in Arena's plant, nominal run (mean over each segment after 1.5 s):", "",
                "| command | achieved forward m/s | achieved yaw rate rad/s |", "|---|---|---|"]
      for t in r["tracking"]:
        c = t["command"]
        label = "stand" if not any(c) else (f"forward {c[0]} m/s" if c[0] else f"turn {c[2]:+} rad/s")
        lines.append(f"| {label} | {t['mean_vx']:+.3f} | {t['mean_wz']:+.3f} |")
      p = r["final_position"]
      lines += ["", f"End of the 60 s run: {p[0]:.2f} m ahead of the start, {p[1]:+.2f} m to the side.", ""]

  # ---- official simulator ---------------------------------------------------------------
  # The run directory itself holds the runs of the release archive on the build machine;
  # ci/ holds the outputs of the arm64 Linux CI job (a rebuild of the same commit).
  venues = [("", run, "the release archive, on the machine that built it"),
            ("hosted/", run / "hosted", "the hosted archive, downloaded by the arm64 Linux CI runner"),
            ("ci/", run / "ci", "a rebuild of the same commit, on the arm64 Linux CI runner")]
  for prefix, base, label in venues:
    official = []
    for check in sorted(base.glob("sim*/run-*/standing/builder-check.json")):
      rep = load(check.parent / "report.json") or {}
      official.append({
        "run": f"{prefix}{check.parents[2].name}/{check.parents[1].name}", "builder_check": load(check)["status"],
        "status": rep.get("status"), "reason": rep.get("reason"), "seconds": rep.get("seconds"),
        "handoff": rep.get("policy_handoff_at_secs"), "commands": rep.get("commands"),
        "warnings": len(rep.get("warnings") or {}),
        "final_position": (rep.get("motion") or {}).get("final_position"),
        "thrash_event": bool((rep.get("thrash") or {}).get("event")),
      })
    if official:
      out.setdefault("official_standing", {})[prefix or "local/"] = official
      passed = sum(o["builder_check"] == "simulation_checks_complete" for o in official)
      # The hosted archive is the run's own archive, fetched back: it has no image.json of its own.
      other = load(base / "image.json") or ((image or {}) if prefix == "hosted/" else {})
      lines += [f"### The kit's own simulator, `bash sim.sh --seconds 60`: {label}", "",
                f"{passed} of {len(official)} runs reported `simulation_checks_complete`. "
                f"Image `{other.get('image_id', '?')}`, commit `{str(other.get('repository_commit', '?'))[:12]}`, "
                f"policy `{str(other.get('policy_sha256', '?'))[:12]}`.", "",
                "| run | builder-check | status | reason | simulated s | handoff s | commands | joints with warnings |",
                "|---|---|---|---|---|---|---|---|"]
      for o in official:
        lines.append(f"| {o['run']} | {o['builder_check']} | {o['status']} | {o['reason'] or ''} | "
                     f"{fmt(o['seconds'], 1)} | {fmt(o['handoff'], 1)} | {o['commands']} | {o['warnings']} |")
      lines.append("")
    counter = []
    for check in sorted(base.glob("sim*/run-*/counterfactuals/builder-check.json")):
      poses = []
      for pose in ("standing", "seated", "supine", "prone", "left_side", "right_side"):
        rep = load(check.parent / "poses" / pose / "report.json") or {}
        poses.append({"pose": pose, "status": rep.get("status"), "reason": rep.get("reason"),
                      "commands": rep.get("commands"), "seconds": rep.get("seconds"),
                      "handoff": rep.get("policy_handoff_at_secs"), "warnings": len(rep.get("warnings") or {})})
      counter.append({"run": f"{prefix}{check.parents[2].name}/{check.parents[1].name}",
                      "builder_check": load(check)["status"], "poses": poses})
    if counter:
      out.setdefault("official_counterfactuals", {})[prefix or "local/"] = counter
      lines += [f"### The kit's own simulator, `bash sim.sh --seconds 60 --counterfactuals`: {label}", ""]
      for c in counter:
        lines += [f"`{c['run']}`: builder-check `{c['builder_check']}`.", "",
                  "| start pose | status | reason | commands sent | simulated s | handoff s | joints with warnings |",
                  "|---|---|---|---|---|---|---|"]
        for p_ in c["poses"]:
          lines.append(f"| {p_['pose'].replace('_', ' ')} | {p_['status']} | {p_['reason'] or ''} | {p_['commands']} | "
                       f"{fmt(p_['seconds'], 1)} | {fmt(p_['handoff'], 1)} | {p_['warnings']} |")
        lines.append("")

  (run / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
  (run / "summary.md").write_text("\n".join(lines) + "\n")
  print("\n".join(lines))


if __name__ == "__main__":
  main()
