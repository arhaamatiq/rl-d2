"""Collect every number of a hardware run from its artifacts into summary.json and Markdown.

  python3 deploy/arena/tools/summarize_run.py runs/hw-01

Reads what the other tools wrote under the run directory (image.json, selftest.json,
stress evaluations, harness results, the kit simulator's reports) and prints the result
tables used in the run README. Nothing is typed by hand, so the README cannot drift from
the artifacts. Standard library only.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def load(path: Path):
  return json.loads(path.read_text()) if path.exists() else None


def fmt(x, digits=3):
  return "n/a" if x is None else f"{x:.{digits}f}"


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
    lines += ["### Training runs and time to the hardware bar", "",
              "| run | recipe | seed | cold start | first checkpoint to pass: wall clock | training time only | iteration | "
              "later checkpoints passing | pooled failures, checkpoints past 10 min |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
      rate = 100 * r["pooled_failures_after_10min"] / max(r["pooled_robots_after_10min"], 1)
      lines.append(
        f"| `{r['run']}` | {r['recipe']} | {r['seed']} | {fmt(r['startup_s'], 0)} s | "
        f"{fmt(r['first_pass_wall_min'], 1)} min | {fmt(r['first_pass_train_min'], 1)} min | {r['first_pass_iteration']} | "
        f"{r['passes_after_10min']} of {r['evals_after_10min']} | "
        f"{r['pooled_failures_after_10min']} of {r['pooled_robots_after_10min']} ({rate:.2f}%) |")
    lines.append("")

  # ---- stress evaluation of the submitted checkpoint --------------------------------
  stress = [(p.stem, load(p)) for p in sorted(run.glob("stress_eval*.json"))]
  if stress:
    out["stress"] = {name: {k: d[k] for k in ("envs", "seed", "failures", "falls", "thrash_stops", "base_spin_stops", "pushes")}
                     for name, d in stress}
    lines += ["### Submitted checkpoint under stress randomization (mjlab, GPU)", "",
              "| evaluation | robots | falls | thrash stops | base-rotation stops | walk error m/s | turn error rad/s | stand error m/s |",
              "|---|---|---|---|---|---|---|---|"]
    lines += [stress_row(name.replace("stress_eval", "stress").replace("_", " "), d) for name, d in stress]
    plain = [d for _, d in stress if not d["pushes"]]
    if plain:
      n = sum(d["envs"] for d in plain)
      f = sum(d["failures"] for d in plain)
      falls = sum(d["falls"] for d in plain)
      out["stress_pooled"] = {"robots": n, "failures": f, "falls": falls}
      lines += ["", f"Pooled without pushes: {falls} falls and {f - falls} motion stops in {n} robots "
                    f"({100 * f / n:.3f}%).", ""]
      m = plain[0]["margins"]
      lines += ["Margins over the surviving robots of the first evaluation (worst robot, and typical):", "",
                "| quantity | worst | typical | limit |", "|---|---|---|---|",
                f"| peak joint torque, fraction of profile rating | {fmt(m['torque_peak_fraction_of_limit']['worst'], 2)} "
                f"({m['torque_peak_fraction_of_limit']['joint']}) | {fmt(m['torque_peak_fraction_of_limit']['p50'], 2)} median | "
                "0.90 is the host's clip, 1.0 the rating |",
                f"| distance to a joint limit | {fmt(m['joint_limit_margin_rad']['worst'])} rad "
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
  harness = {p.stem: load(p) for p in sorted(run.glob("harness_*.json"))}
  if harness:
    lines += ["### Arena's plant and checker, in-process replica", "",
              "Handoff columns are the worst values in the 3 s after the host hands over, command still \"stand\".",
              "",
              "| case | runs | pass | peak torque / rating | thrash peak (limit 1.5) | tilt peak rad | "
              "handoff tilt rad | handoff speed m/s | handoff drift m | runs with warnings |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    out["harness"] = {}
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
      out["harness"][name] = {"runs": len(res), "passed": passed, "torque": torque, "thrash": thrash,
                              "tilt": tilt, "handoff_tilt": h_tilt, "handoff_speed": h_speed,
                              "handoff_drift": h_drift, "runs_with_warnings": warn, "statuses": statuses}
      lines.append(f"| {name.replace('harness_', '').replace('_', ' ')} | {len(res)} | {passed} | {fmt(torque, 2)} | "
                   f"{fmt(thrash, 2)} | {fmt(tilt, 2)} | {fmt(h_tilt, 2)} | {fmt(h_speed, 2)} | {fmt(h_drift, 2)} | {warn} |")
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
  official = []
  for check in sorted(run.glob("sim*/run-*/standing/builder-check.json")):
    rep = load(check.parent / "report.json") or {}
    official.append({
      "run": f"{check.parents[2].name}/{check.parents[1].name}", "builder_check": load(check)["status"],
      "status": rep.get("status"), "reason": rep.get("reason"), "seconds": rep.get("seconds"),
      "handoff": rep.get("policy_handoff_at_secs"), "commands": rep.get("commands"),
      "warnings": len(rep.get("warnings") or {}),
      "final_position": (rep.get("motion") or {}).get("final_position"),
      "thrash_event": bool((rep.get("thrash") or {}).get("event")),
    })
  if official:
    out["official_standing"] = official
    passed = sum(o["builder_check"] == "simulation_checks_complete" for o in official)
    lines += ["### The kit's own simulator: `bash sim.sh --seconds 60`", "",
              f"{passed} of {len(official)} runs reported `simulation_checks_complete`.", "",
              "| run | builder-check | status | reason | simulated s | handoff s | commands | warnings |",
              "|---|---|---|---|---|---|---|---|"]
    for o in official:
      lines.append(f"| {o['run']} | {o['builder_check']} | {o['status']} | {o['reason'] or ''} | "
                   f"{fmt(o['seconds'], 1)} | {fmt(o['handoff'], 1)} | {o['commands']} | {o['warnings']} |")
    lines.append("")
  counter = []
  for check in sorted(run.glob("sim*/run-*/counterfactuals/builder-check.json")):
    poses = []
    for pose in ("standing", "seated", "supine", "prone", "left_side", "right_side"):
      rep = load(check.parent / "poses" / pose / "report.json") or {}
      poses.append({"pose": pose, "status": rep.get("status"), "reason": rep.get("reason"),
                    "commands": rep.get("commands"), "seconds": rep.get("seconds"),
                    "handoff": rep.get("policy_handoff_at_secs"), "warnings": len(rep.get("warnings") or {})})
    counter.append({"run": f"{check.parents[2].name}/{check.parents[1].name}",
                    "builder_check": load(check)["status"], "poses": poses})
  if counter:
    out["official_counterfactuals"] = counter
    lines += ["### The kit's own simulator: `bash sim.sh --seconds 60 --counterfactuals`", ""]
    for c in counter:
      lines += [f"`{c['run']}`: builder-check `{c['builder_check']}`.", "",
                "| start pose | status | reason | commands sent | simulated s | handoff s | warnings |",
                "|---|---|---|---|---|---|---|"]
      for p in c["poses"]:
        lines.append(f"| {p['pose'].replace('_', ' ')} | {p['status']} | {p['reason'] or ''} | {p['commands']} | "
                     f"{fmt(p['seconds'], 1)} | {fmt(p['handoff'], 1)} | {p['warnings']} |")
      lines.append("")

  (run / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
  (run / "summary.md").write_text("\n".join(lines) + "\n")
  print("\n".join(lines))


if __name__ == "__main__":
  main()
