"""Deploy bundle: the two files the Arena controller loads.

  policy.npz   obs_mean, obs_denom, w0..wN, b0..bN as float32
  policy.json  network shape, the full hardware spec, provenance, sha256 of the npz

NumPy only, so the controller, the harness and the tests can read and write bundles
without torch.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np

from rl_d2.hw import spec

FORMAT = "rld2-arena-bundle-v1"


def write_bundle(out_dir, obs_mean, obs_denom, weights, biases, *, activation="elu",
                 source="unknown", provenance=None) -> dict:
  out = Path(out_dir)
  out.mkdir(parents=True, exist_ok=True)
  arrays = {
    "obs_mean": np.asarray(obs_mean, dtype=np.float32),
    "obs_denom": np.asarray(obs_denom, dtype=np.float32),
  }
  for i, (w, b) in enumerate(zip(weights, biases, strict=True)):
    arrays[f"w{i}"] = np.asarray(w, dtype=np.float32)
    arrays[f"b{i}"] = np.asarray(b, dtype=np.float32)
  if arrays["w0"].shape[1] != spec.OBS_DIM or arrays["obs_mean"].shape != (spec.OBS_DIM,):
    raise ValueError(f"policy input width {arrays['w0'].shape[1]} != spec {spec.OBS_DIM}")
  if arrays[f"w{len(weights) - 1}"].shape[0] != spec.NUM_JOINTS:
    raise ValueError("policy output width != joint count")
  if not all(np.isfinite(a).all() for a in arrays.values()) or (arrays["obs_denom"] <= 0).any():
    raise ValueError("non-finite weights or non-positive normalizer scale")
  buffer = io.BytesIO()
  np.savez(buffer, **arrays)  # uncompressed: readable by the NumPy 1.17 in ROS Foxy
  blob = buffer.getvalue()
  (out / "policy.npz").write_bytes(blob)
  meta = {
    "format": FORMAT,
    "num_layers": len(weights),
    "layer_sizes": [int(arrays["w0"].shape[1])] + [int(arrays[f"w{i}"].shape[0]) for i in range(len(weights))],
    "activation": activation,
    "source": source,
    "policy_sha256": hashlib.sha256(blob).hexdigest(),
    "provenance": provenance or {},
    "spec": spec.as_dict(),
  }
  (out / "policy.json").write_text(json.dumps(meta, indent=1) + "\n")
  return meta


def write_zero_bundle(out_dir, hidden=(32,)) -> dict:
  """A policy that always outputs zero actions (holds the default pose). Tests only."""
  sizes = [spec.OBS_DIM, *hidden, spec.NUM_JOINTS]
  weights = [np.zeros((sizes[i + 1], sizes[i])) for i in range(len(sizes) - 1)]
  biases = [np.zeros(sizes[i + 1]) for i in range(len(sizes) - 1)]
  return write_bundle(out_dir, np.zeros(spec.OBS_DIM), np.ones(spec.OBS_DIM), weights, biases,
                      source="zero-action test policy (not a walking policy)")
