"""Turn a training checkpoint into the deploy bundle the Arena controller loads.

  python -m rl_d2.hw.export --checkpoint runs/<run>/checkpoints/policy_0042.pt \
      --out deploy/arena/bundle [--onnx]

``--onnx`` also writes ``policy.onnx`` (normalizer folded in, input ``obs`` [1, 98],
output ``actions`` [1, 29]) for inspection or other runtimes. The controller itself
runs the NumPy bundle and does not need ONNX.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rl_d2 import policy as policy_io
from rl_d2.hw.bundle import write_bundle


def export(checkpoint: Path, out: Path, onnx: bool = False, provenance: dict | None = None) -> dict:
  p = policy_io.load(checkpoint)
  prov = dict(provenance or {})
  run_json = checkpoint.resolve().parents[1] / "run.json"
  if run_json.exists():
    run = json.loads(run_json.read_text())
    prov.update({k: run.get(k) for k in ("recipe", "seed", "commit", "gpu", "host", "options", "overrides")})
  index = checkpoint.resolve().parents[1] / "checkpoints.jsonl"
  if index.exists():
    for line in index.read_text().splitlines():
      row = json.loads(line)
      if row["path"].endswith(checkpoint.name):
        prov["checkpoint"] = row
  meta = write_bundle(out, p.obs_mean, p.obs_denom, p.weights, p.biases, activation=p.activation,
                      source=str(checkpoint), provenance=prov)
  if onnx:
    import torch

    class Net(torch.nn.Module):
      def __init__(self):
        super().__init__()
        self.inner = p.to_torch("cpu")

      def forward(self, obs):
        x = (obs - self.inner.mean) / self.inner.denom
        n = len(self.inner.ws)
        for i, (w, b) in enumerate(zip(self.inner.ws, self.inner.bs, strict=True)):
          x = torch.addmm(b, x, w.T)
          if i < n - 1:
            x = self.inner.act(x)
        return x

    torch.onnx.export(Net(), torch.zeros(1, p.obs_dim), str(Path(out) / "policy.onnx"),
                      input_names=["obs"], output_names=["actions"], opset_version=17, dynamo=False)
  return meta


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--checkpoint", type=Path, required=True)
  ap.add_argument("--out", type=Path, required=True)
  ap.add_argument("--onnx", action="store_true")
  args = ap.parse_args()
  meta = export(args.checkpoint, args.out, onnx=args.onnx)
  print(json.dumps({k: meta[k] for k in ("format", "layer_sizes", "policy_sha256", "source")}, indent=1))


if __name__ == "__main__":
  main()
