# Where these files come from

GitHub Actions workflow `arena-sim`, job `sim`, run
<https://github.com/arhaamatiq/rl-d2/actions/runs/46996198318>, on commit
`6480e4eeff537e226c264e9659db484f0c8b21d1` (the commit `runs/hw-01/submission.tar`
was built from). Runner: `ubuntu-24.04-arm`, Linux aarch64, 4 CPUs.

The job built the image from that commit, ran the builder kit's
`bash sim.sh --seconds 60` five times and `--counterfactuals` once, and uploaded
everything the simulator wrote. Copied here unedited, except that the
`trace.npz` files (47 MB each) were left in the artifact.

The image tested here is a rebuild, not the archive in `runs/hw-01/`: same
commit, same policy hash and same files under `/submission`, different image id
(`image.json` in this folder against `../image.json`). The archive itself was
run on the build machine (`../sim/`, `../sim-cf/`) and, once hosted, downloaded
and run by the `hosted-archive` job of the same workflow (`../hosted/`).
