# Where these files come from

GitHub Actions workflow `arena-sim`, job `sim`, run
<https://github.com/arhaamatiq/rl-d2/actions/runs/46862918574>, on commit
`7fec22ad12976ee1943cbf6213cd972f61ffeb0a` (the commit `runs/hw-01/submission.tar`
was built from). Runner: `ubuntu-24.04-arm`, Linux 7.0.0-1020-azure aarch64,
4 CPUs, Docker 28.0.4.

The job built the image from that commit, ran the builder kit's
`bash sim.sh --seconds 60` five times and `--counterfactuals` once, and uploaded
everything the simulator wrote. Copied here unedited, except that the eleven
`trace.npz` files (47 MB each) were left in the artifact.

The image tested here is a rebuild, not the archive in `runs/hw-01/`: same
commit, same policy hash and same files under `/submission`, different image id
(`image.json` in this folder against `../image.json`).

A second run of the same job, on the later commit `b5d25b2` (controller and
policy unchanged), also completed 5 of 5:
<https://github.com/arhaamatiq/rl-d2/actions/runs/46867906552>. Its outputs are
in that run's artifact and are not copied here. In the same run the
`hosted-archive` job reported that the archive URL in `g1-runner.json` does not
answer yet, which is correct until `submission.tar` is hosted.
