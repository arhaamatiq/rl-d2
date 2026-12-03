# Where these files come from

GitHub Actions workflow `arena-sim`, job `hosted-archive`, run
<https://github.com/arhaamatiq/rl-d2/actions/runs/47004126962>, on commit
`a969e8ac21dfa2a2a4d2a0284dc271211781e55f`. Runner: `ubuntu-24.04-arm`,
Linux aarch64, 4 CPUs.

The job read `runs/hw-01/g1-runner.json`, downloaded
<https://github.com/arhaamatiq/rl-d2/releases/download/hw-01/submission.tar>,
checked that its sha256 is the one the manifest names
(`b2359a98a04cd369bdf116585a9794e45553b41d3eba500155201fb533742a8b`, also the
hash in `../image.json` and in `sim/commands.txt` here), and ran the builder
kit's `bash sim.sh --seconds 60` on it five times. These are the bytes Arena
will download. Outputs copied here unedited; the traces were not uploaded.
