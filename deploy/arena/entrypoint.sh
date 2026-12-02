#!/usr/bin/env bash
# Single entrypoint: start the controller node. No setup, no downloads.
set -eo pipefail
source /opt/ros/foxy/setup.bash
source /submission/install/setup.bash
cd /submission
exec python3 -m controller.node
