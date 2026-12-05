#!/usr/bin/env bash
set -euo pipefail
# Use the largest descriptor limit allowed by the launching process.
ulimit -S -n "$(ulimit -H -n)"
taskpilot_repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
TASKPILOT_SOURCE=${TASKPILOT_SOURCE:-"$taskpilot_repo/src"}
HERMES_REPO=${HERMES_REPO:-${HERMES_REPO:-./hermes-agent}}
: "${HERMES_HOME:?Set an isolated HERMES_HOME containing the trusted config.yaml}"
[[ -f "$TASKPILOT_SOURCE/taskpilot/adapters/hermes_server.py" ]]
[[ -f "$HERMES_REPO/trajectory_server.py" ]]
export HERMES_HOME
export TERMINAL_LIFETIME_SECONDS=7200
export PYTHONPATH="$TASKPILOT_SOURCE:$HERMES_REPO${PYTHONPATH:+:$PYTHONPATH}"
exec python3 -u -m taskpilot.adapters.hermes_server "$@"
