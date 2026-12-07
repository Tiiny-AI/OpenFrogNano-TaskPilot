#!/usr/bin/env bash
set -euo pipefail
# Use the largest descriptor limit allowed by the launching process.
ulimit -S -n "$(ulimit -H -n)"
taskpilot_repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
TASKPILOT_SOURCE=${TASKPILOT_SOURCE:-"$taskpilot_repo"}
if [[ -z ${HERMES_REPO:-} && -f "$taskpilot_repo/../OpenFrogNano-Hermes/trajectory_server.py" ]]; then
    HERMES_REPO="$taskpilot_repo/../OpenFrogNano-Hermes"
fi
: "${HERMES_HOME:?Set an isolated HERMES_HOME containing the trusted config.yaml}"
[[ -f "$TASKPILOT_SOURCE/taskpilot/adapters/hermes_server.py" ]]
if [[ -n ${HERMES_REPO:-} ]]; then
    [[ -f "$HERMES_REPO/trajectory_server.py" ]] || { echo "Missing $HERMES_REPO/trajectory_server.py" >&2; exit 2; }
    export PYTHONPATH="$HERMES_REPO${PYTHONPATH:+:$PYTHONPATH}"
fi
export HERMES_HOME
export TERMINAL_LIFETIME_SECONDS=7200
export PYTHONPATH="$TASKPILOT_SOURCE${PYTHONPATH:+:$PYTHONPATH}"
exec python3 -u -m taskpilot.adapters.hermes_server "$@"
