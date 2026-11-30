#!/usr/bin/env bash
# Stage 0 Dry-Run Launcher (NO motor commands transmitted — safe bench test)
set -u
SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "$SCRIPT_DIR/run_flight_follow.sh" --source tello --hef "$SCRIPT_DIR/models/best.hef" --stage 1 --dry-run "$@"
