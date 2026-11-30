#!/usr/bin/env bash
# Record a Phase-3 Golden Dataset (video.mp4 + raw Hailo-8 detections + Tello telemetry)
# directly from live DJI Tello while displaying live HDMI video.
#
# Double-click on Pi 5 Desktop or run:
#   ./run_record_golden.sh [optional_tag]

set -u
SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR" || exit 1

TAG="${1:-tello_live}"
exec "$SCRIPT_DIR/run_tello_tracker.sh" \
    --source tello \
    --hef "$SCRIPT_DIR/models/best.hef" \
    --tracker ocsort \
    --show \
    --record-golden \
    --golden-tag "$TAG"
