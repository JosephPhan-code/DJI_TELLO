#!/usr/bin/env bash
# Launcher for DJI Tello (TLW004) + Raspberry Pi 5 + AI HAT+ 26T (Hailo-8)
# Simulation-only tracking & state estimation (NO physical flight actuation).
#
# Double-click (no arguments):
#   Automatically runs live DJI Tello mode with models/best.hef + OC-SORT + HUD window
#   and keeps the terminal open when finished so you can read all logs/errors.
#
# Custom CLI examples:
#   ./run_tello_tracker.sh --source synthetic --frames 120 --show
#   ./run_tello_tracker.sh --source replay --video data/golden.mp4 --hef models/best.hef --show
#   ./run_tello_tracker.sh --source tello --hef models/best.hef --tracker ocsort --headless

set -u

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR" || exit 1

if [ -x "$SCRIPT_DIR/venv/bin/python" ]; then
    PYTHON="$SCRIPT_DIR/venv/bin/python"
else
    PYTHON="$(command -v python3)"
fi

export PYTHONUNBUFFERED=1

# Ensure HDMI/Desktop display is picked up when X11 session :0 is active
if [ -z "${DISPLAY:-}" ] && [ -S /tmp/.X11-unix/X0 ]; then
    export DISPLAY=":0"
fi

# If double-clicked with no arguments, default to live Tello + best.hef + HUD preview
if [ $# -eq 0 ]; then
    ARGS=(--source tello --hef "$SCRIPT_DIR/models/best.hef" --tracker ocsort --show)
else
    ARGS=("$@")
fi

echo "=================================================================="
echo " DJI Tello + Pi 5 + Hailo-8 (26T) Drone Tracker (SIMULATION-ONLY)"
echo " Python : $PYTHON"
echo " Args   : ${ARGS[*]}"
echo " Logs   : $SCRIPT_DIR/logs/latest/"
echo "=================================================================="

# Quick pre-flight network hint when running live --source tello
if [[ " ${ARGS[*]} " == *" --source tello "* ]]; then
    CUR_WIFI="$(nmcli -t -f ACTIVE,SSID dev wifi 2>/dev/null | grep '^yes:' | head -n 1 | cut -d: -f2- || true)"
    echo "Wi-Fi hien tai: ${CUR_WIFI:-unknown}"
    if ! ping -c 1 -W 1 192.168.10.1 >/dev/null 2>&1; then
        echo "[CANH BAO] Khong ping duoc DJI Tello (192.168.10.1)!"
        echo "           Hay ket noi Wi-Fi Pi 5 vao mang TELLO-XXXXXX truoc khi test."
        echo "           (Chuong trinh van se thu gui 'command'/'streamon' va cho khung hinh...)"
    else
        echo "[OK] Da thay DJI Tello tai 192.168.10.1 — dang khoi dong luong video..."
    fi
fi

echo "Nhan 'q' tren cua so video hoac Ctrl+C trong terminal de dung an toan."
"$PYTHON" "$SCRIPT_DIR/scripts/run_pipeline.py" --config "$SCRIPT_DIR/configs/default_yolo26s_p2.yaml" "${ARGS[@]}"
status=$?

echo ""
echo "Chuong trinh da ket thuc (ma thoat: $status)."
echo "Xem log tai: $SCRIPT_DIR/logs/latest/"

# Keep terminal window open when run interactively / double-clicked on Desktop
if [ -t 0 ]; then
    read -r -p "Nhan Enter de dong..."
fi
exit "$status"
