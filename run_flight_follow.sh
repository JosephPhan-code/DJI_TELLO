#!/usr/bin/env bash
# Supervised Leader-Follower Visual Servoing Launcher (DJI Tello + Pi 5 + Hailo-8)
# Mouse-Only Control Panel UI (1240x720) — Right-Click anywhere = INSTANT HOVER!
#
# Double-click (no arguments):
#   Launches ARMED Stage 1 (`--arm-flight --stage 1`, starts safely in DISARMED_GROUND;
#   motors NEVER spin until you click [TAKEOFF] with the mouse! You can unlock S2/S3
#   directly via the mouse buttons [S1:YAW] / [S2:Y+A] / [S3:3D]).
#
# Dry-Run (no motors):
#   ./run_flight_dryrun.sh   (or ./run_flight_follow.sh --dry-run)

set -u

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR" || exit 1

if [ -x "$SCRIPT_DIR/venv/bin/python" ]; then
    PYTHON="$SCRIPT_DIR/venv/bin/python"
else
    PYTHON="$(command -v python3)"
fi

export PYTHONUNBUFFERED=1

if [ -z "${DISPLAY:-}" ] && [ -S /tmp/.X11-unix/X0 ]; then
    export DISPLAY=":0"
fi

if [ $# -eq 0 ]; then
    ARGS=(--source tello --hef "$SCRIPT_DIR/models/best.hef" --arm-flight --stage 1)
else
    ARGS=("$@")
    # Ensure --hef defaults to local best.hef when omitted
    if [[ " ${ARGS[*]} " != *" --hef "* ]]; then
        ARGS+=(--hef "$SCRIPT_DIR/models/best.hef")
    fi
fi

MODE_BANNER="STAGE 0 DRY-RUN (NO MOTORS)"
if [[ " ${ARGS[*]} " == *" --arm-flight "* ]]; then
    MODE_BANNER="!!! ARMED REAL FLIGHT MODE — PROP GUARDS REQUIRED !!!"
fi

echo "=================================================================="
echo " DJI Tello Supervised Follow — Mouse Control Panel"
echo " Mode   : $MODE_BANNER"
echo " Python : $PYTHON"
echo " Args   : ${ARGS[*]}"
echo " Logs   : $SCRIPT_DIR/logs/latest/"
echo "=================================================================="

if [[ " ${ARGS[*]} " != *" --source replay "* ]] && [[ " ${ARGS[*]} " != *" --source synthetic "* ]]; then
    CUR_WIFI="$(nmcli -t -f ACTIVE,SSID dev wifi 2>/dev/null | grep '^yes:' | head -n 1 | cut -d: -f2- || true)"
    echo "Wi-Fi hien tai: ${CUR_WIFI:-unknown}"
    if ! ping -c 1 -W 1 192.168.10.1 >/dev/null 2>&1; then
        echo "[CANH BAO] Khong ping duoc DJI Tello (192.168.10.1)!"
        echo "           Hay ket noi Wi-Fi Pi 5 vao mang TELLO-XXXXXX truoc khi chay."
    else
        echo "[OK] Da thay DJI Tello tai 192.168.10.1"
    fi
fi

echo "Dieu khien bang CHUOT ben phai cua so (Chuot phai bat ky dau = HOVER tuc thi!)."
"$PYTHON" "$SCRIPT_DIR/scripts/run_flight_follow.py" --config "$SCRIPT_DIR/configs/flight_follow_indoor.yaml" "${ARGS[@]}"
status=$?

echo ""
echo "Chuong trinh da ket thuc an toan (ma thoat: $status)."
echo "Xem log tai: $SCRIPT_DIR/logs/latest/"

if [ -t 0 ]; then
    read -t 6 -r -p "Tu dong dong sau 6 giay..." || true
fi
exit "$status"
