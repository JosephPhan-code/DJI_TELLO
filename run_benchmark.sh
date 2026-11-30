#!/usr/bin/env bash
# Run Phase-3 Fair Tracker & CMC Ablation Benchmark on the latest recorded Golden Dataset.
#
# Double-click on Pi 5 Desktop or run:
#   ./run_benchmark.sh [optional_path_to_golden_dir]

set -u
SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR" || exit 1

if [ -x "$SCRIPT_DIR/venv/bin/python" ]; then
    PYTHON="$SCRIPT_DIR/venv/bin/python"
else
    PYTHON="$(command -v python3)"
fi

GOLDEN_DIR="${1:-$SCRIPT_DIR/data/latest_golden}"

echo "=================================================================="
echo " Phase-3 Fair Tracker & CMC Ablation Benchmark (Pi 5)"
echo " Golden Dataset: $GOLDEN_DIR"
echo "=================================================================="

if [ -d "$GOLDEN_DIR" ] && [ -f "$GOLDEN_DIR/video.mp4" ] && [ -f "$GOLDEN_DIR/detections.jsonl" ]; then
    "$PYTHON" "$SCRIPT_DIR/scripts/benchmark_trackers.py" --golden "$GOLDEN_DIR"
else
    echo "[CANH BAO] Chua tim thay Golden Dataset tai: $GOLDEN_DIR"
    echo "           Hay chay ./run_record_golden.sh truoc de ghi 1 doan video Tello that."
    echo "           Dang chay che do synthetic de kiem tra nhanh..."
    "$PYTHON" "$SCRIPT_DIR/scripts/benchmark_trackers.py"
fi
status=$?

echo ""
if [ -t 0 ]; then
    read -r -p "Nhan Enter de dong..."
fi
exit "$status"
