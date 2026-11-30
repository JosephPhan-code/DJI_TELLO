# DJI Tello (TLW004) + Raspberry Pi 5 + AI HAT+ 26T (Hailo-8) — Drone-to-Drone Real-Time Visual Tracking

Hệ thống nghiên cứu kiến trúc thị giác máy tính thời gian thực 7 module dành cho:
- **Drone:** DJI/Ryze Tello phiên bản thường (`TLW004`, **SDK 1.3**, luồng thô H.264 Annex-B `960×720@30fps` qua `UDP 11111` + telemetry `10 Hz` qua `UDP 8890`).
- **Phần cứng xử lý:** Raspberry Pi 5 (`BCM2712`) + **AI HAT+ 26T (Hailo-8, 26 TOPS)** qua PCIe Gen 3 x1.
- **Mô hình Detection:** **`YOLO26s-P2`** (`.hef` custom có đầu P2/stride-4 cho drone mục tiêu ở xa).
- **Ràng buộc An toàn:** Module 7 chỉ thực hiện **mô phỏng vòng phản hồi ảo (Simulation-in-the-Loop)**; `SafeTelloSession` chặn cứng mọi lệnh bay tự động (`takeoff`, `rc`, `go`, `forward`, ...).

Xem tài liệu nghiên cứu và kế hoạch kỹ thuật đầy đủ tại [`RESEARCH_AND_ENGINEERING_PLAN.md`](RESEARCH_AND_ENGINEERING_PLAN.md).

---

## Cấu trúc 7 Module

```text
e:\DJI_TELLO
├── configs/
│   └── default_yolo26s_p2.yaml      # Cấu hình tập trung (Tello SDK 1.3, YOLO26s-P2, OC-SORT, Sky-Safe CMC, Safety)
├── scripts/
│   ├── inspect_hef.py               # Chạy trên Pi 5: kiểm tra PCIe Gen3, NumPy ABI, vcgencmd & tensor của .hef
│   ├── run_pipeline.py              # CLI chạy synthetic / replay Golden Dataset / live Tello (SIM-ONLY)
│   └── benchmark_trackers.py        # Benchmark so sánh công bằng ByteTrack vs OC-SORT vs BoT-SORT + CMC ablation
├── src/tello_tracker/
│   ├── types.py                     # Hợp đồng dữ liệu bất biến giữa 7 module
│   ├── config.py                    # Nạp YAML + khóa an toàn allow_flight_commands=False
│   ├── timing.py                    # CLOCK_MONOTONIC_RAW, phân vị P50/P95/P99 & RFC 3550 jitter
│   ├── receiver/                    # Module 1: GStreamer Annex-B, PyAV Fallback, SafeTelloSession, LatestFrameBuffer, Replay
│   ├── preprocess/                  # Module 2: Pre-allocated UINT8 RGB INTER_AREA letterbox + CMC grayscale
│   ├── detector/                    # Module 3: Hailo-8 YOLO26s-P2 vectorized raw-prethreshold decoder + Replay Cache
│   ├── tracker/                     # Module 4: Dynamic-dt 8D KF, Buffered-IoU, SkySafeGatedCMC, ByteTrack/OC-SORT/BoT-SORT
│   ├── estimation/                  # Module 5: One-Euro Filter, hysteresis state machine, ước lượng cự ly đơn mắt
│   ├── safety/                      # Module 6: Safety Supervisor (stale frame, mất link, nhiệt độ, throttle, NaN/jump)
│   ├── sim/                         # Module 7: Virtual Drone Feedback Simulator (cô lập mạng) & Optional 10Hz HUD
│   └── pipeline.py                  # Bộ điều phối 7 module
└── tests/                           # Bộ unit test & kiểm chứng an toàn tự động (pytest)
```

---

## Bước 1 — Kiểm tra nhanh offline trên Windows / Desktop

```bash
pip install -e ".[dev]"
pytest -v
python scripts/run_pipeline.py --source synthetic --tracker ocsort --frames 120 --headless
python scripts/benchmark_trackers.py
```

## Bước 2 — Triển khai trên Raspberry Pi 5 + AI HAT+ 26T

1. **Cài gói GStreamer & kiểm tra hệ thống trên Pi 5:**
   ```bash
   sudo apt install -y python3-gi gir1.2-gstreamer-1.0 gstreamer1.0-libav gstreamer1.0-plugins-good
   python3 -m venv --system-site-packages .venv
   source .venv/bin/activate
   pip install "numpy==1.26.4" scipy pyyaml
   pip install -e .
   ```
2. **Đọc cấu trúc tensor thực của file `yolo26s_p2.hef` trên Pi 5:**
   ```bash
   python3 scripts/inspect_hef.py --hef /path/to/yolo26s_p2.hef
   ```
   Cập nhật tên tensor (nếu cần) vào `detector.output_heads` trong `configs/default_yolo26s_p2.yaml`.
3. **Tắt Wi-Fi Power Save cho profile Tello AP trên Pi 5:**
   ```bash
   sudo nmcli connection modify "<TELLO_PROFILE>" wifi.powersave 2
   sudo systemctl restart NetworkManager
   ```
4. **Chạy chế độ thu thụ động + tracking + mô phỏng phản hồi (không bay tự động):**
   ```bash
   ./run_tello_tracker.sh --source tello --hef models/best.hef --tracker ocsort --show --log-tag lan1
   ```
5. **Phase 3 — Ghi Golden Dataset từ Tello thật & Benchmark so sánh 6 cấu hình Tracker/CMC:**
   ```bash
   # Bước A: Ghi đồng bộ video.mp4 + raw Hailo-8 detections + telemetry (hoặc nhấp đúp run_record_golden.sh)
   ./run_record_golden.sh test_bay_1

   # Bước B: Chạy benchmark công bằng 6 cấu hình ByteTrack / OC-SORT / BoT-SORT + CMC ON/OFF (hoặc nhấp đúp run_benchmark.sh)
   ./run_benchmark.sh
   ```
   Kết quả benchmark lưu tự động tại `data/latest_golden/benchmark_report.md` và `benchmark_results.json`.

## Log tự động sau mỗi lần test (`logs/`)

Mỗi lần chạy (trừ khi truyền `--no-log`), hệ thống tự động tạo thư mục `logs/session_YYYYMMDD_HHMMSS_<source>_<tracker>/` và cập nhật liên kết nhanh `logs/latest` gồm 3 tệp:
- `session.log`: toàn bộ log khởi động SDK (`command`/`streamon`), nạp Hailo-8, cảnh báo an toàn và bảng thống kê cuối phiên.
- `frames.jsonl`: dữ liệu chi tiết từng frame (độ trễ 10 chặng, detections, tracking ID, trạng thái `LOCKED/COASTING/LOST`, CMC, telemetry Tello `bat/temph/tof/h/pitch/roll/yaw`, nhiệt độ/throttle Pi 5, đầu ra mô phỏng/bay) — ghi bất đồng bộ ở luồng nền nên không làm giật SD card.
- `summary.json`: bản tổng hợp JSON (P50/P95/P99 latency, FPS thực, jitter RFC 3550, tỷ lệ phát hiện, tỷ lệ khóa ID, số lần IDSW, nhiệt độ cực đại Tello/Pi 5).

---

## Bước 3 — Bay bám mục tiêu có giám sát (Giao diện Chuột trên Pi 5)

Module điều khiển bay (`src/tello_tracker/control/`, `receiver/flight_session.py`, `sim/flight_hud.py`) được tách riêng hoàn toàn khỏi code mô phỏng (`run_pipeline.py` / `SafeTelloSession`) và yêu cầu **khóa kép** (`configs/flight_follow_indoor.yaml` + cờ `--arm-flight`).

- **Thao tác chuột trên cửa sổ `1240×720`:**
  - **Chuột phải bất kỳ đâu** (hoặc click **`[HOVER / STOP]`** / phím `SPACE`): cắt bám tự động, treo giữ chỗ (`rc 0 0 0 0`) tức thì.
  - **`[TAKEOFF]`** / **`[AUTO FOLLOW]`** / **`[LAND]`**: thao tác 1 click; **`[SET DIST]`**: chốt khoảng cách đứng chờ theo hộp đang khóa; **`[E-STOP (2x)]`**: nháy đúp trong 2s để tắt động cơ khẩn.
  - **Cụm lái tay Deadman (`UP/DOWN/FWD/BACK/LEFT/RIGHT/CCW/CW`):** giữ chuột trái = bay chậm + cướp quyền `AUTO`; nhả chuột hoặc di chuột ra khỏi nút = về `0` ngay.

```bash
# Stage 0 — Dry-Run mặc định (KHÔNG quay cánh, kiểm tra dấu lệnh & giao diện chuột):
./run_flight_follow.sh

# Rehearsal offline trên Golden Dataset đã ghi:
./run_flight_follow.sh --source replay --video data/latest_golden/video.mp4 --stage 3

# Stage 1 — Bay thật treo + CHỈ xoay Yaw (bắt buộc lắp vòng bảo vệ cánh!):
./run_flight_follow.sh --arm-flight --stage 1

# Stage 2 — Bay thật Yaw + cùng độ cao (trong khung an toàn 60-200 cm):
./run_flight_follow.sh --arm-flight --stage 2

# Stage 3 — Bay thật 3 trục giữ cự ly an toàn + phanh chống tiếp cận:
./run_flight_follow.sh --arm-flight --stage 3
```


