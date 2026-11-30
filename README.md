# DJI Tello Autonomous Visual Tracking & Supervised 3-DOF Visual Servoing

> **Real-Time Edge Computer Vision & Human-in-the-Loop Leader-Follower System**  
> **Hardware:** DJI/Ryze Tello (`TLW004`, SDK 1.3) · Raspberry Pi 5 (`BCM2712`, Debian 13) · Raspberry Pi AI HAT+ 26T (`Hailo-8`, PCIe Gen 3 x1)

[![Tests](https://img.shields.io/badge/pytest-42%2F42%20PASS-brightgreen)](#kiểm-thử--xác-minh)
[![Safety Audit](https://img.shields.io/badge/Phase--6%20Safety-10%2F10%20PASS-brightgreen)](#an-toàn--vận-hành-bay-thật)
[![Detector](https://img.shields.io/badge/Detector-YOLO26s--P2%20(Hailo--8)-blue)](#kiến-trúc-hệ-thống)
[![Tracker](https://img.shields.io/badge/Tracker-OC--SORT%20%2B%20IMU%20Yaw-blue)](#kiến-trúc-hệ-thống)
[![Blackbox](https://img.shields.io/badge/Video%20Blackbox-Zero--Reencode%20MKV-orange)](#flight-blackbox--pre-flight-validation)

Hệ thống thị giác máy tính thời gian thực và bám mục tiêu 3-DOF có giám sát (**Drone-to-Drone Tracking & Stand-Off Visual Servoing**), chạy hoàn toàn biên (on-edge) trên **Raspberry Pi 5 + Hailo-8 26 TOPS**, điều khiển trực tiếp **DJI Tello (`TLW004`)** với độ trễ thấp, kiến trúc an toàn đa lớp và ghi hình **Flight Blackbox Zero-Reencode (`.mkv`)** để kiểm chứng offline trước mỗi lần bay thật.

---

## Demo Bay Thật (Logged HUD Telemetry — `v2.1`)

[![Live Flight HUD Demo — Click để tải/xem Full 1240×720 H.264 MP4](assets/demos/demo_v21_hud.gif)](assets/demos/flight_20261130_215343_hud.mp4)

- **Xem trực tiếp ở trên (GIF động 7,5 s — tự phát ngay trên GitHub):** Chuyến bay thật `215343` ở Stage 3 `AUTO_FOLLOW` (`t = 87.5–95.0 s`), hiển thị bám mục tiêu thật + kích hoạt phanh giữ khoảng cách `PROXIMITY STAND-OFF BRAKE`, 4 thanh RC chạy trực tiếp và `main_preproc = 0.003 ms`.
- **Video đầy đủ toàn chuyến bay (`1240×720 @ 30 fps` H.264, `5.745` frame, `192 s`, `25.39 MB`):** [`assets/demos/flight_20261130_215343_hud.mp4`](assets/demos/flight_20261130_215343_hud.mp4) *(click ảnh động bên trên hoặc bấm vào link rồi chọn **View raw** để xem/tải MP4 gốc)*
- **Ảnh chụp tĩnh độ phân giải đầy đủ `1240×720`:** [`assets/demos/flight_20261130_215343_preview.png`](assets/demos/flight_20261130_215343_preview.png)
- Video được render offline từ luồng **`raw.mkv` (Zero-Reencode)** + **`frames.jsonl`** bằng [`scripts/render_flight_video.py`](scripts/render_flight_video.py) (`0%` tải CPU lúc bay thật).

---

## Kiến trúc hệ thống

```mermaid
flowchart LR
    subgraph TELLO["DJI Tello (TLW004 · SDK 1.3)"]
        CAM["Camera 960×720@30fps\nH.264 Annex-B (UDP 11111)"]
        TEL["State Telemetry 10 Hz\n(UDP 8890)"]
        FC["Flight Controller\n(UDP 8889: rc lr fb ud yaw)"]
    end

    subgraph RX["Luồng GStreamer (Core riêng)"]
        PARSE["h264parse ! tee"]
        MKV["queue leaky=downstream\nmatroskamux → raw.mkv\n(Zero-Reencode, 0 ms E2E)"]
        DEC["avdec_h264 + RGB\n+ 4-slot Pre-Letterbox\n(1.62 ms)"]
    end

    subgraph MAIN["Luồng AI & Điều khiển chính (Pi 5 + Hailo-8)"]
        BUF["LatestFrameBuffer\n(Overwrite stale)"]
        NPU["Hailo-8 YOLO26s-P2\nDouble-Buffer Pool=2\nNative UINT16 Zero-Dequant"]
        TRK["OC-SORT + Dynamic-dt 8D KF\nB-IoU + IMU Δyaw Shift"]
        EST["One-Euro Filter\n+ Hysteresis FSM\n(LOCKED/COAST/OCCL/LOST)"]
        SAF["SafetySupervisor\n(Stale/Temp/Bat/Throttle)"]
        CTRL["VisualServoingController\n(S1:YAW · S2:Y+A · S3:3-DOF\nGeofence 40–220 cm + Brake)"]
    end

    subgraph ASYNC["Luồng nền bất đồng bộ"]
        TX["_rc_loop Event-Driven\n(≤25 Hz, Instant Brake Edge)"]
        HUD["1240×720 Mouse HUD\n(Right-Click = Instant HOVER)"]
        LOG["Async Blackbox Writer\nframes/detections/telemetry.jsonl"]
    end

    CAM --> PARSE
    PARSE --> MKV
    PARSE --> DEC --> BUF --> NPU --> TRK --> EST --> SAF --> CTRL
    TEL --> TRK
    TEL --> SAF
    TEL --> CTRL
    CTRL --> TX --> FC
    CTRL --> HUD
    CTRL --> LOG
```

### Tóm tắt 7 Module & Công nghệ lõi
| Module | Thành phần | Thiết kế kỹ thuật chính |
|---|---|---|
| **M1 — Receiver** | `src/tello_tracker/receiver/` | GStreamer `udpsrc ! h264parse ! tee` (live `appsink` + Zero-Reencode `raw.mkv`), PyAV fallback, `TelemetryRingBuffer`, `LatestFrameBuffer` |
| **M2 — Preprocess** | `src/tello_tracker/preprocess/` | `LetterboxPreprocessor` UINT8 RGB (`640×640`), ring-buffer 4 slot chạy trực tiếp trên luồng GStreamer (`INTER_LINEAR`, `0.003 ms` trên vòng chính) |
| **M3 — Detector** | `src/tello_tracker/detector/` | Custom `YOLO26s-P2` (4 đầu P2–P5) trên Hailo-8, Native `UINT16` Zero-Dequant decoder, **Double-Buffered `pool=2`**, hỗ trợ `batch_size=2` offline |
| **M4 — Tracker** | `src/tello_tracker/tracker/` | **OC-SORT** (OCM + OCR + ORU + BYTE Stage-2 blur rescue), Dynamic-`dt` 8D KF, Buffered-IoU (`+40%`), bù xoay ngang bằng **IMU `Δyaw`** (`0 ms` CPU) |
| **M5 — Estimation** | `src/tello_tracker/estimation/` | **One-Euro Filter** (`pos 1.6 Hz`, `size 1.2 Hz`), máy trạng thái có trễ, ước lượng cự ly đơn mắt, Zombie Primary Track Handover |
| **M6 — Safety** | `src/tello_tracker/safety/` | `SafetySupervisor` (`NOMINAL → DEGRADED → SAFE_HALT`): stale frame, mất link, nhiệt Tello/Pi 5, `vcgencmd get_throttled`, NaN/jump guard |
| **M7 — Control & HUD** | `src/tello_tracker/control/`, `sim/` | `VisualServoingController` 3 tầng mở khóa trục (`S1/S2/S3`), Schmitt Hysteresis deadzone, continuous deadband compensation, `1240×720` Mouse HUD |

---

## Kết quả đo thực tế trên phần cứng (Pi 5 + Hailo-8 + Tello)

### Hiệu năng Pipeline & Blackbox (`v1.0.0` vs `v2.1` — bay thật 30/11)
| Chỉ số đo thực tế | `v1.0.0` (`201712`) | `v2.1` (`215343`) | Ghi chú |
|---|---:|---:|---|
| **`preprocess` trên vòng chính** | `3.12 ms` | **`0.003 ms`** (`P95 = 0.004 ms`) | Offload sang luồng GStreamer (`rx_letterbox = 1.62 ms`) |
| **Tốc độ xử lý live (`effective_fps`)** | `26.10 FPS` | **`27.06 FPS`** | Chạm trần phần cứng `27.91 FPS` của `best.hef` (5 contexts) |
| **Tỷ lệ rớt frame (`app_drops`)** | `13.0%` | **`9.43%`** | Giảm **27,5%** số frame bị rớt |
| **Nhịp bị nhảy cóc (`dt > 50 ms`)** | `16.7%` | **`10.9%`** | Giảm **35%** độ hẫng chu kỳ điều khiển |
| **Offline NPU Replay (`batch=2`)** | — | **`37.51 FPS`** (`26.66 ms/f`) | Dùng cho `scripts/validate_replay.py --use-npu --batch-size 2` |
| **Flight Blackbox `raw.mkv`** | Không có | **`53.09 MB` (`5.745` frame)** | Zero-reencode Matroska, đọc lại 100%, Pi 5 max **`56.0°C`** (`0x0`) |
| **Độ bám Stage 3 (`215343`, `78.3 s` AUTO)** | `|ex| 0.081`, `|ey| 0.101` | **`|ex| 0.079`, `|ey| 0.092`, `|ed| 0.061`** | Tello `54–80°C`, `fb_blocked = 1.3%`, `0` throttle |

> **Trần phần cứng NPU đã đo (`hailortcli run`):** `models/best.hef` (5 contexts) có `HW Latency = 30.77 ms` và trần `hw_only` `batch=1` = **`27.91 FPS` (`35.83 ms/frame`)**. Để đạt trọn `30.0 FPS` (`0% app_drops`, `E2E < 25 ms`), xem hướng dẫn biên dịch lại `.hef` giảm xuống 1–2 contexts tại [`docs/HAILO_DFC_LATENCY_OPTIMIZATION.md`](docs/HAILO_DFC_LATENCY_OPTIMIZATION.md).

---

## Cấu trúc dự án

```text
DJI_TELLO/
├── assets/demos/                           # Video demo H.264 có HUD logging & ảnh xem trước
├── configs/
│   ├── flight_follow_indoor.yaml           # Cấu hình bay bám 3-DOF trong nhà (mặc định cho run_flight_follow)
│   └── default_yolo26s_p2.yaml             # Cấu hình nghiên cứu & mô phỏng (allow_flight_commands=false)
├── docs/
│   ├── ISSUES_BACKLOG.md                   # Danh sách Issue v2.x (ISS-001 → ISS-007)
│   └── HAILO_DFC_LATENCY_OPTIMIZATION.md   # Hướng dẫn tối ưu Hailo-8 DFC (5 contexts → 1–2 contexts)
├── scripts/
│   ├── run_flight_follow.py                # CLI chính điều khiển bay có giám sát + HUD chuột + Blackbox
│   ├── run_pipeline.py                     # CLI chạy thụ động / ghi Golden Dataset / mô phỏng (SIM-ONLY)
│   ├── validate_replay.py                  # Kiểm chứng hồi quy KPI offline trước khi bay thật (cached & NPU batch=2)
│   ├── render_flight_video.py              # Render offline video 1240×720 H.264 có đầy đủ HUD & telemetry
│   ├── benchmark_trackers.py               # Benchmark công bằng ByteTrack / OC-SORT / BoT-SORT × CMC ON/OFF
│   ├── run_phase5_simulation.py            # Mô phỏng vòng kín 5 kịch bản (Phase 5)
│   ├── run_phase6_safety_validation.py     # Kiểm chứng 10 kịch bản tiêm lỗi an toàn (Phase 6)
│   └── inspect_hef.py                      # Kiểm tra PCIe Gen 3, Hailo-8 tensor & nhiệt độ Pi 5
├── spec/
│   ├── DJI_TELLO_TECHNICAL_SPECIFICATION.pdf  # Báo cáo đặc tả kỹ thuật LaTeX hoàn chỉnh (56 trang)
│   └── DJI_TELLO_TECHNICAL_SPECIFICATION.tex  # Mã nguồn LaTeX (9 chương + 8 hình TikZ/pgfplots + 18 trích dẫn)
├── src/tello_tracker/                      # Thư viện lõi 7 module + điều khiển bay + logger
├── tests/                                  # 42 unit tests & safety invariants (pytest)
├── run_flight_follow.sh                    # Khởi chạy nhanh ARMED Stage 1 trên Pi 5 (cần vòng bảo vệ cánh!)
├── run_flight_dryrun.sh                    # Khởi chạy nhanh Stage 0 Dry-Run (KHÔNG quay cánh)
├── run_tello_tracker.sh                    # Chạy thu thụ động + mô phỏng (không gửi lệnh bay)
├── run_record_golden.sh                    # Ghi Golden Dataset chuẩn cho Phase 3
└── run_benchmark.sh                        # Chạy benchmark 6 cấu hình tracker/CMC
```

---

## Cài đặt & Kiểm thử

### 1. Môi trường Desktop (Windows / Linux — phát triển & kiểm thử offline)
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux: source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
python scripts/run_phase6_safety_validation.py
```

### 2. Triển khai trên Raspberry Pi 5 + AI HAT+ 26T (Debian 13 Trixie)
```bash
# Cài GStreamer (bao gồm avdec_h264 & matroskamux) và ffmpeg
sudo apt update && sudo apt install -y \
  python3-gi gir1.2-gstreamer-1.0 gstreamer1.0-libav \
  gstreamer1.0-plugins-good gstreamer1.0-plugins-bad ffmpeg

# Tạo venv kế thừa gói hệ thống (hailo_platform, PyGObject, NumPy 2.x của Debian 13)
python3 -m venv --system-site-packages venv
source venv/bin/activate
pip install --no-deps -e .
pip install scipy pyyaml pytest

# Tắt Wi-Fi Power Save cho mạng Tello AP (giảm jitter UDP 11111)
sudo nmcli connection modify "<TELLO_PROFILE>" wifi.powersave 2
sudo systemctl restart NetworkManager

# Kiểm tra phần cứng & tensor của file models/best.hef
python scripts/inspect_hef.py --hef models/best.hef
pytest -q
```

---

## An toàn & Vận hành bay thật

> **CẢNH BÁO AN TOÀN:** Luôn lắp **vòng bảo vệ cánh (prop guards)** khi bay trong nhà, kiểm tra pin Tello `> 30%`, giữ tay trên chuột để bấm **Chuột phải = HOVER tức thì** bất cứ lúc nào.

### Cơ chế khóa kép & các kịch bản khởi chạy
- `run_pipeline.py` & `SafeTelloSession` **chặn cứng** mọi lệnh bay (`allow_flight_commands: false`).
- `run_flight_follow.py` yêu cầu **cả 2 điều kiện** (`flight.enabled: true` trong YAML **VÀ** cờ `--arm-flight`) mới phát lệnh điều khiển thật; **không bao giờ tự động `takeoff`**.

```bash
# 1. Stage 0 — Dry-Run an toàn (KHÔNG quay cánh, kiểm tra camera, telemetry & nút chuột):
./run_flight_dryrun.sh

# 2. Rehearsal offline trên video đã quay (KHÔNG cần Tello):
./run_flight_follow.sh --source replay --video logs/latest/raw.mkv --stage 3

# 3. Bay thật có giám sát — khởi tạo mặc định ARMED Stage 1 (YAW_ONLY, bắt đầu ở DISARMED_GROUND):
./run_flight_follow.sh

# 4. Hoặc chỉ định rõ Stage khởi đầu (1=YAW, 2=YAW+ALT trong khung 40–220 cm, 3=3-DOF):
./run_flight_follow.sh --arm-flight --stage 1
```

### Bảng điều khiển Chuột (`1240×720`) & Phím tắt song song
| Thao tác | Phím tắt | Hành vi an toàn |
|---|---|---|
| **Chuột phải bất kỳ đâu** / `[HOVER / STOP]` | `SPACE` | Cắt bám tự động ngay lập tức, gửi `rc 0 0 0 0` (0 slew lag) |
| `[TAKEOFF]` / `[LAND]` | `T` / `L` | Cất cánh treo giữ chỗ / hạ cánh có kiểm soát |
| `[AUTO FOLLOW]` | `F` | Bật/tắt bám tự động (chỉ bật khi `NOMINAL + LOCKED`) |
| `[S1:YAW]` · `[S2:Y+A]` · `[S3:3D]` | `1` / `2` / `3` | Mở khóa trục tăng dần (nâng stage lúc đang `AUTO` tự rớt về `HOVER` xác nhận); khung độ cao an toàn **`40–220 cm`** |
| `[SET DIST]` | `C` | Chốt đường chéo hộp hiện tại làm cự ly giữ khoảng cách `d_target` (tự đặt `d_brake`) |
| **Cụm lái tay Deadman** (`UP/DOWN/FWD/BACK/...`) | — | Giữ chuột trái = cướp quyền `AUTO` bay chậm; nhả chuột hoặc di chuột ra ngoài nút = về `0` ngay |
| `[E-STOP (2x)]` | `X` | Nháy đúp trong `2.0 s` để ngắt động cơ khẩn cấp (`emergency`) |
| `[QUIT]` | `Q` | Dừng sạch, gửi `EOS` đóng `raw.mkv`, hạ cánh nếu đang bay và ghi `summary.json` |

---

## Flight Blackbox & Pre-Flight Validation

Mỗi chuyến bay với `./run_flight_follow.sh` (hiển thị nhãn đỏ **`REC MKV`** trên HUD; có thể tắt bằng `--no-record-video`) tự động lưu bộ dữ liệu đồng bộ vào `logs/session_YYYYMMDD_HHMMSS_.../`:
- `raw.mkv` — luồng H.264 gốc không nén lại từ Tello (`0 ms` ảnh hưởng E2E, chống hỏng file kể cả khi mất điện).
- `detections.jsonl` & `telemetry.jsonl` — raw detections Hailo-8 và telemetry UDP 8890 khớp theo `frame_id`.
- `frames.jsonl`, `flight_events.jsonl`, `session.log`, `summary.json` — log chi tiết từng frame và tổng hợp KPI.

```bash
# Kiểm chứng hồi quy KPI offline trước khi bay thật (nhanh < 2s bằng cached detections):
python scripts/validate_replay.py --session logs/latest

# Hoặc chạy lại full Hailo-8 NPU trên raw.mkv ở chế độ batch=2 (~37.5 FPS trên Pi 5):
python scripts/validate_replay.py --session logs/latest --use-npu --hef models/best.hef --batch-size 2

# Xuất video 1240×720 H.264 có đầy đủ HUD, thanh RC và độ trễ từng chặng sau khi hạ cánh:
python scripts/render_flight_video.py --session logs/latest --crf 25
```

---

## Tài liệu kỹ thuật & Lộ trình phát triển

- **Báo cáo Đặc tả Kỹ thuật (56 trang, LaTeX/PDF):** [`spec/DJI_TELLO_TECHNICAL_SPECIFICATION.pdf`](spec/DJI_TELLO_TECHNICAL_SPECIFICATION.pdf)
- **Danh sách Issue & Lộ trình `v2.x` (`ISS-001` → `ISS-007`):** [`docs/ISSUES_BACKLOG.md`](docs/ISSUES_BACKLOG.md) *(chống lắc RC `anti-reversal` & trục `fb` log-depth, bám mục tiêu bay nhanh DIoU/NSA-KF/KLT, hỗ trợ đa mục tiêu 2+ drone Click-to-Lock/ReID, đo mAP tuyệt đối & fine-tune)*
- **Hướng dẫn tối ưu Hailo-8 DFC:** [`docs/HAILO_DFC_LATENCY_OPTIMIZATION.md`](docs/HAILO_DFC_LATENCY_OPTIMIZATION.md)
