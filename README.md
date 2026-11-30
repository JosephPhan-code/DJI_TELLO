# DJI Tello Autonomous Tracking & 3-DOF Visual Servoing

Real-time Drone-to-Drone tracking & supervised follow on **DJI Tello (`TLW004`) + Raspberry Pi 5 + Hailo-8 (26T)**.

[![Tests](https://img.shields.io/badge/pytest-49%2F49%20PASS-brightgreen)](#chạy-nhanh)
[![Safety](https://img.shields.io/badge/Safety%20Audit-10%2F10%20PASS-brightgreen)](#điều-khiển--an-toàn)
[![Model](https://img.shields.io/badge/Model-YOLO26s--P2%20(Hailo--8)-blue)](#thông-số-thực-tế)
[![Tracker](https://img.shields.io/badge/Tracker-OC--SORT%20%2B%20DIoU%2FKLT%2FHSV-blue)](#kiến-trúc)

---

## Demo bay thật (`v2.1` — Logged HUD)

[![Live Flight HUD Demo](assets/demos/demo_v21_hud.gif)](assets/demos/flight_20261130_215343_hud.mp4)

> Click ảnh động để mở/tải **Full Video `1240×720 @ 30fps` H.264 (`25.39 MB`)**: [`flight_20261130_215343_hud.mp4`](assets/demos/flight_20261130_215343_hud.mp4) · [Ảnh tĩnh HD](assets/demos/flight_20261130_215343_preview.png)

---

## Kiến trúc (`v2.2`)

```mermaid
flowchart LR
    CAM["Tello UDP 11111\n960×720@30fps H.264"] --> TEE["GStreamer tee"]
    TEE --> MKV["raw.mkv\n(Zero-Reencode)"]
    TEE --> DEC["Decode + Pre-Letterbox\n(1.6 ms)"]
    DEC --> NPU["Hailo-8 YOLO26s-P2\nDouble-Buffer (27.9 FPS)"]
    NPU --> TRK["OC-SORT + NSA-KF\nDIoU/KLT/HSV + IMU"]
    TRK --> CTRL["Safety + 3-DOF PD\nLog-Depth + Anti-Rev"]
    CTRL --> RC["UDP 8889 RC (≤25 Hz)"]
    CTRL --> HUD["1240×720 Click-to-Lock\n+ JSONL Blackbox"]
```

---

## Thông số thực tế (`Pi 5 + Hailo-8`)

| Hạng mục | Kết quả đo |
|---|---|
| `preprocess` (vòng chính) | **`0.003 ms`** *(offload sang GStreamer: `1.62 ms`)* |
| Live FPS / Offline `batch=2` | **`27.06 FPS`** (`9.4%` drop) / **`37.51 FPS`** |
| Đảo dấu RC `v2.2` (`201712` / `215343`) | `yaw` **-52% / -51%** · `ud` **-29% / -33%** · `fb` **-25% / -17%** |
| Video Blackbox (`raw.mkv`) | **`53.09 MB` (`5.745` frame)** · `0 ms` E2E · Pi 5 `56°C` |

---

## Chạy nhanh

```bash
# Kiểm thử offline (Windows / Linux)
pip install -e ".[dev]" && pytest -q

# Pi 5 — Dry-Run (KHÔNG quay cánh) & Bay thật (ARMED Stage 1)
./run_flight_dryrun.sh
./run_flight_follow.sh

# Validation, Render HUD & Công cụ AI (mAP / Hard-Negative Mining)
python scripts/validate_replay.py --session logs/latest
python scripts/render_flight_video.py --session logs/latest
python scripts/mine_hard_negatives.py --session logs/latest --out data/mined
python scripts/evaluate_map.py --images val/images --labels val/labels --hef models/best.hef
```

---

## Điều khiển & An toàn

- **Chuột phải bất kỳ đâu** / `SPACE`: **HOVER tức thì** (`rc 0 0 0 0`).
- **Click trái trên video**: **Click-to-Lock / đổi mục tiêu** (Multi-Object Proximity Shield tự phanh với mọi drone áp sát).
- **`[TAKEOFF]`** (`T`) · **`[AUTO FOLLOW]`** (`F`) · **`[LAND]`** (`L`) · **`[SET DIST]`** (`C`).
- **`[S1:YAW]` · `[S2:Y+A]` · `[S3:3D]`** (`1/2/3`): mở khóa trục tăng dần, giới hạn độ cao **`40–220 cm`**.
- **Manual Pad (giữ chuột trái):** lái tay cướp quyền `AUTO`, nhả chuột = dừng ngay.
- **`[E-STOP]`** (`X` / 2× click): ngắt động cơ khẩn · **`[QUIT]`** (`Q`): hạ cánh & đóng `raw.mkv`.

---

## Tài liệu

- [Đặc tả kỹ thuật đầy đủ — PDF 56 trang](spec/DJI_TELLO_TECHNICAL_SPECIFICATION.pdf)
- [Backlog Issues `v2.x`](docs/ISSUES_BACKLOG.md)
- [Tối ưu biên dịch Hailo-8 DFC](docs/HAILO_DFC_LATENCY_OPTIMIZATION.md)
