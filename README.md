# DJI Tello Autonomous Tracking & 3-DOF Visual Servoing

Real-time Drone-to-Drone tracking & supervised follow on **DJI Tello (`TLW004`) + Raspberry Pi 5 + Hailo-8 (26T)**.

[![Release](https://img.shields.io/badge/Version-v2.2.0-success)](#lịch-sử-phiên-bản--video-bay-thật)
[![Tests](https://img.shields.io/badge/pytest-49%2F49%20PASS-brightgreen)](#chạy-nhanh)
[![Safety](https://img.shields.io/badge/Safety%20Audit-10%2F10%20PASS-brightgreen)](#điều-khiển--an-toàn)
[![Model](https://img.shields.io/badge/Model-YOLO26s--P2%20(Hailo--8)-blue)](#kiến-trúc-v22)

---

## Demo bay thật mới nhất (`v2.2` — Stage 3 Logged HUD)

[![Live Flight HUD Demo v2.2](assets/demos/demo_v22_hud.gif)](assets/demos/flight_20261130_231152_v22_hud.mp4)

> Click ảnh động để xem **Full Video `v2.2` (`1240×720 @ 30fps`, `33.52 MB`)**: [`flight_20261130_231152_v22_hud.mp4`](assets/demos/flight_20261130_231152_v22_hud.mp4) · [Ảnh tĩnh HD](assets/demos/flight_20261130_231152_v22_preview.png)

---

## Lịch sử phiên bản & Video bay thật

| Phiên bản | Nâng cấp chính | Kết quả bay thật (`Pi 5 + Hailo-8`) | Video / Log |
|---|---|---|---|
| **`v2.2.0`** *(mới nhất)* | Anti-reversal RC · Log-Depth `fb` · NSA-KF / DIoU / KLT · Click-to-Lock + HSV ReID · Proximity Shield · HUD Pin/Nhiệt | `231152` (`117s` S3): **0 lần đảo dấu RC sai chiều** · `IDSW=2` · `FS=2` · `\|ex\|=0.104` `\|ed\|=0.055` · Pi 5 `56°C` | [MP4 (`33.5 MB`)](assets/demos/flight_20261130_231152_v22_hud.mp4) · [GIF](assets/demos/demo_v22_hud.gif) · [Ảnh](assets/demos/flight_20261130_231152_v22_preview.png) · [Log](flight_logs/v2.2.0_231152/) |
| **`v2.1`** | Offload letterbox GStreamer (`0.003 ms`) · Double-Buffer Hailo-8 · Zero-Reencode `raw.mkv` Blackbox · Replay Validator | `215343` (`193s`): **`27.06 FPS`** (`9.4%` drop) · Offline `batch=2` **`37.51 FPS`** · `raw.mkv` `53.1 MB` (`0 ms` E2E) | [MP4 (`25.4 MB`)](assets/demos/flight_20261130_215343_hud.mp4) · [GIF](assets/demos/demo_v21_hud.gif) · [Ảnh](assets/demos/flight_20261130_215343_preview.png) · [Log](flight_logs/v2.1_215343/) |
| **`v1.0.0`** | Baseline `YOLO26s-P2` (`UINT16`) + OC-SORT + IMU Δyaw + 3-DOF PD + Mouse HUD + Safety Audit 10/10 | `201712` (`125s` S3): bám khóa `92.9%`, `38/38 pytest PASS` | [SPEC 56 trang (PDF)](spec/DJI_TELLO_TECHNICAL_SPECIFICATION.pdf) · [Log](flight_logs/v1.0.0_201712/) |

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
    CTRL --> HUD["1240×720 Click-to-Lock\n+ Pin/Nhiệt + Blackbox"]
```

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
- **Thẻ Pin & Nhiệt độ trực tiếp** (góc trên-phải HUD + log terminal mỗi 2s): `BAT %`, `TELLO °C`, `PI 5 °C`.
- **`[TAKEOFF]`** (`T`) · **`[AUTO FOLLOW]`** (`F`) · **`[LAND]`** (`L`) · **`[SET DIST]`** (`C`).
- **`[S1:YAW]` · `[S2:Y+A]` · `[S3:3D]`** (`1/2/3`): mở khóa trục tăng dần, giới hạn độ cao **`40–220 cm`**.
- **Manual Pad (giữ chuột trái):** lái tay cướp quyền `AUTO`, nhả chuột = dừng ngay.
- **`[E-STOP]`** (`X` / 2× click): ngắt động cơ khẩn · **`[QUIT]`** (`Q`): hạ cánh & đóng `raw.mkv`.

---

## Tài liệu

- [Đặc tả kỹ thuật đầy đủ — PDF 56 trang](spec/DJI_TELLO_TECHNICAL_SPECIFICATION.pdf)
- [Spec thiết kế Video Blackbox & Offline HUD (tái sử dụng cho dự án khác)](docs/FLIGHT_BLACKBOX_VIDEO_SPEC.md)
- [Backlog Issues `v2.x`](docs/ISSUES_BACKLOG.md)
- [Tối ưu biên dịch Hailo-8 DFC](docs/HAILO_DFC_LATENCY_OPTIMIZATION.md)
