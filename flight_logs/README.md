# Archived Real-Flight Logs (`DJI Tello + Raspberry Pi 5 + Hailo-8`)

| Version | Folder | Flight | Highlights |
|---|---|---|---|
| **`v2.2.0`** | [`v2.2.0_231152/`](v2.2.0_231152/) | `2026-11-30 23:11` (`117.2s` S3) | **0/0/0 wrong-sign RC flips** · `IDSW=2` · `FS=2` · `|ex|=0.104`, `|ed|=0.055` · Pi 5 `56.0°C` (`0x0`) |
| **`v2.1`** | [`v2.1_215343/`](v2.1_215343/) | `2026-11-30 21:53` (`193s`) | `27.06 FPS` (`9.4%` drop) · `main_prep=0.003 ms` · Zero-reencode `raw.mkv` (`53.1 MB`) |
| **`v1.0.0`** | [`v1.0.0_201712/`](v1.0.0_201712/) | `2026-11-30 20:17` (`125s` S3) | Baseline `YOLO26s-P2` + OC-SORT + 3-DOF PD (`Lock/Det=92.9%`) |

- Safety Audit Report: [`phase6_safety_validation_report.md`](phase6_safety_validation_report.md) (`10/10 PASS`).
- Replay offline (< 2s):
  ```bash
  python scripts/validate_replay.py --session flight_logs/v2.2.0_231152 --d-target 0.378
  ```
