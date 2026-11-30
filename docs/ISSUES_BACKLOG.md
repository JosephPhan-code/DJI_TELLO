# Backlog Issues — DJI Tello + Raspberry Pi 5 + Hailo-8 (`v2.x` Roadmap)

Tài liệu theo dõi toàn bộ hạng mục kỹ thuật rút ra từ log bay thật ngày 30/11 (`201408`, `201712`, `215343`).

| ID | Hạng mục | Trạng thái | Ghi chú |
|---|---|---|---|
| **ISS-001** | Anti-reversal RC + One-Euro velocity + Log-Depth `fb` | **DONE (`v2.2`)** | Giảm đảo dấu `yaw` **-51%..-80%**, `ud` **-29%..-43%**, `fb` **-17%..-68%** trên 3 chuyến bay thật |
| **ISS-002** | Fast-motion tracking (NSA-Kalman, DIoU rescue, KLT bridge, Exit Recovery) | **DONE (`v2.2`)** | KLT chỉ chạy khi `COASTING` (`0 ms` lúc `LOCKED`); Exit Recovery tắt mặc định (opt-in, khóa góc IMU) |
| **ISS-003** | Chống scale-creep 2 bước (`anchor_area` EMA) & Zombie Handover bền bỉ | **DONE (`v2.2`)** | Chặn nhảy 2 bước `201408`, hysteresis cận cảnh, handover `hits >= 3, conf >= 0.22` |
| **ISS-004** | Multi-Target 2+ drone (Click-to-Lock, HSV ReID, Proximity Shield) | **DONE (`v2.2`)** | Click video chọn mục tiêu, HSV 24-bin tách cả màu & trắng/đen (`<0.2 ms`), phanh cho mọi track |
| **ISS-005** | Đánh giá `mAP@50:95` & khai thác Hard-Negative từ `raw.mkv` | **TOOLING READY (`v2.2`)** | Đã có `scripts/evaluate_map.py` & `scripts/mine_hard_negatives.py` (cần GPU x86 để fine-tune lại `.hef`) |
| **ISS-006** | Biên dịch lại `.hef` (5 contexts → 1–2 contexts) trên máy x86 | **OPEN (cần x86 DFC)** | Xem [`docs/HAILO_DFC_LATENCY_OPTIMIZATION.md`](HAILO_DFC_LATENCY_OPTIMIZATION.md) |
| **ISS-007** | Đồng bộ bộ SPEC LaTeX 56 trang sang `v2` | **OPEN (Docs)** | `README.md` đã đồng bộ `v2.2` |

---

## ISS-001 `[DONE - v2.2]` Chống đảo dấu RC (`anti-reversal`), lọc vận tốc 1-Euro & trục `fb` log-depth
- **Triển khai:**
  - `src/tello_tracker/estimation/state_estimator.py`: thay sai phân thô `velocity_px_s` bằng đạo hàm đã lọc của `OneEuroFilter`.
  - `src/tello_tracker/control/visual_servoing.py`: `_continuous_axis_cmd()` tách riêng `err` & `lead_err`, bật `anti_reversal_clamp=True` (khóa D/lead về `0`, cấm đảo dấu khi `|err| > dz_exit`) và chuyển `fb` sang **log-depth bất biến khoảng cách** $e_d = \ln(d_{\text{target}} / d_{\text{norm}})$.
  - `configs/flight_follow_indoor.yaml`: bật `anti_reversal_clamp: true`, `use_log_depth: true`, hạ `lead_time_s: 0.025`.
- **Kết quả kiểm chứng thực tế (`v2.2` bay thật `231152` & A/B replay Pi 5):**
  - **Bay thật `231152` (`117,2s` Stage 3, `d_target=0.378`):** **0/0/0 lần đảo dấu RC sai chiều** (triệt tiêu 100%); `rc_flip_hz = 0.392 / 0.435 / 0.589 Hz`; `IDSW = 2`; `FS_drops = 2`; `|ex|=0.104`, `|ey|=0.096`, `|ed|=0.055`; Pi 5 `56.0°C` (`0x0`).
  - A/B replay `201712` (`d_target=0.537`): `yaw 0.878 → 0.419 Hz` (**-52.3%**), `ud 0.618 → 0.442 Hz` (**-28.5%**), `fb 0.699 → 0.528 Hz` (**-24.5%**); `Lock/Det = 92.94%`.
  - A/B replay `215343` (`d_target=0.314`): `yaw 0.586 → 0.289 Hz` (**-50.7%**), `ud 0.460 → 0.307 Hz` (**-33.3%**), `fb 0.307 → 0.254 Hz` (**-17.3%**).
  - A/B replay `201408` (`d_target=0.238`): `yaw 1.062 → 0.216 Hz` (**-79.7%**), `ud 0.531 → 0.302 Hz` (**-43.1%**), `fb 0.796 → 0.259 Hz` (**-67.5%**).

---

## ISS-002 `[DONE - v2.2]` Cải tiến bám mục tiêu di chuyển nhanh (DIoU, NSA-Kalman, Hybrid KLT Bridge & Exit Recovery)
- **Triển khai:**
  - `src/tello_tracker/tracker/kalman.py`: **NSA-Kalman** (`use_nsa=True`, tăng nhiễu đo $R$ theo $(1 - \text{conf})$ khi ảnh mờ).
  - `src/tello_tracker/tracker/metrics.py` & `trackers.py`: tầng ghép **Stage 2.5 DIoU Fast-Leap Rescue** khi `B-IoU == 0`.
  - `src/tello_tracker/tracker/klt_bridge.py`: **Hybrid KLT Coasting Bridge** chạy cục bộ quanh ROI chỉ trong các frame `COASTING` có kiểm tra forward-backward (`0 ms` ở frame `LOCKED`).
  - `src/tello_tracker/control/visual_servoing.py`: tùy chọn **IMU-bounded Exit-Direction Recovery** (`exit_recovery_enabled: false` mặc định; chỉ xoay yaw giới hạn `≤ 1.0 s` và `≤ 30°` theo IMU).

---

## ISS-003 `[DONE - v2.2]` Chống nhảy scale 2 bước (`anchor_area` EMA) & tinh chỉnh Zombie Handover
- **Triển khai:**
  - `src/tello_tracker/tracker/trackers.py`: thêm `_Tracklet.anchor_area` EMA chỉ cập nhật khi `score >= track_high_thresh` (chặn chuỗi scale-creep 2 bước như `201408 f=2352→2354`) + hysteresis cận cảnh.
  - `src/tello_tracker/estimation/state_estimator.py`: mở rộng Zombie Handover cho track bền bỉ (`hits >= 3`, `conf >= 0.22`) có cổng khoảng cách & ngoại hình.

---

## ISS-004 `[DONE - v2.2]` Hỗ trợ kịch bản 2+ vật thể (Click-to-Lock, HSV ReID & Multi-Object Proximity Shield)
- **Triển khai:**
  - `src/tello_tracker/tracker/appearance.py`: bộ mô tả **24-bin Chromatic (8×2 H×S) + Achromatic (8 V)** vùng lõi 70% (`< 0.2 ms` CPU), tách tốt cả drone khác màu lẫn drone trắng/đen; kích hoạt trong OC-SORT & Zombie Handover khi có `≥ 2` track.
  - `src/tello_tracker/sim/flight_hud.py` & `scripts/run_flight_follow.py`: **Click-to-Lock / Click-to-Switch** trực tiếp bằng chuột trái trên khung `960×720` + nhãn `[Click]` cho track phụ.
  - `src/tello_tracker/control/visual_servoing.py`: **Multi-Object Proximity Shield** tự kích `proximity_brake` nếu bất kỳ track hợp lệ nào áp sát `>= d_brake`.

---

## ISS-005 `[TOOLING READY - v2.2]` Đo mAP tuyệt đối sau INT8 & Khai thác Hard-Negative + Motion Blur
- **Đã triển khai (`v2.2`):**
  - `scripts/evaluate_map.py`: đo chuẩn COCO 101-point `mAP@50`, `mAP@50:95`, Precision/Recall/F1 trên tập YOLO `val/` (chạy trực tiếp `models/best.hef` trên Pi 5 hoặc JSON).
  - `scripts/mine_hard_negatives.py`: tự trích 4 nhóm mẫu (`giant_fp`, `failsafe_loss`, `low_conf_blur`, `calibration`) từ `raw.mkv` + `frames.jsonl` (đã chạy smoke-test thành công trên `215343/raw.mkv`).
- **Còn lại (ngoài Pi 5):** Chạy fine-tune trên GPU x86 + biên dịch lại `.hef` bằng tập calibration camera Tello.

---

## ISS-006 `[OPEN - x86 DFC]` Biên dịch lại `.hef` giảm từ 5 contexts → 1–2 contexts
- **Hiện trạng đo thực tế trên Pi 5 (`hailortcli run`):** `models/best.hef` dùng **5 contexts** (`HW Latency = 30.77 ms`, trần `hw_only` `batch=1` = `27.91 FPS` do mất ~`5.0 ms` chuyển context).
- **Hướng giải quyết:** Xem cấu hình `.alls` và phương án `P3–P5` / `512×512` / `YOLO26n-P2` tại [`docs/HAILO_DFC_LATENCY_OPTIMIZATION.md`](HAILO_DFC_LATENCY_OPTIMIZATION.md).
- **Tiêu chí nghiệm thu:** `hailortcli run <new.hef> --mode hw_only` đạt **`≥ 45 FPS`** (`batch=1`, `≤ 2` contexts), kéo `app_drops < 1%`.

---

## ISS-007 `[OPEN - Docs]` Cập nhật bộ SPEC LaTeX sang `v2`
- **Đã hoàn thành:** Đồng bộ `README.md` theo `v2.2`.
- **Còn lại:** Cập nhật bộ SPEC LaTeX 56 trang trong `spec/` sau khi chốt mô hình `.hef` mới (`ISS-005`/`ISS-006`).
