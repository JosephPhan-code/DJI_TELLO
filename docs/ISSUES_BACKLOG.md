# Backlog Issues — DJI Tello + Raspberry Pi 5 + Hailo-8 (`v2.x` Roadmap)

Tài liệu này lưu toàn bộ các vấn đề kỹ thuật và tính năng nâng cấp đã xác minh từ log bay thật ngày 30/11 (`session_20261130_201408` và `session_20261130_201712`) nhưng **chủ động tách khỏi Bước 1 (`v2.1`: tối ưu Pi 5/NPU + Flight Blackbox video)** để giữ A/B benchmark sạch và triển khai tuần tự có kiểm chứng bằng replay.

---

## ISS-001 `[P0 - Control]` Chống đảo dấu RC (`anti-reversal`), bỏ cộng trùng `lead`/`kd` và chuyển trục `fb` sang log-depth
- **Hiện tượng (Log `201712`, 125,1 s `AUTO_FOLLOW`):**
  - Tần số đảo dấu RC tăng ~2× so với baseline trước: `yaw = 0.86 Hz`, `ud = 0.61 Hz`, `fb = 0.69 Hz` (`CLEAN_AUTO d<0.75`: `0.84 / 0.63 / 0.75 Hz`).
  - **63/108 lần đảo dấu `yaw` (58%)** và **27/76 lần đảo dấu `ud` (36%)** xảy ra khi sai số thực `ex`/`e_alt` vẫn giữ nguyên dấu, thời gian đảo trung vị chỉ **`0.06 s` (2 frame)**.
- **Nguyên nhân gốc:**
  1. `TargetStateEstimator.update()` (`src/tello_tracker/estimation/state_estimator.py`) tính `velocity_px_s` bằng sai phân thô chưa lọc, rồi `visual_servoing.py` vừa dùng cho `lead_x` (`ex_ctrl = ex + lead_x`) vừa cộng thêm `kd * d_err` (đếm vận tốc 2 lần).
  2. `_continuous_axis_cmd()` lấy `sign` theo `ex_ctrl` nên khi mục tiêu đang tiến về tâm, `ex_ctrl` vượt `0` sớm → nhảy bước `2 × deadband_offset` (`+14 → -14`) ngược chiều dù mục tiêu chưa qua tâm.
  3. Trục `fb` dùng sai số tuyến tính `ed = d_target - d_norm` và `deadzone_diag = 0.032` tuyệt đối → theo hình học lỗ kim ($d \propto 1/Z$), ở cự ly gần (`d_target = 0.537`) độ lợi thực tăng ~6× và vùng chết chỉ còn `5.6%` hộp (nhỏ hơn nhiễu rung bbox YOLO).
- **Hướng giải quyết:**
  - Lọc vận tốc bằng EMA/Kalman velocity hoặc tắt/giảm `lead_time_s`, áp dụng **khóa chống đảo dấu (`anti-reversal clamp`)** để thành phần D chỉ hãm về `0`, không đảo dấu xuyên qua `0` khi `|ex| > dz_exit`.
  - Chuyển sai số tiến/lùi sang **log-depth bất biến khoảng cách**: $e_{\text{depth}} = \ln(d_{\text{target}} / d_{\text{norm}})$ với vùng chết tương đối (~`±0.08`).
- **Tiêu chí nghiệm thu:** Chạy `scripts/validate_replay.py` trên `201712` và video `raw.mkv` mới: giảm tần số đảo dấu RC `≥ 50%` mà không tăng `|ex|`/`|ey|` trung vị quá `0.015`.

---

## ISS-002 `[P1 - Tracking / Fast Motion]` Cải tiến bám mục tiêu di chuyển nhanh (DIoU, NSA-Kalman, Hybrid KLT/Patch Bridge & Exit Recovery)
- **Vấn đề:** Khi mục tiêu di chuyển nhanh trên camera rolling-shutter 30 FPS của Tello:
  1. Dịch chuyển lớn giữa 2 frame làm `B-IoU == 0` → OC-SORT mất liên kết và tạo ID mới.
  2. Motion blur làm `YOLO26s-P2` rớt `conf < 0.10` trong 2–6 frame liên tiếp → rơi `COASTING` / `FAILSAFE_HOVER`.
  3. Mục tiêu lao ra ngoài FOV ngang `69°` nhanh hơn độ trễ vòng kín `~250–350 ms` của Tello.
- **Hướng giải quyết:**
  - Thêm tầng ghép fallback **DIoU + cổng khoảng cách tâm chuẩn hóa** trong `src/tello_tracker/tracker/trackers.py` khi `B-IoU == 0`.
  - Nâng cấp Kalman Filter lên **NSA-Kalman** (tăng nhiễu đo $R \propto (1 - \text{conf})$ khi `conf` thấp).
  - Thêm **Hybrid KLT / Patch Tracker Bridge (`< 1.5 ms` CPU)** chỉ kích hoạt trong cửa sổ `COASTING` (1–6 frame mất detection) để bám tiếp vệt mờ.
  - Tùy chọn **Bounded Exit-Direction Recovery** (xoay nhẹ theo hướng thoát tối đa `0.8–1.2 s`, giới hạn góc bằng IMU `Δyaw ≤ 35°`, chỉ bật theo cờ người dùng).
- **Tiêu chí nghiệm thu:** Kiểm chứng trên clip quay thật mục tiêu bay cắt ngang nhanh (`raw.mkv`): giảm tỷ lệ rơi `FAILSAFE` do motion blur và giảm `IDSW`.

---

## ISS-003 `[P0 - Tracker / Estimator]` Chống nhảy scale 2 bước (`anchor_area` EMA) & tinh chỉnh Zombie Handover
- **Hiện tượng (Log `201408` & `201712`):**
  - `201408` (`f=2352→2354`): hộp giả nhảy 2 bước liên tiếp (`ar = 0.069 → 0.155 → 0.322`), mỗi bước `< 2.5×` vì `last_obs_xyxy` bị ghi đè ngay ở bước 1 → kích phanh lùi giả `fb = -30` và `ud = +70`.
  - `201712` (`f=960–1054`): ngưỡng cắt cứng `low_det_sanity_conf = 0.24` làm hộp cận cảnh bật/tắt liên tục.
  - `201712` (`FS #4`, `f=2943–2951`): track thật `tid=3` sống đều 9 frame ở `conf = 0.19..0.27` nhưng Zombie Handover không chuyển vì đòi `>= 0.40`.
- **Hướng giải quyết:**
  - Lưu `anchor_area` bằng EMA **chỉ cập nhật khi `conf >= track_high_thresh`** để chặn scale-creep nhiều bước.
  - Dùng ngưỡng trễ (hysteresis) cho hộp đang bám thay vì cắt cứng 1 ngưỡng `0.24`.
  - Mở rộng Zombie Handover sang track sống liên tục (`hits >= 3`, `conf >= 0.22`) kết hợp cổng không gian (xem `ISS-004`).

---

## ISS-004 `[P1 - Multi-Target]` Hỗ trợ kịch bản 2+ vật thể (Click-to-Lock, ReID & Multi-Object Proximity Shield)
- **Hiện trạng (`v1.0.0` / `v2.1`):** Detector & OC-SORT theo dõi nhiều `track_id`, nhưng `TargetStateEstimator` và `VisualServoingController` chỉ xử lý **1 mục tiêu duy nhất**.
- **4 rủi ro khi thả 2 drone vào khung hình hiện tại:**
  1. Không có chọn/đổi mục tiêu thủ công trên HUD (`Click-to-Lock`).
  2. Zombie Handover sẽ lập tức nhảy từ Drone A sang Drone B nếu Drone A khuất 2 frame.
  3. OC-SORT thuần hình học dễ tráo ID khi 2 drone cắt mặt nhau.
  4. `proximity_brake` chỉ kiểm tra `primary_track_id`, bỏ qua va chạm với Drone B bay sát trước mặt.
- **Hướng giải quyết:**
  - Thêm **Click-to-Lock / Click-to-Switch** trực tiếp trên khung video `960×720` trong `src/tello_tracker/sim/flight_hud.py`.
  - Khóa Zombie Handover bằng **cổng khoảng cách không gian + đặc trưng ngoại hình** (cấp 1: HSV histogram `< 0.3 ms` CPU; cấp 2: Hailo-8 `VDevice` multi-model scheduling với `osnet_x0_25.hef` kích hoạt khi có `≥ 2` track hoặc sắp cắt nhau).
  - Nâng cấp **Multi-Object Proximity Shield**: kích `proximity_brake` nếu **bất kỳ** track hợp lệ nào tiến vào ngưỡng nguy hiểm `d_brake`.

---

## ISS-005 `[P2 - AI Model & Evaluation]` Đo mAP tuyệt đối sau INT8 & Fine-tune Hard-Negative + Motion Blur
- **Hiện trạng:** Mới đo sai lệch tương đối FP32 vs HEF (`mean Δconf = -0.042`), chưa có điểm `mAP@50` / `mAP@50:95` tuyệt đối trên tập `val` có ground truth. Trong bay thật trong nhà còn xuất hiện hộp giả phủ >45% khung hình và tụt `conf` khi motion blur.
- **Hướng giải quyết:**
  - Chạy đánh giá `mAP@50` và `mAP@50:95` đối chứng giữa `.pt`/ONNX và `models/best.hef`.
  - Khai thác trực tiếp các video `raw.mkv` từ Flight Blackbox `v2.1` để thu ảnh **hard-negative phòng thật** + **drone cận cảnh có motion blur**, fine-tune nhẹ và dùng chính ảnh camera Tello làm tập **INT8 calibration** khi biên dịch lại `.hef`.

---

## ISS-006 `[P1 - NPU Compiler]` Biên dịch lại `.hef` giảm từ 5 contexts → 1–2 contexts trên máy x86
- **Bằng chứng đo thực tế trên Pi 5 (`hailortcli run`):**
  - `models/best.hef` hiện biên dịch **5 contexts** trên Hailo-8 (`HW Latency = 30.77 ms`, **`hw_only` trần `batch=1` = `27.91 FPS` = `35.83 ms/frame`** do mất ~`5.0 ms` chuyển context).
- **Hướng giải quyết:** Xem chi tiết cấu hình `.alls` và phương án `P3–P5` / `512×512` / `YOLO26n-P2` tại [`docs/HAILO_DFC_LATENCY_OPTIMIZATION.md`](HAILO_DFC_LATENCY_OPTIMIZATION.md).
- **Tiêu chí nghiệm thu:** `hailortcli run <new.hef> --mode hw_only` đạt **`≥ 45 FPS`** (`batch=1`, `≤ 2` contexts), kéo `app_drops` khi bay thật về **`< 1%`** và `local_e2e < 25 ms`.

---

## ISS-007 `[P3 - Docs & SPEC]` Đồng bộ `README.md` và cập nhật bộ SPEC LaTeX sang `v2`
- **Các điểm lệch đã phát hiện:**
  - `README.md` đang ghi sai `./run_flight_follow.sh` mặc định là Dry-Run (thực tế mặc định `--arm-flight --stage 1`), ghi trần độ cao Stage 2 là `60–200 cm` (thực tế `40–220 cm`), ghi `numpy==1.26.4` (Pi 5 Debian 13 dùng `2.2.4`).
  - Bộ SPEC 56 trang trong `spec/` phản ánh baseline `v1.0.0` (31 tests); cần cập nhật đồng bộ 1 lần sau khi chốt xong các bản vá điều khiển & tracking.
