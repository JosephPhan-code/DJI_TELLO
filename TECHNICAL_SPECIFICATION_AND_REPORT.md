# ĐẶC TẢ KỸ THUẬT & BÁO CÁO KIỂM CHỨNG THỰC NGHIỆM
## Hệ thống Thị giác Máy tính Thời gian thực & Điều khiển Bay bám Mục tiêu Drone-to-Drone có Giám sát trên DJI Tello (TLW004) + Raspberry Pi 5 + AI HAT+ 26T (Hailo-8)

- **Phiên bản tài liệu:** `v1.0 (Production Baseline — Verified through Stage 3 Real Flight)`
- **Ngày lập báo cáo:** `2026-11-28`
- **Nền tảng kiểm chứng:** DJI/Ryze Tello phiên bản phổ thông (`TLW004`, SDK 1.3) + Raspberry Pi 5 (`BCM2712`, 4 GB RAM, Debian 13 Trixie) + Raspberry Pi AI HAT+ 26T (`Hailo-8`, Firmware `4.23.0`)
- **Kho mã nguồn:** `e:\DJI_TELLO` (đồng bộ 100% tại `/home/jsf/DJI_TELLO` trên Raspberry Pi 5)

---

## 1. Tóm tắt Điều hành (Executive Summary)

Dự án thiết kế, triển khai và kiểm chứng thực nghiệm hoàn chỉnh một hệ thống **nhận diện, bám vết đa khung hình và điều khiển bay bám mục tiêu 3 bậc tự do có giám sát (Supervised 3-DOF Stand-Off Leader-Follower Visual Servoing)** dành cho bài toán **Drone-to-Drone** trên phần cứng chi phí thấp. Toàn bộ các chỉ số hiệu năng, độ chính xác mô hình AI sau lượng tử hóa, ngân sách độ trễ và độ ổn định điều khiển đều được đo trực tiếp trên phần cứng thật và các chuyến bay có tải thực địa.

### Bảng Tổng hợp Chỉ số Hiệu năng Đạt được (Verified KPIs)

| Hạng mục Đánh giá | Mục tiêu Thiết kế | Kết quả Thực đo trên Phần cứng Thật | Trạng thái |
| :--- | :---: | :--- | :---: |
| **Tốc độ thu & giải mã video Tello** | `30 FPS` ổn định | **`29.5 – 30.0 FPS`** (`GStreamer`, `0.0% – 1.7%` drop, jitter `3.3 – 4.8 ms`) | **ĐẠT** |
| **Độ trễ cục bộ End-to-End (`local_e2e`)** | `< 70 ms` (mean) | **`49.0 – 50.6 ms`** mean (`P50 = 48.3 ms`, `P95 = 66.6 ms`, có mở HUD Chuột) | **ĐẠT** |
| **Độ trễ suy luận AI (`YOLO26s-P2` `.hef`)** | `< 35 ms` | **`31.4 – 31.7 ms`** trên Hailo-8 (`~33×` nhanh hơn CPU Pi 5 `1,049.7 ms`) | **ĐẠT** |
| **Độ bảo toàn AI sau convert (`best.hef` vs `best.pt`)** | Giữ `≥ 95%` khớp FP32 | **`100.00%` AP@50**, **`97.61%` AP@50-95**, **IoU `0.970`**, lệch tâm **`1.94 px`** | **ĐẠT** |
| **Hiệu năng Tracking (`OC-SORT + B-IoU`, Phase 3)** | Lock `≥ 90%`, `IDSW ≤ 3` | **`93.5%` Lock/Det**, **`2 IDSW`**, `5 Frag`, `0.55 ms` P95 (Golden Dataset `1,253` f) | **ĐẠT** |
| **Bay bám thật Stage 1 (`Yaw-Only`)** | Xoay mượt, không vọt lố | **`3,033` frame AUTO**, `25–33°/s`, `0` lỗi hệ thống (`session_181843`) | **ĐẠT** |
| **Bay bám thật Stage 2 (`Yaw + Cùng độ cao`)** | Bám song song lên/xuống | **`1,176` frame liên tục**, **`0` FAILSAFE**, `tof 78 ↔ 163 cm`, `\|ex\| = 0.042` (`185151`) | **ĐẠT** |
| **Bay bám thật Stage 3 (`3-DOF Stand-Off`)** | Đủ `Yaw + Alt + Fwd/Back` | **`2,621` frame AUTO**, `d_med = 0.244` vs `d_target = 0.264`, `h 70 ↔ 180 cm` (`185708`) | **ĐẠT** |
| **Kiểm thử tự động & Kiểm toán An toàn** | `100%` PASS | **`31/31` unit tests PASS** (Win + Pi 5) & **`10/10` Phase-6 Safety Audit PASS** | **ĐẠT** |
| **Ổn định nhiệt & không tiết lưu Pi 5** | `< 75°C`, `throttled=0x0` | Pi 5 tối đa **`53.2 – 62.0°C`**, **`throttled = 0x0`** suốt mọi chuyến bay | **ĐẠT** |

---

## 2. Đặc tả Phần cứng & Môi trường Thực thi (Hardware & Runtime Specification)

### 2.1. Máy bay Mục tiêu Thực thi: DJI/Ryze Tello Bản Phổ thông (`TLW004`)
Hệ thống được thiết kế **chặt chẽ cho phiên bản tiêu dùng `TLW004` chạy SDK 1.3**, không giả định bất kỳ tính năng nào của Tello EDU (`SDK 2.0`) hay RoboMaster TT (`SDK 3.0`):

| Thông số / Giao diện | Đặc tả Kỹ thuật Thực tế | Ràng buộc Hệ thống |
| :--- | :--- | :--- |
| **Giao thức Điều khiển** | `UDP 8889` ASCII (`192.168.10.1`) | Chỉ dùng lệnh phi chặn `rc lr fb ud yaw` ở `15 Hz` + `takeoff`/`land`/`emergency`; **cấm tuyệt đối** lệnh chặn (`forward`, `cw`, `go`, `flip`) & lệnh EDU (`ap`, `mon`, `setfps`, `motoron`). |
| **Kênh Telemetry** | `UDP 8890` ASCII `10 Hz` | Parse chuẩn chuỗi 16 trường `pitch, roll, yaw, vgx..z, templ, temph, tof, h, bat, baro, time, agx..z`. |
| **Luồng Video** | `UDP 11111` H.264 Annex-B thô | `960×720 @ 30 fps`, gói tối đa `1460 B` (không có RTP header); giải mã qua GStreamer `udpsrc ! h264parse ! avdec_h264`. |
| **Camera & Cảm biến** | Camera đơn `FOV ~82.6°` (dọc `~53°`), VPS + laser `ToF` hướng xuống | Không có cảm biến khoảng cách phía trước hoặc trên trần → bắt buộc dùng kích thước hộp (`d_norm`) + rào độ cao mềm `[h_min, h_max]`. |
| **Động cơ & Nhiệt độ** | 4 motor chổi than `8520` coreless; SoC Intel Movidius Myriad 2 | Nằm trên bàn không gió nóng nhanh lên `80–90°C` (tự ngắt video ở `~96°C`); khi bay trên không gió cánh giữ mát ổn định `70–84°C`. |

### 2.2. Máy tính Nhúng & Bộ Tăng tốc AI (Đã kiểm chứng trên Pi 5 thật)
- **Bo mạch chủ:** `Raspberry Pi 5 Model B Rev 1.0` (`BCM2712`, 4 nhân ARM Cortex-A76, **4.0 GiB RAM**).
- **Hệ điều hành & Kernel:** `Debian GNU/Linux 13 (trixie)` (`aarch64`), Kernel `Linux 6.18.34+rpt-rpi-2712 #1 SMP PREEMPT`.
- **Bộ tăng tốc NPU:** `Hailo Technologies Ltd. Hailo-8 AI Processor (rev 01)` trên **AI HAT+ 26T (26 TOPS)**, địa chỉ PCIe `0001:01:00.0` (PCIe Gen 3 x1), **Firmware `4.23.0`** (`Control Protocol v2`, `extended context switch buffer`).
- **Môi trường phần mềm:** Python `3.13.5` (venv `--system-site-packages`), `hailort 4.23.0`, `PyGObject 3.50.0` (`GStreamer 1.0`), `OpenCV 4.10.0` (Qt5 GUI backend trên X11 `DISPLAY=:0`), `NumPy 2.2.4`, `SciPy`, `PyYAML`, `pytest 8.4.2`.
- **Mạng kết nối:** `wlan0` kết nối trực tiếp Wi-Fi AP `TELLO-XXXXXX` (`192.168.10.1`) khi bay, tắt `wifi.powersave = 2` trên NetworkManager; vận hành 100% bằng chuột qua màn hình HDMI (không yêu cầu bàn phím).

---

## 3. Kiến trúc Hệ thống & Phân bổ Luồng Xử lý (System Architecture)

Hệ thống gồm **7 module nhận thức cốt lõi** (cô lập hoàn toàn ở chế độ mô phỏng `SIM-ONLY`) kết hợp với **tầng điều khiển bay có giám sát tách biệt** (kích hoạt bằng khóa kép `flight.enabled: true` + cờ `--arm-flight`).

```mermaid
flowchart LR
    subgraph RX["Module 1: Thu nhận (Background Threads)"]
        GST["GStreamer H.264 Decoder (UDP 11111)"]
        TEL["TelemetryListener 10 Hz (UDP 8890)"]
        LFB["LatestFrameBuffer (Cap=1 Drop-Oldest)"]
    end

    subgraph AI["Modules 2-5: Nhận thức Thời gian thực (Main Thread)"]
        PRE["Module 2: Ping-Pong UINT8 Letterbox (640x640)"]
        NPU["Module 3: Hailo-8 Async YOLO26s-P2 + UINT16 Decode"]
        TRK["Module 4: OC-SORT + Buffered-IoU (Dynamic-dt 8D KF)"]
        EST["Module 5: One-Euro Filter + Hysteresis FSM"]
    end

    subgraph SAFE["Module 6 & Tầng Bay Có Giám sát"]
        SUP["Module 6: SafetySupervisor (Async 1Hz Pi5 Health)"]
        CTRL["VisualServoingController (3-DOF PD + Geofence + Brake)"]
        TX["SupervisedFlightSession (15 Hz Non-Blocking RC / UDP 8889)"]
    end

    subgraph UI["Hiển thị & Ghi Nhật ký (Decoupled Threads)"]
        HUD["FlightControlHUD 1240x720 (Mouse Panel / Right-Click HOVER)"]
        LOG["SessionLogger Async (session.log, frames.jsonl, flight_events.jsonl)"]
    end

    GST --> LFB
    TEL --> LFB
    TEL --> CTRL
    LFB --> PRE --> NPU --> TRK --> EST --> SUP
    SUP -- "SafetyDecision" --> CTRL
    HUD -- "Ưu tiên cao nhất (Chuột/Deadman)" --> CTRL
    CTRL -- "rc lr fb ud yaw (15 Hz)" --> TX
    CTRL --> HUD
    CTRL --> LOG
```

### 3.1. Mô hình Đa luồng Không Chặn (Zero-Blocking Concurrency)
1. **Luồng `gst-appsink`:** Giải mã H.264 (`avdec_h264 max-threads=1`, `videoconvert n-threads=2`) và đẩy vào `LatestFrameBuffer` dung lượng `1` (ghi đè khung cũ nếu AI xử lý chậm hơn `30 FPS`, triệt tiêu hoàn toàn hiện tượng tích tụ độ trễ hàng đợi).
2. **Luồng `tello-telemetry`:** Thu `UDP 8890` ở `10 Hz` vào ring buffer `64` gói có dấu thời gian `CLOCK_MONOTONIC_RAW`.
3. **Luồng chính AI & Tracking:** Khởi chạy `Hailo-8` bất đồng bộ (`start_async` / `finish_async`, nhả GIL để CPU làm song song nếu bật CMC) → `OC-SORT` → `1€ Filter` → `SafetySupervisor` → `VisualServoingController.step()`.
4. **Luồng `tello-flight-rc` (`15 Hz` cố định):** Chạy watchdog độc lập (phát hiện rớt video/telemetry ngay cả khi vòng lặp khung hình dừng), phát lệnh `rc lr fb ud yaw` phi chặn ở `15 Hz`, và giữ sống `battery?` mỗi `8s` khi đang ở mặt đất hoặc `DRY-RUN`.
5. **Luồng `hdmi-flight-hud`:** Độc lập hoàn toàn khỏi luồng AI (chi phí trên luồng chính **`< 0.03 ms`**), tự làm mới tối thiểu mỗi `100 ms` để bảng nút chuột **`[HOVER]`, `[LAND]`, `[E-STOP]` luôn sống 100% kể cả khi video bị đứng hình**.
6. **Luồng `session-jsonl-writer` & `pi-health-monitor`:** Ghi đĩa `frames.jsonl` theo lô đệm `64 KB` (0 frame drop log) và đọc `vcgencmd` ở `1 Hz` (triệt tiêu gai `4 ms` P99 của lời gọi tiến trình con).

### 3.2. Danh mục Cấu trúc Mã nguồn
- **Cấu hình:** [default_yolo26s_p2.yaml](configs/default_yolo26s_p2.yaml) (`SIM-ONLY`), [flight_follow_indoor.yaml](configs/flight_follow_indoor.yaml) (cấu hình bay bám 3-DOF đã hiệu chỉnh).
- **Lõi & Hợp đồng dữ liệu:** [types.py](src/tello_tracker/types.py), [config.py](src/tello_tracker/config.py), [timing.py](src/tello_tracker/timing.py), [pipeline.py](src/tello_tracker/pipeline.py), [session_logger.py](src/tello_tracker/session_logger.py).
- **Module 1–6:** `receiver/` ([gst_receiver.py](src/tello_tracker/receiver/gst_receiver.py), [tello_sdk.py](src/tello_tracker/receiver/tello_sdk.py), [flight_session.py](src/tello_tracker/receiver/flight_session.py), [latest_buffer.py](src/tello_tracker/receiver/latest_buffer.py), [golden_recorder.py](src/tello_tracker/receiver/golden_recorder.py), [replay_receiver.py](src/tello_tracker/receiver/replay_receiver.py)), `preprocess/` ([preprocessor.py](src/tello_tracker/preprocess/preprocessor.py)), `detector/` ([hailo_yolo26_p2.py](src/tello_tracker/detector/hailo_yolo26_p2.py), [base.py](src/tello_tracker/detector/base.py)), `tracker/` ([trackers.py](src/tello_tracker/tracker/trackers.py), [kalman.py](src/tello_tracker/tracker/kalman.py), [metrics.py](src/tello_tracker/tracker/metrics.py), [cmc.py](src/tello_tracker/tracker/cmc.py)), `estimation/` ([state_estimator.py](src/tello_tracker/estimation/state_estimator.py)), `safety/` ([supervisor.py](src/tello_tracker/safety/supervisor.py)).
- **Điều khiển & Giao diện:** [visual_servoing.py](src/tello_tracker/control/visual_servoing.py), [flight_hud.py](src/tello_tracker/sim/flight_hud.py), [simulator.py](src/tello_tracker/sim/simulator.py), [visualizer.py](src/tello_tracker/sim/visualizer.py).
- **CLI, Launcher & Kiểm thử:** `scripts/` (`run_pipeline.py`, `run_flight_follow.py`, `benchmark_trackers.py`, `run_phase5_simulation.py`, `run_phase6_safety_validation.py`, `inspect_hef.py`), `run_flight_follow.sh`, `run_flight_dryrun.sh`, `tests/` ([test_system.py](tests/test_system.py), [test_flight_control.py](tests/test_flight_control.py)).

---

## 4. Đặc tả Mô hình AI `YOLO26s-P2` & Kiểm chứng Độ chính xác sau Convert

### 4.1. Cấu trúc Tensor Thực của `best.hef` trên Hailo-8 (`hailortcli parse-hef`)
- **Kiến trúc biên dịch:** `HAILO8` | **Nhóm mạng:** `yolo26s_p2` | **Số context:** `5` | **Dung lượng:** `21.57 MB` (so với `best.pt` FP32 `58.99 MB`).
- **Tối ưu giải mã Native `UINT16` Zero-Dequant:** Thay vì chuyển toàn bộ `34,000` ô lưới sang `float32`, bộ giải mã trong [hailo_yolo26_p2.py](src/tello_tracker/detector/hailo_yolo26_p2.py) tính sẵn ngưỡng số nguyên `q_thresh = ceil(logit(conf_thresh)/qp_scale + qp_zp)` và lọc thẳng bằng phép so sánh nguyên `UINT16` trên NumPy — chỉ giải lượng tử cho số ít ô ứng viên vượt ngưỡng, giúp thời gian hậu xử lý toàn mạng 4 đầu giảm xuống chỉ **`0.49 – 0.68 ms`**.

| Nhánh FPN | Stride | Input / Tensor BBox (Direct LTRB, 4ch) | Tensor Class Logit (1ch `drone`) | Định dạng & Kích thước | Số ô lưới |
| :---: | :---: | :--- | :--- | :--- | :---: |
| **Input** | — | `yolo26s_p2/input_layer1` | — | `UINT8, NHWC (640×640×3)` | — |
| **P2** | `4` | `yolo26s_p2/conv70` | `yolo26s_p2/conv73` | `UINT16, NHWC (160×160×4 / 1)` | `25,600` |
| **P3** | `8` | `yolo26s_p2/conv86` | `yolo26s_p2/conv89` | `UINT16, NHWC (80×80×4 / 1)` | `6,400` |
| **P4** | `16` | `yolo26s_p2/conv101` | `yolo26s_p2/conv105` | `UINT16, NHWC (40×40×4 / 1)` | `1,600` |
| **P5** | `32` | `yolo26s_p2/conv116` (`FCR`) | `yolo26s_p2/conv119` (`NHWC`) | `UINT16 (20×20×4 / 1)` | `400` |
| **Tổng** | — | **8 đầu ra `UINT16` độ chính xác cao** | 1 lớp (`drone`) | **Tổng số ô quét / frame:** | **`34,000`** |

### 4.2. Độ chính xác Gốc (FP32) và Kiểm chứng Thực nghiệm Bảo toàn sau Convert (`best.hef` vs `best.pt`)

1. **Thông số gốc của `best.pt` (FP32 PyTorch — `yolo26s-p2.yaml`, `imgsz=640`, epoch 7, lưu trong checkpoint):**
   - **`mAP@50` = `94.23%`** (`0.94232`) | **`mAP@50-95` = `75.35%`** (`0.75352`)
   - **`Precision` = `90.17%`** (`0.90172`) | **`Recall` = `89.66%`** (`0.89661`)
2. **Đo đối chứng song song trực tiếp `best.pt` (FP32 CPU Pi 5) vs `best.hef` (Hailo-8 NPU) trên `126` khung hình lấy mẫu đều từ video Tello thật `golden_20261127_230543_tello_live`:**

| Tiêu chí Đối chứng (`best.hef` vs `best.pt` FP32) | Kết quả Thực đo | Nhận xét Kỹ thuật |
| :--- | :---: | :--- |
| **Khớp phát hiện (`PT ≥ 0.45` vs `HEF ≥ 0.45`)** | **`105 / 105` (`100.00%` P / R / F1)** | `0` sót (`FN=0`), `0` báo giả (`FP=0`), `Recall@75 = 100.00%` |
| **Khớp phát hiện (`PT ≥ 0.25` vs `HEF ≥ 0.25`)** | **`106 / 106` (`100.00%` P / R / F1)** | Giữ trọn độ nhạy kể cả ở ngưỡng thấp cho Stage-2 association |
| **Độ khớp liên tục `AP@50` (Quantization Fidelity)** | **`100.00%`** | Không suy giảm phát hiện tại ngưỡng `IoU = 0.50` |
| **Độ khớp liên tục `AP@50-95`** | **`97.61%`** | Chỉ hao hụt `2.39%` ở ngưỡng khớp biên siêu chặt `IoU = 0.90–0.95` |
| **Độ chồng khít hộp (Box IoU)** | Mean **`0.9652`**, Med **`0.9700`** | Bảo toàn hình học hộp xuất sắc nhờ đầu ra `UINT16` |
| **Sai lệch tâm hộp (trên khung `960×720`)** | Mean **`1.94 px`**, Med **`1.65 px`** | Tương đương `~0.2%` chiều rộng khung — nhỏ hơn `30×` vùng chết điều khiển |
| **Độ lệch Confidence (`HEF - PT`)** | `0.684` vs `0.727` (**`-0.042`**) | Nén confidence rất nhỏ, không ảnh hưởng ngưỡng track (`0.45 / 0.10`) |
| **Thời gian suy luận trung bình / frame** | `1,049.7 ms` → **`31.6 ms`** | **Tăng tốc ~33.2 lần** (`0.95 FPS` CPU → `~32 FPS` Hailo-8) |

> [!NOTE]
> **Ghi chú trung thực về phạm vi đo:** Trên Pi 5 hiện chỉ lưu `best.pt` + `best.hef` và dữ liệu video bay thật (không chứa tập ảnh + nhãn ground-truth `clean_dataset/data_local.yaml` từ máy huấn luyện). Do đó, mức **`mAP@50 ≈ 93–94%`** và **`mAP@50-95 ≈ 73–74%`** là ước lượng suy ra từ độ bảo toàn thực đo (`100.0%` AP@50, `97.6%` AP@50-95) nhân với chuẩn gốc FP32 (`94.23%` / `75.35%`).

---

## 5. Ngân sách Độ trễ Thời gian thực (Real-Time Latency Budget)

Bảng dưới trích xuất trực tiếp từ chuyến bay bám 3 trục thật dài **3 phút** (`session_20261128_185708`, `4,454` frame sau warmup, mở đầy đủ Giao diện Chuột `1240×720` và ghi log bất đồng bộ):

| Chặng xử lý | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) | Max (ms) | Tỷ trọng & Ghi chú |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **1. GStreamer H.264 Decode (`UDP 11111`)** | `1.99` | `1.71` | `3.05` | `4.01` | `5.82` | Chạy luồng riêng `avdec_h264` |
| **2. Preprocess (`INTER_AREA 640×640`)** | `3.10` | `2.92` | `3.91` | `5.24` | `8.10` | Ping-pong pre-allocated buffer |
| **3. Hailo-8 Inference (`best.hef`, 5 ctx)** | **`31.40`** | **`31.46`** | `32.28` | `33.18` | `38.43` | Nút cổ chai NPU cố định (`~31.8 FPS` trần) |
| **4. Native `UINT16` Decode + NMS** | `0.68` | `0.63` | `1.20` | `2.17` | `5.95` | 34,000 ô lọc nguyên `UINT16` |
| **5. Sky-Safe CMC** | `0.00` | `0.00` | `0.00` | `0.00` | `0.00` | Tắt tối ưu trong nhà (theo Phase 3) |
| **6. OC-SORT + Buffered-IoU (8D KF)** | `0.49` | `0.50` | `0.72` | `1.32` | `3.57` | Bám đa khung + nội suy `dt` động |
| **7. One-Euro Filter + Hysteresis** | `0.02` | `0.02` | `0.03` | `0.05` | `0.11` | Làm mượt sau tracking |
| **8. SafetySupervisor + Flight Controller** | `0.02` | `0.02` | `0.03` | `0.05` | `0.11` | `vcgencmd` chạy ngầm `1 Hz` |
| **9. Decoupled HDMI Mouse HUD Push** | `< 0.03` | `< 0.02` | `< 0.04` | — | — | Tách hẳn khỏi luồng chính (tiết kiệm `~14 ms` lag!) |
| **Tổng cục bộ (`local_e2e`, gồm chờ buffer)** | **`49.03`** | **`48.25`** | **`66.60`** | **`71.55`** | **`76.46`** | **Ổn định `29.47 FPS` (jitter `4.36 ms`)** |

---

## 6. Kết quả Thực nghiệm Ablation Tracking & CMC (Phase-3 Golden Dataset)

Thử nghiệm công bằng 6 biến thể trên cùng 1 tệp video + raw detections thật từ Tello (`golden_20261127_230543_tello_live`, **`1,253` frames**, `0` frame drop khi ghi, `1,083` frame có raw detection `best.hef`):

| Cấu hình Tracker / CMC | Lock / Det (%) | IDSW | Unique IDs | Frag | Chuỗi khóa dài nhất (f) | CMC Applied (%) | Track P95 (ms) | CMC P95 (ms) | Jitter Raw → Smooth (px) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ByteTrack (IoU chuẩn)` | `59.1%` | `12` | `13` | `19` | `395` | `0%` | `0.56` | `0.00` | `21.39 → 20.10` |
| `ByteTrack (B-IoU)` | `87.1%` | `3` | `4` | `12` | `550` | `0%` | `0.43` | `0.00` | `20.68 → 18.32` |
| **`OC-SORT (B-IoU, CMC=OFF)` ★** | **`93.5%`** | **`2`** | **`3`** | **`5`** | **`646`** | **`0%`** | **`0.55`** | **`0.00`** | **`24.86 → 21.54`** |
| `OC-SORT (B-IoU, Gated CMC)` | `93.5%` | `2` | `3` | `5` | `646` | `70%` | `0.71` | `9.68` | `26.89 → 22.34` |
| `BoT-SORT-noReID (B-IoU, CMC=OFF)` | `87.1%` | `3` | `4` | `12` | `550` | `0%` | `0.42` | `0.00` | `20.68 → 18.32` |
| `BoT-SORT-noReID (B-IoU, Gated CMC)` | `83.6%` | `3` | `4` | `14` | `491` | `70%` | `0.69` | `9.66` | `22.77 → 19.50` |

**Kết luận kiến trúc rút ra từ thực nghiệm:**
1. **Buffered-IoU (`expand_ratio=0.40, min_pad=14 px`) là nhân tố quyết định:** nâng tỷ lệ khóa của ByteTrack từ `59.1% → 87.1%` và giảm nhảy ID `4×` (`12 → 3`) vì giải quyết triệt để tình huống `IoU = 0` trên drone bay nhanh.
2. **OC-SORT + Observation-Centric Recovery (`delta_t=3, inertia=0.20`) đạt tối ưu tuyệt đối:** **`93.5%` Lock/Det, chỉ `2 IDSW` và `5 Frag`**, nhờ sửa lại sai số tích lũy Kalman ngay sau khi mục tiêu khuất ngắn.
3. **CMC trong môi trường trong nhà không mang lại lợi ích:** thị sai 3D cận cảnh (tường/đồ vật gần) khiến ma trận affine 2D bị lệch (làm BoT-SORT giảm từ `87.1% → 83.6%` và tốn thêm `9.68 ms` CPU P95). Do đó mặc định đặt **`cmc.enabled = false`** cho bay trong nhà (vẫn hỗ trợ `--cmc on` khi bay ngoài trời cao).

---

## 7. Đặc tả Bộ Điều khiển Bay 3-DOF & Giao diện Chuột (Control & UI Specification)

### 7.1. Luật Điều khiển 3 Trục (`rc lr fb ud yaw` tại `15 Hz`)
Từ đầu ra mượt `1€` $(c_x, c_y, w, h)$ trên ảnh $W \times H = 960 \times 720$, sai số chuẩn hóa được định nghĩa:

$$e_x = \frac{c_x - W/2}{W/2} \in [-1, 1], \qquad e_{\text{alt}} = -\frac{c_y - H/2}{H/2} \in [-1, 1], \qquad d_{\text{norm}} = \frac{\sqrt{w^2 + h^2}}{\sqrt{W^2 + H^2}}, \qquad e_d = d_{\text{target}} - d_{\text{norm}}$$

Luật PD kèm lọc đạo hàm EMA ($\alpha = 0.35$), vùng chết (deadzone), sàn vượt ma sát firmware (`min_effective_*`), giới hạn tốc độ biến thiên (`slew_rate = 18/tick`) và khóa an toàn từng trục:

1. **Trục xoay ngang `yaw` (Stage 1+):** $u_{\text{yaw}} = \text{clip}\big(g \cdot (K_{p,\text{yaw}} e_x + K_{d,\text{yaw}} \dot{e}_x),\, -80,\, +80\big)$; nếu $|e_x| < 0.06 \Rightarrow 0$; nếu $0 < |u_{\text{yaw}}| < 20$ (và không `DEGRADED`) $\Rightarrow \text{sign}(u_{\text{yaw}}) \cdot 20$.
2. **Trục bám cùng độ cao `ud` (Stage 2+):** $u_{\text{ud}} = \text{clip}\big(g \cdot (K_{p,\text{alt}} e_{\text{alt}} + K_{d,\text{alt}} \dot{e}_{\text{alt}}),\, -60,\, +60\big)$; nếu $|e_{\text{alt}}| < 0.08 \Rightarrow 0$; sàn vượt ma sát `18`. **Hàng rào độ cao mềm:** nếu $h \ge 220\text{ cm} \Rightarrow u_{\text{ud}} \le 0$; nếu $0 < h \le 40\text{ cm} \Rightarrow u_{\text{ud}} \ge 0$.
3. **Trục giữ cự ly Tiến/Lùi `fb` (Stage 3, `lr ≡ 0`):**
   - **Phanh chống va chạm (Proximity Stand-Off Brake):** nếu $d_{\text{norm}} \ge d_{\text{brake}} \Rightarrow$ cưỡng bức $u_{\text{fb}} \in [-28, -6]$ (lùi ngay, bỏ qua slew-rate nếu đang tiến).
   - **Khóa tiến khi lệch tâm / `DEGRADED`:** chỉ cho $u_{\text{fb}} > 0$ khi `status == LOCKED`, không `DEGRADED`, và $|e_x| \le 0.35,\ |e_{\text{alt}}| \le 0.35$.
   - Bình thường: $u_{\text{fb}} = \text{clip}(K_{p,\text{dist}} e_d + K_{d,\text{dist}} \dot{e}_d,\, -30,\, +30)$ với deadzone `0.03` và sàn lực `12`.
   - **Nút 1-click `[SET DIST]`:** Cho phép người vận hành chốt tự do $d_{\text{target}} = d_{\text{norm}}$ hiện tại (mọi khoảng cách hợp lệ $d \in [0.025, 0.85]$) và tự động đặt $d_{\text{brake}} = \min(0.92, \max(d_{\text{target}} + 0.10,\, 1.35\, d_{\text{target}}))$.

### 7.2. Bảng Tham số Production (`configs/flight_follow_indoor.yaml`)

| Nhóm | Tham số | Giá trị Hiện hành | Cơ sở Hiệu chỉnh |
| :--- | :--- | :---: | :--- |
| **Xoay ngang (`Yaw`)** | `kp_yaw / kd_yaw / max_yaw / min_eff / dz` | `95 / 9 / 80 / 20 / 0.06` | Định danh từ chuyến bay `013357` (deadband `~15`) |
| **Độ cao (`Alt`)** | `kp_alt / kd_alt / max_ud / min_eff / dz` | `75 / 8 / 60 / 18 / 0.08` | Định danh từ chuyến bay `182521` & `183225` |
| **Cự ly (`Fwd/Back`)** | `kp_dist / kd_dist / max_fb / brake / min_eff / dz` | `160 / 16 / 30 / 28 / 12 / 0.03` | Hiệu chỉnh từ chuyến bay 3-DOF `185708` |
| **Khoảng cách mặc định** | `d_target / d_brake / fb_center_gate` | `0.25 / 0.40 / ±0.35` | Cự ly tối ưu đo tại `185708` (đổi nóng bằng `[SET DIST]`) |
| **Khung độ cao** | `h_min_cm / h_max_cm` | `40 cm / 220 cm` | Tello takeoff treo `h=60 cm` (`tof=80 cm`), cho phép hạ êm |
| **Động học & Auto-Resume** | `rc_hz / slew_rate / auto_resume_max_lost_s` | `15 Hz / 18 / 25.0 s (3 f)` | Tối ưu mượt sóng 2.4 GHz & phục hồi sau khuất |
| **Ngưỡng Failsafe** | `stale / vid_halt / autoland / bat / temp` | `400 ms / 1s / 4s / 20→15% / 90→93°C` | Chuẩn hóa theo đặc tính nhiệt Myriad 2 (`cutoff ~96°C`) |

### 7.3. Máy trạng thái `FlightMode` & Ma trận Failsafe

```mermaid
stateDiagram-v2
    [*] --> DISARMED_GROUND
    DISARMED_GROUND --> MANUAL_HOVER : "Click [TAKEOFF] (bat>15%, temp<90C)"
    MANUAL_HOVER --> AUTO_FOLLOW : "Click [AUTO FOLLOW] (NOMINAL + LOCKED)"
    AUTO_FOLLOW --> MANUAL_HOVER : "Chuot phai / [HOVER] / Manual Pad / Nang Stage"
    AUTO_FOLLOW --> FAILSAFE_HOVER : "Mat muc tieu / Stale>400ms / Bat<=20% / Temp>=90C"
    FAILSAFE_HOVER --> AUTO_FOLLOW : "Auto-Resume (<25s, 3f LOCKED, khong loi HW) / Click [AUTO]"
    FAILSAFE_HOVER --> MANUAL_HOVER : "Chuot phai / Click [HOVER]"
    DISARMED_GROUND --> LANDING : "Click [LAND] (vo dieu kien)"
    MANUAL_HOVER --> LANDING : "Click [LAND] / [QUIT] / Pin<=15% / Temp>=93C / Mat link>4s"
    AUTO_FOLLOW --> LANDING : "Click [LAND] / [QUIT] / Pin<=15% / Temp>=93C / Mat link>4s"
    FAILSAFE_HOVER --> LANDING : "Click [LAND] / [QUIT] / Pin<=15% / Temp>=93C / Mat link>4s"
    LANDING --> DISARMED_GROUND : "Ha canh xong (land -> ok)"
    MANUAL_HOVER --> EMERGENCY : "2x Click [E-STOP] (trong 2s) / Phim X"
    AUTO_FOLLOW --> EMERGENCY : "2x Click [E-STOP] (trong 2s) / Phim X"
```

### 7.4. Giao diện Điều khiển 100% Bằng Chuột (`1240×720`)
- **Bên trái (`960×720`):** Video live + ô vùng chết tâm + khung track + đường quỹ đạo + banner cảnh báo màu đỏ/cam cho `FAILSAFE`, `PROXIMITY BRAKE`, `GEOFENCE`, `TAKEOFF BLOCKED`, `SET DIST`.
- **Bên phải (`280×720`):** `[TAKEOFF]`, `[AUTO FOLLOW]`, **`[HOVER / STOP]` (+ Chuột phải bất kỳ đâu = HOVER tức thì `rc 0 0 0 0`)**, **`[LAND]` (gửi `land` vô điều kiện ở mọi trạng thái)**, cụm `[S1:YAW] / [S2:Y+A] / [S3:3D]`, `[SET DIST]`, 4 thanh đồng hồ `RC (YAW/UD/FB/LR)`, cụm lái tay **Deadman Press-and-Hold** (giữ chuột = bay chậm, nhả chuột hoặc rê chuột ra khỏi nút = về `0` ngay), **`[E-STOP (2x CLICK)]`** (chống bấm nhầm), và `[QUIT]` (tự hạ cánh trước khi thoát nếu telemetry báo đang bay).

---

## 8. Kiểm chứng Mô phỏng (Phase 5) & Nhật ký Bay Thật Stage 0 → Stage 3

### 8.1. Phân tích Độ ổn định Vòng kín theo Độ trễ (Phase 5 Simulation trên Golden Dataset)
Mô phỏng trên dữ liệu Tello thật (`1,253` frames) cho thấy:
- **PD mạnh (`Kp=4.5, Kd=0.45`):** Vọt lố tăng mạnh thành **`11.3%`** ở độ trễ `175 ms` và mất ổn định **`UNSTABLE (34.1% overshoot)`** ở `400 ms`.
- **PD bảo thủ (`Kp=2.2, Kd=0.25`) + Bộ lọc 1€:** Giữ **`0.0%` vọt lố** ở mọi độ trễ `50–250 ms` và giảm nhiễu chattering **`~11–12%`** so với hộp thô (`~50%` khi giảm lợi `DEGRADED`).

### 8.2. Định danh Hệ thống Thực địa trên DJI Tello (`TLW004`)
Từ chuỗi bay thử nghiệm Stage 1 (`012521` & `013357`), phương trình thực nghiệm tốc độ xoay `yaw` của Tello đo được là:

$$\omega_{\text{yaw}}\;(\text{deg/s}) \approx 0.95 \cdot \max\big(0,\; |\text{rc\_yaw}| - 15\big)$$

Cụ thể: tại `|rc_yaw| ≤ 13` tốc độ xoay bằng `0.0°/s` (deadband nội bộ), tại `rc_yaw = 18` chỉ `1.8°/s`, tại `rc_yaw = 35` đạt `19.9°/s`, và sau khi hiệu chỉnh `kp_yaw = 95, min_effective_yaw = 20, max_yaw = 80` đạt **`25–33°/s`** mượt, không vọt lố.

### 8.3. Bảng Tổng hợp Toàn bộ các Phiên Thực nghiệm & Bay Thật trên Phần cứng Thật

| Phiên (`session_...`) | Giai đoạn | Thời lượng | Frames | FPS / E2E Mean | TX `rc` 15Hz | Hành vi Bám & Kết quả Thực đo | Nhiệt Tello / Pi 5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| `20261127_225321` | Live Passive (SIM) | `57.6s` | `1,536` | `30.0 / 49.7 ms` | `0` | Khóa `ID=1` suốt `57s` (`1 IDSW`), tách luồng HDMI giảm lag `14 ms` | `71°C / 58.2°C` |
| `20261128_001921` | **Stage 0 Dry-Run** | `80.7s` | `1,984` | `30.0 / 50.3 ms` | `0` (`930` ảo) | Xác minh đúng chiều dấu 3 trục (`Yaw 99.8%`, `UD 100%`, `FB 100%`) | `77°C / 58.2°C` |
| `20261128_012521` | **Stage 1** (đầu tiên) | `186.3s` | `4,947` | `30.0 / 50.3 ms` | Có (`0%` drop) | Bay 2 lần `takeoff/land ok`, tự hạ cánh ở pin `15%`, phát hiện `yaw` chậm | `86°C / 58°C` |
| `20261128_013357` | **Stage 1** (định danh) | `~60s` | `1,602` | `29.4 / 50.2 ms` | `534` | Xoay `135°→176°→134°`, `Auto-Resume` hoạt động, đo deadband `~15` | `80°C / 57.6°C` |
| `20261128_181843` | **Stage 1** (chuẩn hóa) | `~180s` | `5,003` | `29.7 / 49.9 ms` | `2,539` | **`3,033` f AUTO**, `25–33°/s`, `rc_yaw∈[-80,72]`, `takeoff/land ok` | `83°C / 53.2°C` |
| `20261128_185151` | **Stage 2 (`Y+A`)** | `~69s` | `1,817` | `29.7 / ~50 ms` | `819` | **`1,176` f liên tục, `0` FAILSAFE, `0 IDSW`**, `tof 78↔163 cm`, `\|ex\|=0.042` | `77°C / 55.4°C` |
| **`20261128_185708`** | **Stage 3 (`3-DOF`) ★** | **`179.9s`** | **`4,484`** | **`29.5 / 49.0 ms`** | **`2,544`** | **`2,621` f AUTO 3 trục:** `fb∈[-30,+30]`, `ud∈[-37,+30]`, `yaw∈[-80,+64]`, `d_med=0.244` vs `d_tgt=0.264`, `h 70↔180 cm` | **`83°C / 59.8°C`** |
| `20261128_190100` | **Stage 3 + Pad + Failsafe** | `147.7s` | `3,697` | `29.2 / 50.6 ms` | `1,917` | Xác minh `MANUAL PAD` chuột, `0 IDSW`, `Proximity Brake`, tự hạ cánh ở pin `15%` | `90°C / 62.0°C` |

---

## 9. Kiểm thử Tự động, Kiểm toán An toàn & Nhật ký Khắc phục Sự cố Thực địa

### 9.1. Kết quả Kiểm thử Phần mềm (`pytest` & Phase-6 Audit)
- **`pytest -v` (31/31 PASSED trên cả Windows `Python 3.10` & Pi 5 `Python 3.13.5`):**
  - `17/17` test cũ ([test_system.py](tests/test_system.py)): cô lập mạng `SafeTelloSession`, air-gap `simulator.py`, `LatestFrameBuffer`, parser `TLW004`, GStreamer Annex-B, letterbox, decoder `UINT16` khớp `best.hef`, `Buffered-IoU`, 8D KF, `SkySafeGatedCMC`, `1€`, `SafetySupervisor`, end-to-end pipeline, `SessionLogger`, `GoldenDatasetRecorder`.
  - `14/14` test mới ([test_flight_control.py](tests/test_flight_control.py)): khóa kép config, tường lửa lệnh SDK 1.3, khóa bậc Stage 1/2/3 & dấu vật lý, vùng chết & slew-rate & phanh HOVER tức thì, hàng rào độ cao & phanh chống va chạm, `Auto-Resume` & chốt cứng lỗi phần cứng, `[SET DIST]` tự do, hit-test nút chuột + Right-Click HOVER + Deadman release + 2x-Click E-STOP, cô lập UDP Dry-Run, `[LAND]` vô điều kiện, giữ trạng thái bay khi `takeoff` timeout có telemetry, và vẽ canvas HUD `1240×720`.
- **Phase-6 Safety Validation Audit ([run_phase6_safety_validation.py](scripts/run_phase6_safety_validation.py)):** **`10/10 PASSED`** (gồm kiểm toán tĩnh AST xác nhận `simulator.py` không import `socket`/`tello_sdk`).

### 9.2. Các Sự cố Thực địa Quan trọng Đã Phát hiện & Xử lý Triệt để

| # | Sự cố Thực địa Ghi nhận | Nguyên nhân Gốc (Root Cause) | Biện pháp Khắc phục Đã Kiểm chứng |
| :-: | :--- | :--- | :--- |
| 1 | Mất hình video lần chạy đầu (`error -5`) | Inline `alignment=nal` và caps cứng trong GStreamer tạo `unfixed caps` | Rút gọn pipeline chuẩn Annex-B `udpsrc ! h264parse ! avdec_h264 ! videoconvert ! appsink` + Bus watcher → `30.0 FPS`. |
| 2 | `cv2.imshow` làm tụt FPS `26.7 → 20.5` | Vẽ overlay full-frame copy & `imshow` chặn đồng bộ `~14 ms` luồng chính | Tách sang luồng riêng `hdmi-flight-hud` + làm tối slice thanh HUD → chi phí `< 0.03 ms`, giữ trọn `29.5–30.0 FPS`. |
| 3 | Crash `cvSetMouseCallback` trên Pi 5 | OpenCV 4.10 Qt5 `window_QT.cpp` lỗi khi tên cửa sổ chứa Unicode `—` | Chuyển thuần ASCII + ép lọc ASCII trong `FlightControlHUD.__init__`. |
| 4 | Không cất cánh được / lật ngửa (`roll=-178°`) | 1 motor chổi than 8520 của Tello hỏng (chỉ 3 cánh quay) & quá nhiệt trên bàn | Thay motor 8520 + bổ sung kiểm tra hậu-takeoff (`H/ToF/roll/pitch`) + nới ngưỡng nhiệt `warn=90°C / crit=93°C`. |
| 5 | Không xoay & bấm `[LAND]` không ăn (`014008`) | Gói `"ok"` của `takeoff` về trễ `8.2s > 8.0s` làm FSM tụt về `DISARMED_GROUND` và bỏ qua `[LAND]` | **Vá an toàn cốt lõi:** `[LAND]` gửi vô điều kiện ở mọi trạng thái; tăng timeout `takeoff` lên `12s` + kiểm chứng telemetry thật (`H≥20/ToF≥35`) + xả bộ đệm UDP cũ trước mỗi lệnh. |
| 6 | Bay bị đứng im 30–40s sau khuất ngắn | `FAILSAFE_HOVER` khóa cứng ngay sau 5 frame hoặc sau `3.0s` khuất hình | Thêm `Auto-Resume` (`25s`, xác nhận `3` frame `LOCKED`), chỉ khóa cứng khi lỗi phần cứng (pin/nhiệt/link) hoặc bấm tay. |
| 7 | Xoay & lên/xuống bản đầu hơi chậm | Vùng chết firmware Tello `~15` RC trên `yaw` & góc nhìn dọc `53°` hẹp | Định danh thực nghiệm: `kp_yaw=95, min_eff=20`; `kp_alt=75, min_eff=18, h_min=40 cm`; `min_eff_fb=12`. |
| 8 | `[SET DIST]` từ chối khi bay phòng nhỏ | Ngưỡng chặn cứng `d > 0.38` từ chối cự ly gần (`d ≈ 0.48–0.55`) | Mở khóa `[SET DIST]` cho phép chốt tự do mọi `d ∈ [0.025, 0.85]` và tự dời `d_brake` lên trên `d_target`. |

---

## 10. Quy trình Vận hành Chuẩn (SOP), Giới hạn & Hướng Phát triển

### 10.1. Quy trình Vận hành Chuẩn Bằng Chuột (Không cần Bàn phím)
1. **Chuẩn bị:** Lắp vòng bảo vệ cánh quạt cho cả 2 drone; pin Tello đầy (`> 80%`), thân máy nguội (`< 80°C`); phòng sáng đủ đèn, sàn có họa tiết, khoảng trống phía sau Tello tối thiểu `1.5–2 m`.
2. **Khởi động:** Bật Tello → nối Wi-Fi Pi 5 vào `TELLO-XXXXXX` → nhấp đúp **`/home/jsf/DJI_TELLO/run_flight_follow.sh`** (hoặc `run_flight_dryrun.sh` nếu muốn test trên bàn không quay cánh).
3. **Bay bám 3 trục:** Click **`[TAKEOFF]`** → chờ treo ổn định (`MANUAL_HOVER`) → (tùy chọn) đưa mục tiêu đến khoảng cách mong muốn và click **`[SET DIST]`** → click **`[S3:3D]`** (hoặc `[S1:YAW]` / `[S2:Y+A]`) → click **`[AUTO FOLLOW]`**.
4. **Dừng & Hạ cánh:** **Chuột phải bất kỳ đâu** = phanh treo đứng im ngay lập tức (`rc 0 0 0 0`); click **`[LAND]`** = hạ cánh êm; nháy đúp **`[E-STOP]`** (trong `2s`) = ngắt động cơ khẩn; click **`[QUIT]`** = thoát sạch (tự hạ cánh trước nếu đang bay). Toàn bộ log tự lưu tại `/home/jsf/DJI_TELLO/logs/latest/`.

### 10.2. Giới hạn Hệ thống Cần Ghi nhận
- **Ước lượng khoảng cách đơn mắt (`d_norm`):** Phụ thuộc kích thước vật lý của drone mục tiêu (đổi sang drone to/nhỏ khác cần bấm `[SET DIST]` 1 lần để hiệu chuẩn lại).
- **Giới hạn phần cứng Tello `TLW004`:** Thời lượng pin thực tế ~`4–6 phút`/viên khi truyền video + bay bám; không có cảm biến chống va chạm sau lưng/trên trần; dễ bị gió mạnh ngoài trời đẩy trôi; cảm biến VPS cần sàn đủ sáng và có hoa văn.
- **Khóa tốc độ khung hình NPU:** `best.hef` (5 context) có trần vật lý `~31.8 FPS` (`31.4 ms`), dẫn đến tỷ lệ `app_drops` tự nhiên `~10–14%` so với luồng vào `30 FPS` — đã được xử lý triệt để bằng `LatestFrameBuffer` (không tích tụ trễ).

### 10.3. Định hướng Nâng cấp Tiếp theo
1. **Đo `mAP@50` / `mAP@50-95` tuyệt đối của `best.hef` trên bộ nhãn `val` gốc:** Chép tập `val/images` + `val/labels` từ máy Mac lên Pi 5 để xuất bảng đánh giá chuẩn xác cho báo cáo học thuật/nghiệm thu.
2. **Bổ sung nút quay video Demo trực tiếp trên HUD (`[REC VIDEO]`):** Ghi trực tiếp khung hình `1240×720` kèm HUD + đồng hồ RC để làm video trình diễn báo cáo mà không ảnh hưởng luồng AI.
3. **Chuyển đổi sang môi trường ngoài trời / drone tải lớn hơn:** Kích hoạt `--cmc on` (`SkySafeGatedCMC`) khi bay cao ngoài trời, hoặc thay lớp `SupervisedFlightSession` bằng `MAVLink / ROS 2` (giữ nguyên 100% Modules 1–6 & `VisualServoingController`) khi triển khai trên UAV công nghiệp (PX4/ArduPilot).
