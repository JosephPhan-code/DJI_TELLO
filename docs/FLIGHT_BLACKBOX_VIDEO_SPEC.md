# Reusable Engineering Spec: Zero-Overhead Edge Video Blackbox & Offline Logged HUD Pipeline

> **Mục đích:** Kiến trúc mẫu dùng lại cho mọi dự án **Edge AI / Robotics / UAV / Camera Streaming** (Raspberry Pi 5, Jetson, Linux IPC) cần ghi lại video test thực tế + log telemetry **không làm rớt FPS**, **không hỏng file khi mất nguồn**, và **dựng lại video HUD chuyên nghiệp offline**.

---

## 1. Kiến trúc tổng thể (2-Stage Decoupled Blackbox)

Thay vì vẽ HUD và nén video ngay trong vòng lặp AI (`cv2.VideoWriter`), hệ thống tách hoàn toàn **Ghi hình thực tế (Stage 1)** khỏi **Dựng video HUD (Stage 2)**:

```mermaid
flowchart LR
    subgraph S1["Stage 1: Live Runtime (0 ms ảnh hưởng AI/Control)"]
        SRC["Video Stream\n(UDP H.264 / RTSP / CSI)"] --> PARSE["h264parse"]
        PARSE --> TEE["GStreamer tee"]
        TEE -->|"Branch A: Live AI\n(leaky queue, max=2)"| DEC["Decode → AI / Tracker / Control"]
        TEE -->|"Branch B: Zero-Reencode\n(leaky queue, max=300)"| MKV["h264parse (config-interval=1)\n→ matroskamux → raw.mkv"]
        DEC -->|"Async queue (non-blocking)"| LOG["JSONL Blackbox\nframes.jsonl · events.jsonl"]
    end

    subgraph S2["Stage 2: Offline Post-Processing"]
        MKV --> REN["Offline HUD Renderer\n(OpenCV Canvas + ffmpeg libx264)"]
        LOG --> REN
        REN --> MP4["demo_hud.mp4 (H.264 +faststart)"]
        REN --> GIF["demo_hud.gif (< 8 MB, GitHub)"]
        MKV --> MINE["Hard-Negative / Replay Tools"]
        LOG --> MINE
    end
```

### So sánh nhanh: `cv2.VideoWriter` vs `Zero-Reencode Blackbox`

| Tiêu chí | `cv2.VideoWriter` lúc chạy thật | **2-Stage Blackbox (`tee` + `mkv` + `JSONL`)** |
|---|---|---|
| Tải CPU / Độ trễ E2E | Cao (phải decode + vẽ + encode lại) | **`~0%` CPU thêm / `0 ms` E2E** *(chép thẳng bitstream gốc)* |
| Rủi ro nghẽn vòng AI | Ghi đĩa chậm → drop frame AI | **Cách ly 100%** nhờ `queue leaky=downstream` |
| Mất nguồn / tắt đột ngột | Hỏng file `.mp4` (thiếu `moov atom`) | **Vẫn đọc được 100%** nhờ cấu trúc cluster của `.mkv` |
| Sửa giao diện HUD sau khi test | Không thể (đã dính cứng lên pixel) | **Vẽ lại tùy ý** (đổi màu, thêm biểu đồ, phóng to chữ) |
| Tái sử dụng dữ liệu | Chỉ xem lại video | **4 trong 1:** Video HUD · Replay A/B · Mine data train · Calibration |

---

## 2. Stage 1 — Công thức GStreamer `tee` (Copy-Paste theo nguồn camera)

### 2.1. Nguồn Raw Annex-B H.264 qua UDP *(đã kiểm chứng trên DJI Tello + Pi 5)*
```text
udpsrc address=0.0.0.0 port=11111 buffer-size=4194304 do-timestamp=true !
  h264parse !
  tee name=t
  t. ! queue name=live_q max-size-buffers=2 max-size-bytes=0 max-size-time=0 leaky=downstream !
       avdec_h264 max-threads=1 !
       videoconvert n-threads=2 !
       video/x-raw,format=RGB !
       appsink name=sink drop=true max-buffers=1 sync=false emit-signals=true
  t. ! queue name=rec_q max-size-buffers=300 max-size-bytes=0 max-size-time=0 leaky=downstream !
       h264parse config-interval=1 !
       matroskamux !
       filesink name=rec_sink location="session/raw.mkv" async=false sync=false
```

### 2.2. Nguồn IP Camera / RTSP H.264
```text
rtspsrc location="rtsp://user:pass@ip:554/stream" latency=50 !
  rtph264depay ! h264parse !
  tee name=t
  t. ! queue max-size-buffers=2 leaky=downstream ! avdec_h264 ! videoconvert ! video/x-raw,format=RGB ! appsink drop=true max-buffers=1 sync=false
  t. ! queue max-size-buffers=300 leaky=downstream ! h264parse config-interval=1 ! matroskamux ! filesink location="session/raw.mkv" async=false sync=false
```

### 2.3. Nguồn Camera USB / CSI chưa nén *(chỉ nén ở nhánh ghi)*
```text
v4l2src device=/dev/video0 ! video/x-raw,width=1280,height=720,framerate=30/1 !
  tee name=t
  t. ! queue max-size-buffers=2 leaky=downstream ! videoconvert ! video/x-raw,format=RGB ! appsink drop=true max-buffers=1 sync=false
  t. ! queue max-size-buffers=30 leaky=downstream ! videoconvert ! x264enc tune=zerolatency speed-preset=ultrafast bitrate=4000 ! h264parse config-interval=1 ! matroskamux ! filesink location="session/raw.mkv" async=false sync=false
```

### 6 tham số GStreamer **bắt buộc** phải có
1. **`do-timestamp=true`** *(trên `udpsrc`)*: gắn mốc thời gian cho gói UDP thô để `matroskamux` không bị lỗi timestamp.
2. **`leaky=downstream`** *(trên cả 2 `queue`)*: nếu AI chậm hoặc thẻ nhớ chậm, tự xả gói thừa ở chính nhánh đó — **không bao giờ kéo chết nhánh còn lại**.
3. **`h264parse config-interval=1`** *(nhánh ghi)*: chèn lại SPS/PPS trước mỗi keyframe IDR → cắt/tua/mở `raw.mkv` luôn thành công dù ghi giữa chừng.
4. **`matroskamux` (`.mkv`)**: ghi dạng streaming cluster thay vì chờ đóng file như `.mp4`.
5. **`async=false sync=false`** *(trên `filesink`)*: không chờ preroll đồng hồ khi mở pipeline, tránh treo khởi động nếu luồng video vào trễ.
6. **Đóng êm bằng EOS (nếu có thể):** gửi `pipeline.send_event(Gst.Event.new_eos())` và đợi tối đa `~1.5 s` trước khi `STATE_NULL` để ghi chỉ mục tua nhanh (`Cues`).

---

## 3. Stage 2 — Chuẩn hóa thư mục Session & đồng bộ `frame_id`

### Cấu trúc thư mục mỗi phiên test
```text
logs/session_YYYYMMDD_HHMMSS_<tag>/
├── raw.mkv               # Video H.264 gốc từ nhánh tee (0 ms E2E)
├── frames.jsonl          # 1 dòng JSON / frame đã xử lý AI (bbox, track, RC, timings, sensor)
├── detections.jsonl      # (Tùy chọn) Full detections để replay thuật toán không cần chạy lại NPU
├── telemetry.jsonl       # (Tùy chọn) Dữ liệu cảm biến / pin / nhiệt độ / IMU
├── events.jsonl          # Các sự kiện rời rạc (takeoff, mode switch, failsafe, user click)
└── summary.json          # Tổng kết KPI & snapshot config khi kết thúc phiên
```

### Quy tắc ghi log không làm trễ luồng chính
- Luồng AI **chỉ đẩy dict nhẹ vào `queue.Queue(maxsize=512)`** (non-blocking `put_nowait`, nếu đầy thì bỏ qua chứ không block).
- Một **background writer thread** duy nhất `json.dumps()` và ghi từng dòng `.jsonl`, `flush()` định kỳ mỗi `~0.5–1.0 s`.

### Quy tắc đồng bộ Video ↔ Log khi có Frame Drop *(Rất quan trọng!)*
- Khi vòng AI chạy chậm hơn camera (ví dụ AI `27 FPS` trên camera `30 FPS`), `appsink`/`LatestFrameBuffer` sẽ drop bớt frame ở nhánh AI, nhưng **`raw.mkv` vẫn ghi đủ 100% frame nhận được** (`1, 2, 3, ..., N`).
- **Cách khắc phục lệch đồng bộ (drift-free):**
  1. Ở nhánh receiver (`on_new_sample`), tăng bộ đếm `decoded_frame_id += 1` cho **mọi frame decode được từ stream** và gắn `frame_id = decoded_frame_id` vào gói dữ liệu gửi sang AI (kể cả khi gói cũ bị ghi đè trong `LatestFrameBuffer`).
  2. Nhờ vậy, `frame_id` trong `frames.jsonl` khớp **1-1** với chỉ số frame `1..N` khi `cv2.VideoCapture("raw.mkv")` đọc tuần tự!
  3. Với những frame bị AI drop (không có dòng trong `frames.jsonl`), bộ render offline dùng **Sample-and-Hold** (`row = rows_by_fid.get(fid, last_row)`) → video đầu ra luôn mượt đúng `30 FPS` và **không bao giờ trôi lệch thời gian**.

---

## 4. Stage 3 — Dựng Video HUD Offline (`OpenCV` + `ffmpeg` Pipe)

### Tại sao pipe trực tiếp sang `ffmpeg` thay vì `cv2.VideoWriter(..., "mp4v")`?
- `mp4v` của OpenCV tạo file nặng gấp **4–5×** (`~150 MB` cho 2,5 phút `1240×720`) và **không phát trực tiếp được trên trình duyệt / GitHub / điện thoại**.
- Pipe raw BGR24 sang `ffmpeg` (`libx264` + `yuv420p` + `+faststart`) chỉ còn **`~25–35 MB`**, nét hơn, phát ngay trên mọi thiết bị.

### Mẫu code Python tái sử dụng (Core Renderer Skeleton)
```python
import json, shutil, subprocess
import cv2, numpy as np

CANVAS_W, CANVAS_H = 1240, 720  # 960x720 video + 280x720 telemetry panel

def render_blackbox(raw_mkv: str, frames_jsonl: str, out_mp4: str, fps: float = 30.0, crf: int = 25):
    rows_by_fid = {}
    with open(frames_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                rows_by_fid[int(r["frame_id"])] = r

    ff_cmd = [
        shutil.which("ffmpeg"), "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{CANVAS_W}x{CANVAS_H}", "-r", f"{fps:.3f}", "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_mp4,
    ]
    proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE)
    cap = cv2.VideoCapture(raw_mkv)
    canvas = np.zeros((CANVAS_H, CANVAS_W, 3), dtype=np.uint8)
    fid, last_row = 0, None
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            fid += 1
            row = rows_by_fid.get(fid, last_row)
            if fid in rows_by_fid:
                last_row = row
            # 1) Vẽ bbox, trail, crosshair lên `bgr` rồi gán vào `canvas[:, :960]`
            # 2) Vẽ thanh điều khiển, timings, pin/nhiệt, event log vào `canvas[:, 960:]`
            canvas[:, :960] = cv2.resize(bgr, (960, 720))
            proc.stdin.write(canvas.tobytes())
    finally:
        cap.release()
        proc.stdin.close()
        proc.wait()
```

### Lệnh `ffmpeg` xuất GIF tự phát trên GitHub (`< 8 MB`) & Ảnh HD Preview
```bash
# 1. Cắt 12 giây tiêu biểu → GIF sắc nét (< 8 MB để vượt giới hạn proxy 10 MB của GitHub)
ffmpeg -y -ss 88.0 -t 12 -i demo_hud.mp4 \
  -vf "fps=8,scale=600:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=96:stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=3" \
  demo_hud.gif

# 2. Xuất 1 ảnh tĩnh full HD từ giây thứ 92.7
ffmpeg -y -ss 92.7 -i demo_hud.mp4 -frames:v 1 -q:v 2 demo_preview.png
```

---

## 5. Kết quả kiểm chứng thực tế & Các bẫy cần tránh

### Số đo thực tế trên Raspberry Pi 5 + Hailo-8 (dự án `DJI_TELLO`)
- **Chuyến `215343` (`193 s`, `5.745` frame):** `raw.mkv = 53.09 MB`, `0 ms` tác động lên vòng AI (`main_preproc = 0.003 ms`), Pi 5 mát `56.0°C` (`throttled=0x0`).
- **Chuyến `231152` (`171 s`, `4.889` frame):** cửa sổ chưa đóng EOS nhưng `raw.mkv = 21.85 MB` vẫn đọc đủ `4.889/4.889` frame → dựng ra `flight_20261130_231152_v22_hud.mp4` (`35.15 MB`) & `demo_v22_hud.gif` (`7.22 MB`).

### Checklist các lỗi hay gặp khi đem sang dự án mới
- [ ] **Đừng ghi `.mp4` trực tiếp khi chạy thật:** dùng `.mkv` (`matroskamux`) để chống hỏng file khi cúp điện / crash.
- [ ] **Luôn đặt `leaky=downstream` cho nhánh ghi:** đảm bảo ghi đĩa không bao giờ kéo giảm FPS điều khiển.
- [ ] **Luôn thêm `h264parse config-interval=1`:** nếu thiếu, nhiều frame đầu của `raw.mkv` sẽ không decode được.
- [ ] **Giữ GIF `< 10 MB` cho GitHub README:** ưu tiên `fps=8..10`, chiều rộng `600..680 px`, `max_colors=96..128`.
- [ ] **Giữ `logs/` trong `.gitignore`:** chỉ đưa video/log đã chọn lọc vào thư mục archive (vd: `assets/demos/`, `flight_logs/`).

---

## Tham chiếu mã nguồn thực tế trong repo này
- GStreamer Zero-Reencode `tee`: [`src/tello_tracker/receiver/gst_receiver.py`](../src/tello_tracker/receiver/gst_receiver.py)
- Async JSONL Blackbox Logger: [`src/tello_tracker/session_logger.py`](../src/tello_tracker/session_logger.py)
- Offline Logged HUD Renderer: [`scripts/render_flight_video.py`](../scripts/render_flight_video.py)
- Offline A/B Replay Validator: [`scripts/validate_replay.py`](../scripts/validate_replay.py)
- Automatic Hard-Negative Miner: [`scripts/mine_hard_negatives.py`](../scripts/mine_hard_negatives.py)
