# BÁO CÁO NGHIÊN CỨU & KẾ HOẠCH KỸ THUẬT: HỆ THỐNG THEO DÕI MỤC TIÊU THỜI GIAN THỰC TRÊN DJI TELLO + RASPBERRY PI 5 + HAILO-8/8L

> [!IMPORTANT]
> **Ràng buộc Phạm vi & An toàn (Scope & Safety Boundaries)**
> 1. **Phiên bản phần cứng Drone:** Tài liệu này thiết kế nghiêm ngặt cho **DJI/Ryze Tello phiên bản tiêu chuẩn (`Model: TLW004`)** chạy **SDK 1.3**, **KHÔNG** mặc định các lệnh chỉ có trên Tello EDU (`SDK 2.0`) hoặc RoboMaster TT (`SDK 3.0`).
> 2. **An toàn vòng điều khiển:** Hệ thống chỉ thực hiện **nhận diện, theo dõi (tracking), ước lượng trạng thái mục tiêu và giám sát an toàn**. Vòng điều khiển phản hồi (closed-loop feedback) chỉ được nghiên cứu ở **mức mô phỏng (Simulation-in-the-Loop)**; **tuyệt đối không phát lệnh bay tự động (`rc`, `go`, `forward`) bám đuổi mục tiêu ra drone thật**.
> 3. **Kỷ luật thực nghiệm:** Mọi số liệu benchmark đều gắn nguồn gốc phần cứng cụ thể. Bất kỳ cấu hình nào chưa có số liệu đo trên cùng hệ thống `Pi 5 + Hailo-8/8L` đều được đánh dấu rõ là **Chưa được kiểm chứng trên cùng phần cứng** hoặc **Ước lượng phân tích (analytical estimate)**.

---

## 1. Executive Summary

Dự án nghiên cứu kiến trúc hệ thống thị giác máy tính thời gian thực kết hợp **DJI Tello thường (`TLW004`)**, **Raspberry Pi 5 (`BCM2712`)** và **bộ tăng tốc AI Hailo-8 / Hailo-8L** qua giao tiếp PCIe. Quá trình khảo sát chuyên sâu mã nguồn mở, tài liệu chính thức của Ryze/DJI, Raspberry Pi, Hailo và các công trình khoa học (2022–2026) rút ra **6 kết luận mang tính quyết định về mặt kỹ thuật**:

1. **Giới hạn thực tế của Tello tiêu chuẩn (`TLW004`):** Tello thường chỉ chạy **SDK 1.3** (không có station mode `ap`, không có `setfps`/`setbitrate`/`setresolution`, không có `downvision`, không có `motoron` làm mát tĩnh), phát luồng video thô **H.264 Annex-B** qua `UDP 11111` ở độ phân giải **`960×720` (4:3, danh định 30 fps)** — không phải `1280×720` như nhiều tài liệu nhầm lẫn ([DJITelloPy #213](https://github.com/damiafuentes/DJITelloPy/issues/213), [tello_ros `video_socket.cpp`](https://github.com/clydemcqueen/tello_ros/blob/master/tello_driver/src/video_socket.cpp)).
2. **Nút thắt lớn nhất toàn hệ thống là đường truyền Wi-Fi + H.264 của Tello (~80–219 ms), KHÔNG phải Hailo NPU (~7–20 ms):** Đo đạc thực nghiệm cho thấy riêng khâu truyền hình ảnh Tello chiếm **>80–90%** tổng độ trễ end-to-end ([AirSwarm, arXiv:2503.06890v1](https://arxiv.org/html/2503.06890v1)). Tuy nhiên, nếu lập trình sai (dùng `cv2.VideoCapture` mặc định không xả buffer, hoặc để `avdec_h264` chạy đa luồng frame-threading), độ trễ cục bộ trên Pi 5 sẽ phình lên **300–800+ ms**.
3. **Thực tế giải mã video trên Raspberry Pi 5:** Khác với Pi 4, chip `BCM2712` trên **Pi 5 đã loại bỏ hoàn toàn bộ giải mã phần cứng H.264** ([Official BCM2712 Docs](https://www.raspberrypi.com/documentation/computers/processors.html#bcm2712), [homebridge-unifi-protect #1318](https://github.com/hjdhjd/homebridge-unifi-protect/issues/1318)). Mọi giải mã H.264 đều chạy phần mềm trên 4 nhân ARM Cortex-A76 (`avdec_h264 max-threads=1` hoặc `PyAV`), nhưng nhờ băng thông thấp của `960×720@30fps` (~20.7M px/s), mức tiêu thụ CPU vẫn rất vừa phải (~10–20% tổng tải) nếu được tản nhiệt chủ động.
4. **Cảnh báo hạ tầng Hailo trên Pi 5:** Kho lưu trữ cũ `hailo-ai/hailo-rpi5-examples` đã chính thức **bị ngừng bảo trì (`Outdated Repository`)**, thay thế bằng [`hailo-ai/hailo-apps`](https://github.com/hailo-ai/hailo-apps). Bắt buộc phải bật **PCIe Gen 3 x1** (`dtparam=pciex1_gen=3` — tăng gần gấp đôi tốc độ so với Gen 2 mặc định) và lưu ý pipeline `udp://` có sẵn trong `hailo-apps` mặc định ép dùng `rtph264depay` (sẽ **treo** khi nối vào luồng Annex-B thô của Tello).
5. **Chiến lược Detection + Tracking tối ưu:** Với Hailo-8L, `YOLOv8s` đạt **~49.5 FPS E2E (~20.2 ms)** và `YOLOv8n` đạt **~72.7 FPS E2E (~13.8 ms)** trên Pi 5 với dữ liệu UAV thực ([hailo-uav-tracker](https://github.com/pierrosimonestd-cpu/hailo-uav-tracker)), dư sức xử lý trọn vẹn 30 fps từ Tello. Do đó **không cần dùng KCF/CSRT để bỏ qua frame detection**. Lựa chọn chuẩn mực nhất là **Tracking-by-Detection**: khởi đầu bằng **ByteTrack** (có hạ ngưỡng NMS trên HEF xuống `0.10–0.15` để nuôi Stage-2), sau đó benchmark thực nghiệm nâng cấp lên **OC-SORT** (chống trôi Kalman khi che khuất) và **BoT-SORT không ReID (`with_reid=False`)** với **Camera Motion Compensation (CMC) có cổng kiểm soát (gated downscaled `sparseOptFlow`)**.
6. **Không mặc định CMC luôn tốt hơn:** CMC dạng affine 2D (`estimateAffinePartial2D`) giúp giảm mạnh lỗi nhảy ID khi drone quay yaw/jitter trên nền có chi tiết, nhưng **phản tác dụng nặng** khi mục tiêu chiếm >40% khung hình, bay thấp có thị sai 3D mạnh, nền phẳng thiếu texture hoặc ảnh nhòe chuyển động. Bắt buộc phải đánh giá ablation thực nghiệm trên bộ video Tello thu thực tế.

---

## 2. DJI Tello SDK Analysis

### 2.1. Phân biệt Tello tiêu chuẩn (`TLW004`) vs. Tello EDU vs. RoboMaster TT

Một sai lầm phổ biến trong các dự án Tello là áp dụng tài liệu SDK 2.0/3.0 cho Tello bản thường. Đối chiếu tài liệu chính thức ([Tello User Manual v1.4](https://dl-cdn.ryzerobotics.com/downloads/tello/Tello%20User%20Manual%20v1.4.pdf), [Tello SDK 1.3 PDF](https://dl-cdn.ryzerobotics.com/downloads/tello/20180910/Tello%20SDK%20Documentation%20EN_1.3.pdf), [Tello SDK 2.0 User Guide](https://dl-cdn.ryzerobotics.com/downloads/Tello/Tello%20SDK%202.0%20User%20Guide.pdf)) và các báo cáo thực nghiệm từ firmware `01.04.92.01` ([DJITelloPy #71](https://github.com/damiafuentes/DJITelloPy/issues/71), [#218](https://github.com/damiafuentes/DJITelloPy/issues/218), [#219](https://github.com/damiafuentes/DJITelloPy/issues/219), [marklauter/TelloAPI-SDK-2.0](https://github.com/marklauter/TelloAPI-SDK-2.0)) cho thấy:

| Hạng mục / Nhóm lệnh | **Tello Tiêu chuẩn (`TLW004` / SDK 1.3)** | **Tello EDU (`SDK 2.0`)** | **RoboMaster TT (`SDK 3.0`)** |
| :--- | :--- | :--- | :--- |
| **Chế độ mạng Wi-Fi** | **Chỉ chạy Access Point (`192.168.10.1`)**, 2.4 GHz. Không thể nối vào router chung (`ap` trả về `unknown command`). | Hỗ trợ `ap ssid pass` (Station mode / bay bầy đàn). | Giống EDU + ESP32 mở rộng. |
| **Lệnh cấu hình Video** | Chỉ có `streamon` / `streamoff`. **KHÔNG hỗ trợ** `setbitrate`, `setfps`, `setresolution`, `downvision`, `port`. | Không có `setfps`/`downvision` trên đời EDU đầu; có Mission Pad `mon`/`moff`. | Hỗ trợ đầy đủ `setbitrate`, `setfps`, `setresolution`, `downvision`, `port`. |
| **Làm mát tĩnh / An toàn** | **Không có `motoron`/`motoroff`** (dễ quá nhiệt khi chạy bench test trên bàn). Timeout tự hạ cánh sau **15 giây** không nhận lệnh khi đang bay. | Không có `motoron`. | Có `motoron` (quay chậm tản nhiệt), `throwfly`. |
| **Lệnh đọc trạng thái** | `speed?`, `battery?`, `time?`, `height?`, `temp?`, `attitude?`, `baro?`, `acceleration?`, `tof?`, `wifi?`. | Thêm `sdk?`, `sn?` (bỏ `baro?` khỏi tài liệu 2.0). | Thêm `hardware?`, `EXT`. |
| **Chuỗi Telemetry (`UDP 8890`)** | `pitch;roll;yaw;vgx;vgy;vgz;templ;temph;tof;h;bat;baro;time;agx;agy;agz;` (~10 Hz). | Thêm tiền tố `mid;x;y;z;mpry;` (Mission Pad). | Giống EDU, chuẩn hóa đơn vị `baro` là mét. |

> [!WARNING]
> **Các lỗi tài liệu chính thức & Sai lệch đơn vị cần lưu ý trong code**
> 1. **Đơn vị vận tốc `vgx, vgy, vgz`:** Tài liệu SDK 1.3/2.0 ghi thiếu rõ ràng hoặc ghi `cm/s`, nhưng đo thực nghiệm trên firmware thật ([DJITelloPy #96](https://github.com/damiafuentes/DJITelloPy/issues/96)) khi bay `50 cm/s` cho giá trị `~5–7`, tức là **decimeter/giây (`dm/s` = `10 cm/s`)**. Bắt buộc hiệu chuẩn thực nghiệm đơn vị trước khi dùng trong bộ ước lượng trạng thái.
> 2. **Đơn vị khí áp kế `baro`:** Xung đột giữa mét (`m`) và `cm` giữa các bản SDK; `DJITelloPy` tự nhân `100` ([`tello.py` L395–402](https://github.com/damiafuentes/DJITelloPy/blob/master/djitellopy/tello.py)) trong khi gói Wireshark của firmware `01.04.92.01` trả về `baro:136.50` khi nằm đất ([DJITelloPy #71](https://github.com/damiafuentes/DJITelloPy/issues/71)). Chỉ nên dùng `baro` làm độ lệch tương đối so với thời điểm khởi động.
> 3. **Lỗi in thiếu dấu `:` trong PDF:** Cả SDK 1.3 & 2.0 in `vgy%d` nhưng firmware thực tế phát `vgy:%d`.
> 4. **Mô hình Server Inbound:** Cổng `8890` (state) và `11111` (video) là các gói UDP **từ Tello đẩy chủ động vào `0.0.0.0` của Pi 5** (không phải gói phản hồi trên socket `8889`). Do đó firewall (`ufw`/`nftables`) hoặc Docker NAT bridge mặc định sẽ chặn im lặng cả telemetry lẫn video dù `command` → `ok` vẫn hoạt động ([StackOverflow #64160370](https://stackoverflow.com/questions/64160370/unable-to-receive-v%C3%ADdeo-stream-from-tello-drone), [DJITelloPy #244](https://github.com/damiafuentes/DJITelloPy/issues/244)).

### 2.2. Kiến trúc 3 kênh UDP & Khả năng nhận đồng thời Video + Telemetry

Tello sử dụng **3 socket UDP hoàn toàn độc lập** trên IP `192.168.10.1` ([Tello SDK 1.3](https://dl-cdn.ryzerobotics.com/downloads/tello/20180910/Tello%20SDK%20Documentation%20EN_1.3.pdf)):
1. **Command & ACK (`UDP 8889`):** Host gửi `command` → nhận `ok` để vào chế độ SDK; sau đó gửi `streamon` để bật luồng video. Kênh này chạy theo mô hình **blocking** (không có hàng đợi nội bộ: gửi lệnh tiếp theo khi lệnh trước chưa ACK sẽ bị từ chối hoặc treo). Trong dự án nghiên cứu này (không bay tự động), kênh `8889` chỉ dùng cho khởi tạo (`command`, `streamon`), giữ kết nối / truy vấn trạng thái an toàn (`battery?` / `keepalive`) và `streamoff`.
2. **State Telemetry (`UDP 8890`):** Bắt đầu đẩy chuỗi ASCII ở tần số **~10 Hz** ngay sau khi `command` được chấp nhận. Chứa `pitch, roll, yaw` (°), `tof` (cm — cảm biến hồng ngoại hướng xuống, tin cậy thực tế ~0.3–3 m), `h` (cm — độ cao hợp nhất), `templ/temph` (°C — cực kỳ quan trọng để giám sát quá nhiệt phần cứng Tello), `bat` (%).
3. **Video Stream (`UDP 11111`):** Bắt đầu đẩy luồng thô **H.264 Annex-B** (`YUV420p`) ngay sau `streamon`.

**Kết luận về đồng thời hóa:** Hoàn toàn có thể nhận đồng thời **Video (`11111`) + Telemetry (`8890`) + Lệnh kiểm tra/keepalive (`8889`)** bằng mô hình đa luồng tách biệt 3 socket trên Raspberry Pi 5 mà không gây xung đột.

### 2.3. Đặc tả Luồng Video H.264 UDP (`11111`) & Bẫy Giao thức

Qua phân tích mã nguồn [`clydemcqueen/tello_ros` (`video_socket.cpp`)](https://github.com/clydemcqueen/tello_ros/blob/master/tello_driver/src/video_socket.cpp) và [`robagar/tello-asyncio`](https://github.com/robagar/tello-asyncio):
- **Độ phân giải thực tế:** **`960×720` (tỷ lệ 4:3)** trên Tello thường qua `UDP 11111` (lưu ý: `1280×720` chỉ có khi ghi vào điện thoại qua app DJI hoặc bật chế độ zoom ở giao thức nhị phân `TelloPy`; còn docstring của `DJITelloPy` dòng 917 ghi `1080x720` là sai).
- **Cấu trúc đóng gói UDP:** Mỗi frame H.264 được cắt thành các gói UDP đúng **`1460 bytes`**; gói cuối cùng kết thúc một Access Unit luôn có độ dài **nhỏ hơn `1460 bytes`**.
  - P-frame trung bình ~10 KB (~8 gói UDP).
  - Keyframe (IDR) ~35 KB (~25 gói UDP), **luôn đi ngay sau 1 gói SPS `8 bytes` và 1 gói PPS `13 bytes`**.
- **Bẫy chết người giữa cổng `11111` (SDK) và cổng `6038` (`TelloPy`):** Các thư viện dịch ngược giao thức nhị phân như `TelloPy` ([`video_stream.py`](https://github.com/hanyazou/TelloPy/blob/master/tellopy/_internal/video_stream.py)) phải cắt bỏ **2 byte header đầu gói** (`data[2:]`). Nhiều bài hướng dẫn GStreamer trên mạng ([SO #78573039](https://stackoverflow.com/questions/78573039/dji-tello-udp-video-stream-processing-using-gst-launch)) chép nhầm `skip-first-bytes=2` vào pipeline cổng `11111` làm hỏng mã khởi đầu NAL (`00 00 00 01`). Ngược lại, nếu thiếu phần tử `h264parse` trong GStreamer, ảnh sẽ bị nhòe/xanh ở cạnh dưới.

### 2.4. Giao tiếp Wi-Fi trên Raspberry Pi 5 (Raspberry Pi OS Bookworm / Trixie)

Raspberry Pi OS hiện đại đã loại bỏ `dhcpcd` và file `/etc/wpa_supplicant/wpa_supplicant.conf` cũ để chuyển sang **NetworkManager** ([Official RPi Networking Docs](https://www.raspberrypi.com/documentation/computers/configuration.html#networking)). Khi kết nối Pi 5 với Tello AP (`TELLO-XXXXXX`, 2.4 GHz), có **4 vấn đề thực tế nghiêm trọng**:

1. **Mất SSH/Internet khi nối `wlan0` vào Tello:** Vì Tello `TLW004` chỉ là AP cô lập, cần cấp mạng phát triển/SSH cho Pi 5 qua **Ethernet (`eth0`)** hoặc **USB Wi-Fi adapter thứ hai (`wlan1`, ưu tiên 5 GHz)** để giữ `wlan0` (2.4 GHz) dành riêng cho Tello ([erviveksoni/raspberrypi-controlled-tello](https://github.com/erviveksoni/raspberrypi-controlled-tello)).
2. **Tiết kiệm điện Wi-Fi (`Power save: on`) gây jitter UDP:** Phải tắt vĩnh viễn theo profile NetworkManager ([Pi Power Management Guide](https://www.thedigitalpictureframe.com/how-to-permanently-disable-wifi-power-management-on-raspberry-pi/)):
   ```bash
   sudo nmcli connection modify "<TELLO_PROFILE>" wifi.powersave 2
   sudo systemctl restart NetworkManager
   iw dev wlan0 get power_save   # Kiểm tra: Power save: off
   ```
3. **Lỗi treo driver `brcmfmac` do `NetworkManager 1.52.1` tự quét nền (`bgscan`):** Khi cường độ tín hiệu xuống dưới `-70 dBm`, NM `1.52.1` tự ép chạy `bgscan` mỗi 30 giây làm cạn bộ nhớ firmware Broadcom và sập `wpa_supplicant` (`Name owner lost`) ([Industrial Monitor Direct KB](https://industrialmonitordirect.com/blogs/knowledgebase/raspberry-pi-networkmanager-wi-fi-drops-fix)). Bắt buộc tắt MAC randomization (`wifi.scan-rand-mac-address=no`) và tắt `bgscan` trong `/etc/NetworkManager/conf.d/`, hoặc xử lý lỗi kernel `-52` (`options brcmfmac feature_disable=0x82000` — [RPi SE #148665](https://raspberrypi.stackexchange.com/questions/148665/raspberry-pi4-arch-linux-wifi-fail-brcmfmac-issue)).
4. **Suy giảm liên kết đột ngột do nhiễu động cơ (Airborne EMI Collapse):** Nghiên cứu thực nghiệm trên 31 chuyến bay Tello ([arXiv:2609.25511v1](https://arxiv.org/html/2609.25511v1)) chứng minh cùng một phòng đại học có nhiều AP 2.4 GHz: **test trên bàn (bench) đạt `21.8 fps`, `0` lần rớt mạng**, nhưng **khi bay thực tế tụt xuống `8.4 fps` với `48` lần mất kết nối** do nhiễu điện từ động cơ chổi than, dòng xả tăng cao và góc xoay anten. Điều này bắt buộc Module 6 (Safety Supervisor) phải kiểm tra tuổi frame và trạng thái kết nối liên tục.

### 2.5. Kiểm toán mã nguồn `DJITelloPy` & So sánh Thư viện Python

Kiểm toán trực tiếp mã nguồn [`damiafuentes/DJITelloPy` (`tello.py`)](https://github.com/damiafuentes/DJITelloPy/blob/master/djitellopy/tello.py) (1,494 sao, bản PyPI `2.5.0` từ 06/2023, commit mới nhất `2025-01-27`) phát hiện **4 lỗi kỹ thuật nghiêm trọng ảnh hưởng trực tiếp đến pipeline real-time**:

1. **Nút thắt Pillow & Đảo kênh màu RGB/BGR (`tello.py` L1086–1091):** `BackgroundFrameRead` dùng `np.array(frame.to_image())` — chuyển đổi qua PIL Image vừa gây overhead CPU/GC, vừa xuất ra **RGB24** (trong khi OpenCV mặc định BGR, gây sai màu nếu truyền thẳng sang `cv2.imshow` hoặc `VideoWriter`). Đồng thời `av.open("udp://@0.0.0.0:11111")` **không truyền cờ giảm trễ** (`fflags=nobuffer`, `flags=low_delay`).
2. **Lỗi treo hàm `stop()` (`tello.py` L1093–1095, L1125–1129):** `container.close()` nằm *bên trong* vòng lặp `for frame in self.container.decode()`. Nếu luồng UDP Tello bị mất gói/đóng băng, luồng decode chặn vĩnh viễn và `stop()` không thể thoát sạch.
3. **Lỗi tính thời gian chờ giữa các lệnh (`tello.py` L445–448):** Code viết `if diff < self.TIME_BTW_COMMANDS: time.sleep(diff)` — ngủ đúng bằng `diff` thay vì `TIME_BTW_COMMANDS - diff`!
4. **Xung đột gói `av` (PyAV) trên ARM64:** `djitellopy==2.5.0` không khóa phiên bản `av`. Bản PyPI `av==19.0.2` có wheel `aarch64` nhưng yêu cầu Python `>= 3.12` (Pi OS Trixie); nếu dùng Pi OS Bookworm (Python 3.11) phải cài bản `av` thấp hơn hoặc tự biên dịch. Ngoài ra khởi tạo ban đầu trả về ảnh rỗng `300×400×3` cho tới khi keyframe đầu tiên giải mã xong ([DJITelloPy #232](https://github.com/damiafuentes/DJITelloPy/issues/232)).

**Đánh giá lựa chọn thư viện & GStreamer vs. OpenCV:**

| Tiêu chí | **`DJITelloPy` (mặc định)** | **Custom UDP Control + `GStreamer` (`PyGObject`)** | **Custom UDP Control + `PyAV` Low-Delay** | **`OpenCV VideoCapture("udp://...")`** |
| :--- | :--- | :--- | :--- | :--- |
| **Kiểm soát Latency & Drop** | Kém (PIL copy, không `nobuffer`, treo `stop()`). | **Tốt nhất & xác định (deterministic):** `appsink drop=true max-buffers=1 sync=false`, `avdec_h264 max-threads=1`. | **Rất tốt:** `fflags=nobuffer`, `flags=low_delay`, `to_ndarray(format="rgb24")` + `LatestFrameBuffer`. | **Kém nhất:** `CAP_PROP_BUFFERSIZE` bị FFmpeg/GStreamer bỏ qua ([opencv #23430](https://github.com/opencv/opencv/issues/23430)), dồn trễ 300–800+ ms. |
| **Khả năng phục hồi mất gói UDP** | Trung bình–Kém (dễ dính `ExitError` / treo decode). | **Cao:** `h264parse` tự đồng bộ lại ranh giới NAL Annex-B sau khi mất gói. | **Trung bình–Cao** (cần `overrun_nonfatal=1` + watchdog tự kết nối lại). | **Kém:** Hay treo im lặng khi dòng H.264 lỗi ([opencv #25889](https://github.com/opencv/opencv/issues/25889)). |
| **Tích hợp HailoRT trên Pi 5** | Phải viết lại lớp video reader. | **Tối ưu nhất:** Xuất trực tiếp định dạng `RGB` cho HailoRT Python Async **hoặc** chạy trọn gói C++ (`hailonet` / `hailofilter` / `hailotracker`). | **Tốt:** Thuần Python trong `venv`, xuất thẳng `rgb24` vào `HailoRT` Async. | Kém: `pip install opencv-python` **KHÔNG** biên dịch `WITH_GSTREAMER=ON`; phải chuyển BGR→RGB thừa. |
| **Khuyến nghị sử dụng** | Chỉ dùng phần gửi lệnh SDK (`8889`) hoặc thay thế hẳn bằng socket UDP mỏng (~150 dòng) theo thiết kế [`tello-asyncio`](https://github.com/robagar/tello-asyncio). | **PHƯƠNG ÁN CHÍNH cho Video Receiver** (cài `apt install python3-gi gstreamer1.0-libav`). | **PHƯƠNG ÁN DỰ PHÒNG 1** nếu muốn thuần Python `venv` không phụ thuộc `gi`. | **Không khuyến nghị** cho Tello UDP H.264. |

---

## 3. Raspberry Pi 5 + Hailo Architecture

### 3.1. Phần cứng Pi 5 (`BCM2712`) & Dòng bo mạch Hailo AI HAT+

| Bo mạch | Chip NPU | Hiệu năng định mức | RAM riêng trên NPU | Kết nối PCIe trên Pi 5 | Tình trạng & Ghi chú |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **Raspberry Pi AI Kit** | Hailo-8L (M.2 2242 + M.2 HAT+) | 13 TOPS (INT8) | Không (dùng RAM Pi 5) | Mặc định Gen 2 (5 GT/s) — **phải bật tay Gen 3** | Đã ngừng sản xuất (vẫn hỗ trợ phần mềm). |
| **Raspberry Pi AI HAT+ (13T)** | Hailo-8L (hàn trực tiếp) | 13 TOPS (INT8) | Không (dùng RAM Pi 5) | Tự động cấu hình PCIe Gen 3 qua EEPROM | Đang bán (\$70) — **đủ tải 720p@30fps đơn luồng**. |
| **Raspberry Pi AI HAT+ (26T)** | Hailo-8 (hàn trực tiếp) | 26 TOPS (INT8) | Không (dùng RAM Pi 5) | Tự động cấu hình PCIe Gen 3 qua EEPROM | Đang bán (\$110) — **cần thiết nếu chạy Tiling/SAHI hoặc YOLOv8m/11s**. |
| **Raspberry Pi AI HAT+ 2** | Hailo-10H | 40 TOPS (INT4) | 8 GB LPDDR4X riêng | Tự động cấu hình PCIe Gen 3 | Đang bán (\$200) — dùng gói `hailo-h10-all` (khác nhánh v5.x, hướng tới LLM/VLM). |

### 3.2. Các giới hạn kiến trúc cốt lõi trên Pi 5 + Hailo-8/8L

1. **Giới hạn PCIe 1 làn (`x1`) của Raspberry Pi 5:** Dù chip Hailo-8/8L hỗ trợ PCIe Gen 3 **x4**, chân FPC của Pi 5 chỉ có **1 làn (`x1`)**. Với mã hóa 128b/130b ở 8 GT/s, băng thông lý thuyết một chiều tối đa là `~7.877 Gbit/s (~984.6 MB/s)` ([RPi PCIe Docs](https://raw.githubusercontent.com/raspberrypi/documentation/master/documentation/asciidoc/computers/raspberry-pi/pcie.adoc)). Nếu quên bật `dtparam=pciex1_gen=3` (hoặc dùng bo chuyển 2 khe M.2 chip switch `ASM1182e` khóa ở Gen 2 — [Hailo Forum #746](https://community.hailo.ai/t/raspberry-pi-5-with-hailo-8l-benchmark/746)), tốc độ `YOLOv8s` giảm gần một nửa (`80.7 FPS → 41.8 FPS`, [DataRoot Labs](https://datarootlabs.com/benchmarks/hardware/hailo-8l)).
2. **Không có bộ giải mã phần cứng H.264:** `BCM2712` chỉ có bộ giải mã phần cứng HEVC/H.265 (`rpi_hevc_dec` tại `/dev/video19`). Tuy `ffmpeg -decoders` vẫn liệt kê `h264_v4l2m2m` do cờ biên dịch chung cho ARM Linux, nhưng phần cứng này **không tồn tại trên Pi 5** ([motioneye #3344](https://github.com/motioneye-project/motioneye/issues/3344), [frigate #18431](https://github.com/blakeblackshear/frigate/discussions/18431)). Giải mã H.264 hoàn toàn chạy bằng CPU Cortex-A76 + NEON (`1080p24` tốn ~10–20% CPU, `1080p60` tốn ~50–60% CPU theo [Official BCM2712 Docs](https://www.raspberrypi.com/documentation/computers/processors.html#bcm2712); suy luận cho Tello `960×720@30fps` chỉ tốn ~10–15% tổng tải CPU 4 nhân).
3. **Phân nhánh phần mềm HailoRT & DFC:**
   - **Hailo-8 / Hailo-8L** sử dụng gói `hailo-all` (nhánh **`hailo8`**, HailoRT `4.23.0` / TAPPAS `4.24.0`, `hailo_model_zoo` **`v2.20.0`**). Nhánh `master` (`v5.5.0`) trên GitHub hiện phục vụ Hailo-10/15 — không được cài nhầm phiên bản ([hailo-ai/hailort](https://github.com/hailo-ai/hailort), [hailo-ai/hailo_model_zoo](https://github.com/hailo-ai/hailo_model_zoo)).
   - **Dataflow Compiler (DFC)** để biên dịch mô hình custom (`.onnx` → `.har` → `.hef`) **chỉ chạy trên máy chủ Linux `x86_64`** (cần GPU để chạy tối ưu lượng tử hóa `optimization_level > 0` / AdaRound), **không thể biên dịch `.hef` trực tiếp trên Raspberry Pi 5 ARM64**.
   - **Lỗi kích thước trang nhớ 16 KB (16 KB Kernel Page Size):** Trên kernel Pi 5 mặc định trang 16 KB, HailoRT có thể báo lỗi `max_desc_page_size given 16384 is bigger than hw max desc page size 4096`. Khắc phục bằng `options hailo_pci force_desc_page_size=4096` trong `/etc/modprobe.d/hailo_pci.conf`.
   - **Lỗi ABI NumPy 2.x trên `HailoRT 4.23.0` (`aarch64`):** `set_buffer()` bị lỗi gửi `0 bytes` với NumPy 2.x ([Hailo Forum #19377](https://community.hailo.ai/t/infermodel-set-buffer-always-sends-0-bytes-on-raspberry-pi-5-aarch64-hailort-4-23-0/19377)) — **bắt buộc khóa `numpy==1.26.4`**.
4. **Nguồn điện & Tản nhiệt bắt buộc:**
   - **Nguồn 5V / 5A (27W USB-PD):** Bắt buộc để tránh tụt áp (`under-voltage`) gây rớt PCIe hoặc hạ xung ARM khi Wi-Fi TX + CPU H.264 decode + Hailo-8L chạy đồng thời ([RPi Power Supplies Docs](https://raw.githubusercontent.com/raspberrypi/documentation/master/documentation/asciidoc/computers/raspberry-pi/power-supplies.adoc)).
   - **Tản nhiệt chủ động (Official Raspberry Pi Active Cooler):** Pi 5 không có quạt đạt `85°C` và bóp xung từ `2.4 GHz → 1.5 GHz` (mất 37.5% xung nhịp) chỉ sau vài chục giây tải nặng; với Active Cooler lắp dưới HAT+, nhiệt độ ổn định ở **`~64°C`**, giữ hoàn toàn dưới ngưỡng throttle `80°C` ([RPi Heating & Cooling Blog](https://www.raspberrypi.com/news/heating-and-cooling-raspberry-pi-5/), [AI Kit Docs](https://raw.githubusercontent.com/raspberrypi/documentation/master/documentation/asciidoc/accessories/ai-kit/about.adoc)).
   - **Mức tiêu thụ đo thực tế (Sixfab Pi 5 8GB + AI HAT+):** Toàn hệ thống Pi 5 + Hailo-8L tiêu thụ trung bình **`6.08 W`** (`33–47°C`); Pi 5 + Hailo-8 là **`6.53 W`** (`39–51°C`). Nghiên cứu RootDown ([arXiv:2610.32275](https://arxiv.org/abs/2610.32275)) đo toàn hệ thống Pi 5 16GB + Hailo-8 + SSD + webcam chạy `YOLO11s` 30 FPS liên tục tiêu thụ **`8.29 W`** (`272.9 mJ/frame`).

---

## 4. Object Detection Research

### 4.1. Thực tế triển khai YOLOv5, YOLOv8, YOLOv11 và YOLO26 trên Hailo-8 / Hailo-8L

Kho [`hailo_model_zoo` v2.20.0](https://github.com/hailo-ai/hailo_model_zoo) cung cấp **62 file HEF nhận diện vật thể COCO biên dịch sẵn** cho cả Hailo-8 và Hailo-8L. Tuy nhiên, cần phân biệt rạch ròi giữa **FPS tổng hợp trên máy x86 PCIe x4 của Hailo (`hw_only`)** và **hiệu năng đo thực tế trên Raspberry Pi 5 PCIe Gen 3 x1**:

#### Bảng A: Tham chiếu chính thức Hailo Model Zoo `v2.20.0` (640×640 INT8, đo trên x86 PCIe x2/x4 — CHỈ ĐỂ THAM KHẢO TƯƠNG ĐỐI)

| Mô hình | mAP COCO (FP32 → INT8) | Hailo-8L `hw_only` FPS (BS=1 / BS=8) | Hailo-8 `hw_only` FPS (BS=1 / BS=8) | Cơ chế NMS |
| :--- | :---: | :---: | :---: | :--- |
| `yolov5s` | 35.3 → 34.0 | 124 / 243 | 543 / 543 | HailoRT C++ CPU NMS |
| `yolov5m6_6.1` (`1280×1280`) | 50.7 → 49.4 | 21.7 / 29.7 | 32.7 / 50.0 | HailoRT C++ CPU NMS |
| `yolov8n` | 37.0 → 36.4 | 201 / 437 | 1,036 / 1,036 | HailoRT C++ CPU NMS |
| `yolov8s` | 44.6 → 43.9 | 110 / 208 | 491 / 491 | HailoRT C++ CPU NMS |
| `yolov8m` | 49.9 → 49.2 | 50.7 / 87.0 | 66.9 / 149 | HailoRT C++ CPU NMS |
| `yolov11n` | 39.0 → 37.5 | 157 / 370 | 185 / 541 | HailoRT C++ CPU NMS |
| `yolov11s` | 46.3 → 45.1 | 91.9 / 190 | 111 / 303 | HailoRT C++ CPU NMS |
| `yolov11m` | 51.1 → 49.9 | 35.3 / 57.8 | 50.2 / 102 | HailoRT C++ CPU NMS |
| `yolo26n` | 40.0 → 38.4 | 111 / 255 | 154 / 427 | **Không dùng Hailo NMS** (6 raw tensor `a16_w16`, decode NumPy/ONNXRT) |
| `yolo26s` | 47.5 → 45.3 | 66.5 / 147 | 97.8 / 263 | **Không dùng Hailo NMS** (6 raw tensor `a16_w16`) |
| `yolo26m` | 52.3 → 50.6 | 28.6 / 47.1 | 48.6 / 95.2 | **Không dùng Hailo NMS** (6 raw tensor `a16_w16`) |

#### Bảng B: Kết quả đo THỰC TẾ trên Raspberry Pi 5 + Hailo-8L / Hailo-8 (Đa chiều — KHÔNG chỉ có FPS)

| Nguồn & Cấu hình phần cứng | Mô hình (640×640 INT8) | Inference Latency (ms) | E2E / Pipeline Latency (ms) | FPS Thực tế trên Pi 5 | Độ chính xác / CPU / RAM ghi nhận |
| :--- | :--- | :---: | :---: | :---: | :--- |
| [`hailo-uav-tracker`](https://github.com/pierrosimonestd-cpu/hailo-uav-tracker) (Pi 5 4GB + **H8L**, 80 frame UAV thực) | `yolov8n` | **13.6 ms** | **13.8 ms** (p95: `14.0`, p99: `14.2`) | **72.7 FPS** | Postproc C++ NMS chỉ thêm **+0.2 ms**. So với Pi 5 CPU ONNX INT8: `75.0 ms` (13.3 FPS). |
| [`hailo-uav-tracker`](https://github.com/pierrosimonestd-cpu/hailo-uav-tracker) (Pi 5 4GB + **H8L**, UAV thực) | `yolov8s` | **19.9 ms** | **20.2 ms** (p95: `22.8`, p99: `23.0`) | **49.5 FPS** | Postproc C++ NMS thêm **+0.3 ms**. Sai số bám góc DUT Anti-UAV `0.65°` (vs `1.41°` CPU FP32). |
| [`aaronk2001/yolov8-hailo-pi5`](https://github.com/aaronk2001/yolov8-hailo-pi5) (Pi 5 16GB + **H8L**, HailoRT 4.23) | `yolov8n` (synthetic) | **6.91 ms** (p50 `6.84`, p95 `7.31`, p99 `7.95`) | — | **144.74 FPS** (activate 1 lần) vs `80.99` (mỗi frame) | Chứng minh lỗi kiến trúc gọi `network_group.activate()` mỗi frame làm mất gần nửa tốc độ. |
| **RootDown** ([arXiv:2610.32275](https://arxiv.org/abs/2610.32275), Pi 5 + **H8 / H8L**, 500 frames) | `YOLO11 n/s/m/l` | **H8:** `10 / 19 / 41 / 47 ms`<br>**H8L:** `13 / 26 / 44 / 70 ms` | — | *(suy ra `1000/ms`: H8L `~76.9 / 38.5 / 22.7 / 14.3`)* | `YOLO11l` mAP custom: `58.7%` (H8), `56.2%` (H8L) vs `56.9%` PyTorch. CPU FP32 mất `287–1961 ms`. |
| [`DanielDubinsky/yolo26_hailo`](https://github.com/DanielDubinsky/yolo26_hailo) (Pi 5 + **H8L**, COCO val2017) | `YOLO26 n/s/m/l` | — | — | **86.5 / 37.5 / 23.4 / 17.9 FPS** (E2E) | COCO INT8 mAP: **0.371 / 0.424 / 0.441 / 0.473** (so với FP32: `0.402 / 0.477 / 0.525 / 0.541` — suy hao mAP nặng hơn YOLOv8 trên `s/m/l`). |
| [`MatinRafiei/pi5-hailo-yolo-tracker`](https://github.com/MatinRafiei/pi5-hailo-yolo-tracker) (Pi 5 + **H8L**) | `YOLO26n` | **~20 ms** (Python) / **~15–16 ms** (C++) | — | **50 FPS** (Py) / **62–67 FPS** (C++) | Chạy kèm BoT-SORT + EMA trên Pi 5, luồng USB giới hạn ở 30 FPS. |
| **DataRoot Labs / Seeed** ([datarootlabs.com](https://datarootlabs.com/benchmarks/hardware/hailo-8l), Pi 5 + **H8L**) | `yolov8s` (GStreamer) | — | — | **80.7 FPS** (Gen3, BS=1) / **41.8 FPS** (Gen2, BS=1) | Bật `dtparam=pciex1_gen=3` tăng **1.93×** thông lượng thực. |
| **Sixfab** (Pi 5 8GB + **H8L / H8**, HailoRT 4.23, `snowboard.mp4`) | `YOLO26n` | — | — | **20.23 FPS** (H8L Async E2E) vs `78.5 FPS` (NPU Async) | **CPU trung bình:** `25.9%` (H8L) / `28.2%` (H8). **RAM tiến trình:** `27.1–28.0 MB` (sync), thêm `+22–37 MB` khi chạy async 8-in-flight. Chứng minh **pipeline decode/CPU phía host** mới là trần thực sự trên video đơn luồng nếu không tối ưu! |

**Đánh giá riêng về YOLO26 trên Hailo:** YOLO26 đã có HEF chính thức trong `v2.20.0` và repo cộng đồng (`DanielDubinsky/yolo26_hailo`), dùng đầu xuất NMS-free. Tuy nhiên vì nhạy cảm với lượng tử hóa INT8 nên phải giữ một số lớp ở **`a16_w16` (16-bit)**, **bỏ qua HailoRT C++ NMS** để xuất 6 raw tensor giải mã bằng NumPy/ONNXRT, và trên COCO val2017 bị sụt mAP INT8 mạnh hơn (`yolo26s`: `47.7 → 42.4`, mất `5.3` điểm so với `yolov8s`: `44.6 → 43.9`, chỉ mất `0.7` điểm). Do đó, **`YOLOv8s` (hoặc `YOLOv11s` trên Hailo-8)** ổn định, trưởng thành và có tỷ lệ độ chính xác/độ trễ tốt hơn cho giai đoạn triển khai chính; `YOLO26n` nên giữ ở vai trò benchmark phụ.

### 4.2. Chi tiết Tiền xử lý, Hậu xử lý & Các bẫy kỹ thuật Hailo

1. **Chuẩn hóa (Normalization) chạy TRONG chip Hailo:** Các file `.alls` của Hailo Model Zoo biên dịch `normalization([0,0,0], [255,255,255])` trực tiếp vào lớp đầu vào NPU ([`yolov8n.alls`](https://raw.githubusercontent.com/hailo-ai/hailo_model_zoo/master/hailo_model_zoo/cfg/alls/generic/yolov8n.alls), [Hailo Forum #15240](https://community.hailo.ai/t/how-does-normalization-differ-from-pytorch-normalization/15240)). Luôn gửi tensor **`UINT8` `NHWC` `RGB`** (`640×640×3 = 1.23 MB`). Tuyệt đối **không chia `/255.0` sang `FLOAT32` trên CPU Pi 5** (vừa tốn CPU, vừa tăng 4× lưu lượng PCIe lên `4.92 MB/frame`).
2. **NMS chạy trên CPU bên trong C++ HailoRT (không phải trên lõi neural):** Các HEF YOLO tiêu chuẩn cấu hình `nms_postprocess(..., engine=cpu)` — chạy C++ tốc độ cực nhanh (**~0.2–0.3 ms** trên Pi 5, [hailo-uav-tracker](https://github.com/pierrosimonestd-cpu/hailo-uav-tracker)). So sánh thực nghiệm tại [Hailo Forum #7411](https://community.hailo.ai/t/inference-performance-issue-of-hailo-8l-on-rpi5/7411) cho thấy giữ NMS trong HailoRT C++ đạt **`60 FPS @ 20–30% CPU`** so với viết NMS bằng Python/TF chỉ đạt **`30 FPS @ 60–70% CPU`**.
3. **Bẫy đảo trục tọa độ `[ymin, xmin, ymax, xmax]`:** Đầu ra `HAILO_NMS` có định dạng **`[ymin, xmin, ymax, xmax, score]`** chuẩn hóa `[0..1]` (ngược với `[x1, y1, x2, y2]` của Ultralytics!). Quên đổi trục sẽ làm bounding box lệch hoàn toàn.
4. **Bẫy dịch ID lớp (`+1`) khi biên dịch custom HEF:** Hailo NMS chèn lớp `0 = background`, làm ID lớp tùy chỉnh bị dịch `+1`. Ngoài ra khi xuất ONNX custom phải dùng **opset 13**, cắt node trước đầu DFL/concat và thêm `change_output_activation(..., sigmoid)` trong `.alls`.

### 4.3. Phát hiện Vật thể Nhỏ (Small Object Detection) từ góc nhìn Drone

- **Quy tắc tối thiểu `32 px` của kỹ sư Hailo:** Vật thể có cạnh ngắn nhất tại đầu vào NPU **dưới `20–24 px`** gần như không thể nhận diện ổn định; mục tiêu an toàn là **`>= 32 px`**.
- **Tính toán chính xác cho DJI Tello (`960×720`):** Khi letterbox `960×720 → 640×640` (tỷ lệ co $s = 640/960 = 2/3 \approx 0.667$, tạo vùng ảnh `640×480` + viền xám `80 px` trên/dưới), ngưỡng `32 px` ở đầu vào NPU tương ứng vật thể phải có kích thước tối thiểu **`~48 px`** trong ảnh gốc `960×720` (nếu dùng video `1280×720` zoom/recorded thì phải đạt **`~64 px`**).
- **4 kỹ thuật thực chiến cải thiện phát hiện mục tiêu ở xa trên Hailo:**
  1. **Chọn `INTER_AREA` khi thu nhỏ (Downscaling):** Nghiên cứu ablation trên ảnh UAV ([hailo-uav-tracker](https://github.com/pierrosimonestd-cpu/hailo-uav-tracker)) chứng minh `cv2.INTER_AREA` cải thiện `+0.0229 AP` (`+0.0236 AP_small`) ở tỷ lệ thu nhỏ 3:1 so với `INTER_LINEAR` nhờ chống răng cưa khử tần số cao.
  2. **Biên dịch HEF hình chữ nhật (Rectangular Input) khớp tỷ lệ Tello:** Thay vì `640×640` (lãng phí `25%` diện tích tính toán cho dải viền xám 160 dòng), biên dịch custom `yolov8s` / `yolov11s` ở **`960×736`** (bội số của stride 32, không cần thu nhỏ `960×720` chút nào!) giúp giữ nguyên 100% pixel gốc mà chỉ tốn ~1.7× số MACs so với `640×640` (nhẹ hơn nhiều so với `1280×1280` = 4× MACs).
  3. **Tiling / SAHI tích hợp sẵn trong `hailo-apps` (`hailo-tiling`):** Sử dụng cặp phần tử C++ `hailotilecropper` + `hailotileaggregator` chia khung hình thành các mảnh chồng lấn (ví dụ `2×2` không co ảnh) chạy theo batch trên Hailo rồi hợp nhất bằng NMS. Phù hợp nhất khi dùng **Hailo-8 (26 TOPS)** vì thông lượng tỷ lệ nghịch với số mảnh tile.
  4. **Mô hình chuyên biệt cho ảnh trên không (Aerial HEF & P2-Head):** `hailo-apps` đã đóng gói sẵn HEF **`hailo_yolov8n_4_classes_vga`** (`480×640`, `47.8` float mAP) và **`ssd_mobilenet_v1_visdrone`**. Nếu tự huấn luyện mô hình có thêm đầu **P2 (stride-4)** chuyên cho vật thể siêu nhỏ trên VisDrone, lưu ý **giới hạn cứng của Hailo NMS config là `max_stride = 32`** (cấu hình stride 64 sẽ làm `mAP@50` sụt về `0`).

### 4.4. Tích hợp Video UDP từ Tello thay vì Camera CSI trong `hailo-apps`

Kiểm tra trực tiếp mã nguồn [`gstreamer_helper_pipelines.py`](https://raw.githubusercontent.com/hailo-ai/hailo-apps/main/hailo_apps/python/core/gstreamer/gstreamer_helper_pipelines.py) trong `hailo-apps` cho thấy nhánh `udp://` đang **hardcode gói RTP**:
```text
udpsrc port={port} ! application/x-rtp, encoding-name=H264, payload=96 ! rtph264depay ! h264parse ! avdec_h264
```
Vì DJI Tello phát **H.264 Annex-B thô không có RTP header**, chạy thẳng `hailo-apps --input udp://0.0.0.0:11111` sẽ **treo vĩnh viễn**. Có **2 con đường tích hợp đã xác minh**:
- **Con đường 1 (Khuyến nghị cho hệ thống nghiên cứu module hóa):** Dùng GStreamer độc lập (`udpsrc ! video/x-h264,stream-format=byte-stream,alignment=nal ! h264parse ! avdec_h264 max-threads=1 ! videoconvert ! video/x-raw,format=RGB ! appsink drop=true max-buffers=1 sync=false`) đẩy frame vào `LatestFrameBuffer`, sau đó dùng **HailoRT Python Async API (`VDevice.create_infer_model().configure().run_async()`)** tách biệt hoàn toàn lớp Video, Detection, Tracking, CMC và Safety Supervisor.
- **Con đường 2 (Tối đa hóa C++ thuần GStreamer):** Vá hàm `SOURCE_PIPELINE()` của `hailo-apps` bỏ `application/x-rtp` và `rtph264depay`, dẫn thẳng vào `hailocropper ! hailonet ! hailofilter ! hailotracker ! appsink`. Ít tải CPU hơn nhưng khó chèn tùy biến CMC/OC-SORT/Safety Supervisor từng bước trong Python.

---

## 5. Object Tracking Algorithm Comparison

### 5.1. Phân biệt Bản chất các nhóm thuật toán Tracking

| Chiều phân loại | **Multi-Object Tracking (MOT — Detection-Based)** (`SORT`, `ByteTrack`, `OC-SORT`, `BoT-SORT`, `DeepSORT`) | **Single-Object Tracking (SOT — Motion/Patch-Based)** (`KCF`, `CSRT`, `TrackerNano`, `TrackerVit`) |
| :--- | :--- | :--- |
| **Cách định vị mục tiêu** | Detector (YOLO trên Hailo) phát hiện độc lập từng frame; Tracker trên CPU chỉ giải bài toán liên kết ID qua thời gian. | Khởi tạo từ 1 vùng ảnh (patch) ban đầu và tìm kiếm cục bộ vùng tương quan lớn nhất ở frame kế tiếp. |
| **Hiện tượng trôi (Drift)** | **Không có trôi ngoại hình (Zero appearance drift):** Mỗi frame đều bám lại tọa độ mới từ YOLO. | **Tích lũy trôi (Cumulative drift):** Che khuất nhẹ hoặc đổi góc quay làm bộ lọc tương quan học nhầm nền/vật cản và mất mục tiêu vĩnh viễn. |
| **Phục hồi khi ra khỏi khung hình** | **Tự nhiên:** Vừa xuất hiện lại bất kỳ đâu trong ảnh, YOLO lập tức phát hiện lại. | **Không thể tìm kiếm toàn cục:** Khi mục tiêu nhảy ra ngoài cửa sổ tìm kiếm cục bộ, tracker mất dấu hoàn toàn cho đến khi có detector khởi tạo lại. |
| **Phạm vi lớp đối tượng** | Giới hạn theo các lớp YOLO được huấn luyện (COCO 80 lớp hoặc custom). | Không phụ thuộc lớp (bám được mọi vật thể tùy ý). |

**Trả lời dứt khoát — Dùng một thuật toán duy nhất hay kết hợp Detector + Tracker?**
Vì Hailo-8L chạy `YOLOv8n/s` đạt **50–73 FPS thực tế trên Pi 5** (cao gần gấp đôi luồng **30 FPS** của Tello), **bắt buộc dùng kiến trúc kết hợp Detector (Hailo YOLO chạy đủ 30 FPS) + Detection-Based MOT Tracker trên CPU**. Dùng `KCF` hoặc `CSRT` đơn lẻ sẽ thất bại nhanh chóng khi Tello đổi khoảng cách (KCF không hỗ trợ thay đổi kích thước gốc) hoặc khi mục tiêu khuất tạm thời. Chỉ cân nhắc kết hợp thêm một SOT nhẹ đời mới như **OpenCV `TrackerVit` (OpenCV 4.9+, ~30 FPS trên Pi 5 CPU có điểm tự tin báo mất mục tiêu)** như cơ chế **cầu nối dự phòng ngắn hạn (1–5 frame)** khi ảnh bị nhòe chuyển động làm YOLO rớt detection, hoặc dùng khi cần khóa vào đối tượng không thuộc bộ lớp YOLO.

### 5.2. Phân tích Chuyên sâu từng Thuật toán

1. **ByteTrack** ([Zhang et al., ECCV 2022, arXiv:2110.06864](https://arxiv.org/abs/2110.06864)):
   - **Nguyên lý:** Kalman Filter 8 chiều $\mathbf{x} = [x, y, a, h, \dot{x}, \dot{y}, \dot{a}, \dot{h}]^T$ + liên kết IoU **2 giai đoạn (BYTE)**: Giai đoạn 1 ghép các detection điểm cao ($D_{\text{high}} \ge 0.5$) với các track; Giai đoạn 2 lấy các track chưa ghép được đi ghép với các detection điểm thấp ($0.1 \le D_{\text{low}} < 0.5$) để cứu mục tiêu bị che khuất một phần hoặc nhòe chuyển động mà không cần mạng ReID.
   - **Bẫy chí tử khi nối với Hailo-8L:** Các file `.hef` YOLO biên dịch sẵn thường cài ngưỡng lọc NMS trên chip `score_threshold = 0.25`, trong khi lượng tử hóa INT8 làm giảm điểm confidence khoảng `0.05` so với FP32 ([Ultralytics Hailo Docs](https://docs.ultralytics.com/integrations/hailo/)). Nếu giữ ngưỡng NMS `0.25`, **Giai đoạn 2 của ByteTrack sẽ nhận về tập rỗng**! Phải cấu hình hoặc biên dịch lại ngưỡng NMS xuống **`0.10–0.15`**.
   - **Hạn chế với Tello:** Không có Camera Motion Compensation; khi drone quay yaw gắt, hộp dự đoán Kalman lệch hẳn khỏi hộp detection thực tế.

2. **BoT-SORT** ([Aharon et al., 2022, arXiv:2206.14651](https://arxiv.org/abs/2206.14651)):
   - **Nguyên lý:** Cải tiến ByteTrack ở 3 điểm cốt lõi: (1) Đổi vector Kalman sang trực tiếp **`[x, y, w, h, vx, vy, vw, vh]`** (loại bỏ sai số phi tuyến của tỷ lệ $a=w/h$); (2) Tích hợp **Camera Motion Compensation (`gmc.py`)** dùng `sparseOptFlow` + `estimateAffinePartial2D` RANSAC để xoay/tịnh tiến trạng thái Kalman về khung hình mới; (3) Tùy chọn ghép ngoại hình ReID bằng cổng $\min(\text{IoU\_dist}, \text{cos\_dist})$.
   - **Lợi thế lớn trên Pi 5:** Kết quả ablation chính thức trên MOT17 cho thấy **bản BoT-SORT KHÔNG ReID (`with_reid=False`)** đạt `80.6 MOTA / 79.5 IDF1 / 64.6 HOTA` — gần như ngang bằng bản có ReID (`80.5 MOTA / 80.2 IDF1 / 65.0 HOTA`) nhưng **loại bỏ 100% chi phí mạng FastReID ResNet50** (vốn làm tê liệt CPU Pi 5). Phải giảm độ phân giải đầu vào của `sparseOptFlow` (`downscale=2` hoặc `4`) để giữ độ trễ CMC trong vài mili-giây.

3. **OC-SORT** ([Cao et al., CVPR 2023, arXiv:2203.14360](https://arxiv.org/abs/2203.14360)):
   - **Nguyên lý:** Khắc phục lỗi tích lũy phương sai bậc hai $O(T^2)$ của Kalman khi bị che khuất lâu bằng 3 cơ chế dựa trên quan sát thực (Observation-Centric):
     - **ORU (Re-Update):** Khi mục tiêu xuất hiện lại sau $T$ frame khuất, tạo quỹ đạo nội suy tuyến tính ảo giữa quan sát cũ và mới để cập nhật ngược Kalman, xóa sạch vận tốc sai lệch tích tụ.
     - **OCM (Momentum):** Thêm thành phần nhất quán hướng vận tốc tính từ các quan sát thực cách nhau $\Delta t$ vào ma trận chi phí Hungarian (xử lý cực tốt chuyển động phi tuyến/rẽ gắt).
     - **OCR (Recovery):** Vòng ghép bổ sung dùng chính hộp quan sát cuối cùng thay vì hộp Kalman đã bị trôi.
   - **Đánh giá cho Pi 5:** Chi phí CPU gần như ngang ByteTrack (thuần đại số tuyến tính, đạt `793 FPS` association-only trên Intel i9-9980XE), ít nhảy ID hơn ByteTrack trên MOT17 (`1,950` vs `2,196` IDsw) và vượt trội trên DanceTrack (`55.1` vs `53.3` HOTA). Hạn chế: không có CMC sẵn khi camera quay lớn.

4. **DeepSORT** ([Wojke et al., ICIP 2017, arXiv:1703.07402](https://arxiv.org/abs/1703.07402)):
   - **Nguyên lý:** SORT + mạng CNN Wide-ResNet (`128×64`, 2.8M tham số) trích xuất vector 128-D cho mỗi crop + Matching Cascade ưu tiên track mới thấy.
   - **Khả thi trên Pi 5 + Hailo-8L:** Chạy CNN ReID cho $N$ crop mỗi frame trên CPU Pi 5 gây nghẽn cổ chai nặng (tụt xuống đơn vị FPS). Có thể chuyển tải ReID sang Hailo-8L bằng model có sẵn **`repvgg_a0_person_reid_512`** (`4,580 FPS` độc lập trên H8L trong Model Zoo) thông qua **HailoRT Model Scheduler**, nhưng việc chuyển ngữ cảnh (context switch) + cắt crop qua PCIe x1 thường ép pipeline đa luồng xuống ~15 FPS và model ReID người đi bộ mặt đất hoạt động kém với góc nhìn từ trên cao của drone (trừ khi huấn luyện lại trên tập dữ liệu aerial như `VisDrone-ReID`). Chỉ nên kích hoạt ReID **theo yêu cầu (on-demand)** khi cần nhận dạng lại mục tiêu chính sau khi mất dấu dài hạn.

5. **SORT** ([Bewley et al., ICIP 2016, arXiv:1602.00763](https://arxiv.org/abs/1602.00763)):
   - Kalman 7 chiều + Hungarian 1 bước, `max_age=1`, bỏ toàn bộ box điểm thấp. Chỉ phù hợp làm mốc chuẩn cơ sở (baseline) trong thí nghiệm; đứt ID liên tục khi Tello bị nhòe hoặc che khuất.

6. **KCF** ([Henriques et al., TPAMI 2015, arXiv:1404.7584](https://arxiv.org/abs/1404.7584)) & **CSRT** ([Lukežič et al., CVPR 2017, arXiv:1611.08461](https://arxiv.org/abs/1611.08461)):
   - **KCF:** Giải hồi quy Ridge trên ma trận vòng bằng FFT $O(N \log N)$. Nhanh trên CPU nhưng **cố định kích thước cửa sổ (không thích nghi tỷ lệ khi Tello tiến/lùi)** và dính chặt vào vật cản khi bị che khuất.
   - **CSRT:** Thêm bản đồ tin cậy không gian (Spatial Reliability Map) + lọc tỷ lệ đa kích thước nên bám chính xác hơn KCF, nhưng **quá nặng cho CPU Pi 5** (cộng đồng đo được thường chỉ ~10–20 FPS khi giảm phân giải hoặc ~5–10 FPS trên cửa sổ lớn 720p), không đủ chạy song song giải mã H.264 ở 30 FPS.

7. **Các thuật toán mới hơn (2024–2026) có lợi thế rõ rệt:**
   - **Hybrid-SORT** ([AAAI 2024, ymzis69/HybridSORT](https://github.com/ymzis69/HybridSORT)): Bổ sung các đặc trưng yếu không cần huấn luyện (trạng thái độ tự tin, chiều cao, hướng vận tốc) lên OC-SORT, đạt `62.2 HOTA` trên DanceTrack với chi phí CPU cực thấp.
   - **UCMCTrack** ([AAAI 2024, arXiv:2312.08952](https://arxiv.org/abs/2312.08952)): Chiếu hộp xuống mặt phẳng đất 3D bằng homography đồng nhất (>1,000 FPS association-only), **nhưng** giả định tham số ngoại vi camera cố định theo đoạn video nên dễ lỗi khi Tello thay đổi pitch/roll/độ cao liên tục.
   - **GSC-ByteTrack (2025/2026) & DroneMOT ([ICRA 2024, arXiv:2407.09051](https://arxiv.org/abs/2407.09051)):** Chuyên biệt cho drone, cho thấy kết hợp đầu YOLO-P2 + dự đoán chuyển động kép nâng mạnh HOTA trên VisDrone2019-MOT (`53.40 HOTA / 69.40 IDF1`).
   - **OpenCV `TrackerVit` / `TrackerNano` (OpenCV 4.7–4.9+):** Thay thế vượt trội KCF/CSRT nếu cần SOT nhẹ trên CPU Pi 5 (~30 FPS trên Pi 5, có điểm tin cậy báo mất mục tiêu rõ ràng).

### 5.3. Bảng so sánh bắt buộc các Thuật toán Tracking

> [!NOTE]
> **Minh bạch nguồn số liệu:** Hiện **chưa có công trình chuẩn nào benchmark đồng thời tất cả 6 thuật toán trên cùng cấu hình phần cứng `DJI Tello + Raspberry Pi 5 + Hailo-8/8L`**. Các chỉ số độ chính xác và tốc độ trong bảng dưới đây trích dẫn từ bài báo gốc / bộ chuẩn công khai (kèm chú thích phần cứng gốc); tốc độ thực tế trên Pi 5 cho cấu hình kết hợp hoàn chỉnh được ghi rõ là **Chưa được kiểm chứng trên cùng phần cứng Pi 5 + Hailo** và sẽ được đo bằng quy trình thực nghiệm ở Mục 11.

| Thuật toán | Accuracy (Bài báo chuẩn) | ID Stability | Occlusion Handling | Camera Motion Handling | CPU Consumption (Pi 5) | Processing Speed (Nguồn gốc / Pi 5) | Integration Complexity (với Hailo YOLO) | Suitability for Pi 5 + Tello |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **ByteTrack** ([arXiv:2110.06864](https://arxiv.org/abs/2110.06864)) | MOT17: `80.3 MOTA`, `63.1 HOTA` (YOLOX-X) | **Tốt** (`77.3 IDF1`; tụt khi yaw mạnh / khuất lâu) | **Tốt (ngắn / một phần)** qua Stage-2 box điểm thấp | **Không có tích hợp sẵn** | **Rất thấp** (ước lượng `<1–5 ms/frame` thuần NumPy/SciPy) | `29.6 FPS` E2E (YOLOX-X, V100); trên Pi 5 association `<5 ms` *(E2E cùng bộ video Tello: **Chưa kiểm chứng**)* | **Rất thấp** *(bắt buộc hạ NMS HEF xuống `0.10–0.15`)* | **Rất cao (Khuyến nghị Baseline chuẩn)** |
| **BoT-SORT (no ReID)** ([arXiv:2206.14651](https://arxiv.org/abs/2206.14651)) | MOT17: `80.6 MOTA`, `64.6 HOTA` | **Rất tốt** (`79.5 IDF1`, giảm mạnh IDSW khi quay camera) | **Tốt (ngắn / một phần)** + giữ căn chỉnh tốt hơn khi jitter | **Tích hợp CMC** (`sparseOptFlow` + `estimateAffinePartial2D`) | **Thấp–Trung bình** (`<5 ms` track + `~5–15 ms` CMC nếu downscale `2×–4×`) | Bài báo chưa đo trên Pi 5 *(tốc độ E2E trên Pi 5 + Hailo: **Chưa kiểm chứng**)* | **Thấp** (truyền thêm ảnh xám vào `boxmot`/`gmc.py`) | **Rất cao (Khuyến nghị nâng cấp chính cho camera bay)** |
| **BoT-SORT-ReID** ([arXiv:2206.14651](https://arxiv.org/abs/2206.14651)) | MOT17: `80.5 MOTA`, `65.0 HOTA` | **Xuất sắc** (`80.2 IDF1` trên người mặt đất) | **Rất mạnh** (khôi phục sau khuất dài nhờ ngoại hình) | **Tích hợp CMC** | **Quá cao trên CPU Pi 5** (FastReID ResNet50 gây nghẽn nặng) | Không đạt 30 FPS trên CPU Pi 5 *(offload ReID sang Hailo: **Chưa kiểm chứng trên cùng phần cứng**)* | **Cao** (cần HailoRT Model Scheduler chạy 2 HEF + cắt crop) | **Thấp trên CPU** (chỉ khả thi nếu chạy ReID on-demand trên Hailo) |
| **OC-SORT** ([arXiv:2203.14360](https://arxiv.org/abs/2203.14360)) | MOT17: `78.0 MOTA`, `63.2 HOTA`; DanceTrack: `55.1 HOTA` | **Rất tốt** (`77.5 IDF1`, `1,950 IDsw` < ByteTrack `2,196`) | **Mạnh** (ORU xóa trôi KF + OCR cứu mục tiêu dừng/khuất) | **Không có CMC tường minh** (OCM/OCR chịu jitter khá hơn SORT) | **Rất thấp** (tương đương ByteTrack, thuần đại số tuyến tính) | `793 FPS` assoc-only (Intel i9-9980XE); *(E2E trên Pi 5 + Hailo: **Chưa kiểm chứng**)* | **Rất thấp** (nhận trực tiếp `[x1,y1,x2,y2,score,cls]`) | **Rất cao (Rất tốt khi mục tiêu đổi hướng phi tuyến)** |
| **DeepSORT** ([arXiv:1703.07402](https://arxiv.org/abs/1703.07402)) | MOT16: `61.4% MOTA`, `62.2% IDF1` | **Khá** (giảm `~45%` IDsw so với SORT trên MOT16) | **Mạnh** (tập đặc trưng `nn_budget=100` qua khuất dài) | **Không có** | **Rất cao trên CPU Pi 5** ($O(N)$ lần chạy Wide-ResNet/frame) | `40 Hz` tổng (GTX 1050, 32 crop mất ~30 ms); *(Pi 5 CPU/Hailo: **Chưa kiểm chứng chuẩn hóa**)* | **Trung bình–Cao** (cần crop + ReID ONNX hoặc HEF `repvgg_a0`) | **Thấp–Trung bình** (lỗi thời so với BoT-SORT / OC-SORT; chỉ mượn ý tưởng ReID on-demand) |
| **KCF** ([arXiv:1404.7584](https://arxiv.org/abs/1404.7584)) | OTB50: `73.2% Prec@20px` *(chỉ 1 mục tiêu)* | **Không áp dụng (SOT)** — mất vĩnh viễn nếu ra khung hình | **Kém** (học đè vật che khuất vào bộ lọc → trôi vĩnh viễn) | **Chịu được cục bộ** nếu độ dịch nhỏ hơn vùng đệm tìm kiếm | **Thấp** (FFT 2D trên vùng ROI) | `172 FPS` HOG (desktop CPU); cộng đồng báo cáo ~30–50+ FPS trên Pi 5 *(cùng bộ video Tello: **Chưa kiểm chứng**)* | **Độc lập** (không tiêu thụ box YOLO từng frame; chỉ nhận ROI khởi tạo) | **Thấp** (không thích nghi tỷ lệ scale khi Tello lại gần/ra xa) |
| **CSRT** ([arXiv:1611.08461](https://arxiv.org/abs/1611.08461)) | VOT2016: `0.338 EAO` *(chỉ 1 mục tiêu)* | **Không áp dụng (SOT)** — không thể tự tìm lại toàn ảnh | **Trung bình (một phần)** nhờ Spatial Reliability Map | **Chịu được cục bộ** (vùng tìm kiếm rộng hơn KCF) | **Cao** (HOG + Color Names + mặt nạ phân đoạn + đa tỷ lệ) | `~13 FPS` (desktop CPU); cộng đồng báo cáo ~10–20 FPS (ảnh nhỏ) / ~5–10 FPS (720p) trên Pi 5 *(**Chưa kiểm chứng**)* | **Độc lập** (tách rời YOLO; quá chậm để chạy 30 FPS kèm H.264 decode) | **Rất thấp** (nên thay bằng `TrackerVit` nếu cần SOT) |

---

## 6. Camera Motion Compensation & Target State Estimation

### 6.1. Cơ chế Camera Motion Compensation (CMC) trên Drone

Khi Tello xoay yaw, nghiêng pitch/roll hoặc rung động do luồng khí, toàn bộ điểm ảnh nền dịch chuyển đồng thời, phá vỡ giả định vận tốc không đổi của Kalman Filter. Để bù chuyển động camera, hệ thống ước lượng phép biến đổi nền $\mathbf{H}_{k-1 \to k}$ giữa hai frame liên tiếp rồi biến đổi trạng thái dự đoán Kalman trước khi so khớp IoU:

- **Lựa chọn mô hình hình học OpenCV ([OpenCV `calib3d` Docs](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)):**
  - **`cv2.estimateAffinePartial2D(..., cv2.RANSAC)` (4-DOF: tịnh tiến $t_x, t_y$, xoay $\theta$, phóng đại đều $s$ — KHUYẾN NGHỊ):** Chỉ cần tối thiểu 2 cặp điểm, giữ nguyên tỷ lệ khung hình, ít bị méo cắt (shear) và ổn định nhất dưới nhiễu nền. Đây là phương pháp mặc định trong `gmc.py` của [BoT-SORT](https://github.com/NirAharon/BoT-SORT).
  - **`cv2.estimateAffine2D` (6-DOF)** & **`cv2.findHomography` (8-DOF):** Dễ bị quá khớp (overfit) gây biến dạng hộp bất thường khi cảnh trong nhà có vật thể gần–xa tạo thị sai 3D.
  - **`cv2.findTransformECC`** ([Evangelidis & Psarakis, TPAMI 2008](https://doi.org/10.1109/TPAMI.2008.113)): Chính xác dưới mức pixel, nhưng tối ưu lặp tốn CPU, dễ ném `cv::Exception` khi nhảy khung hình lớn và không có RANSAC lọc ngoại lai.
- **Cách `BoT-SORT` biến đổi Kalman (`STrack.multi_gmc`):**
  Sau khi trích ma trận biến đổi 2×3 $\mathbf{A}_{k-1}^k = [\mathbf{M} \mid \mathbf{T}]$ trên ảnh xám thu nhỏ (`downscale=2` hoặc `4`) đã che mặt nạ (mask) các hộp detection, BoT-SORT dựng ma trận khối đường chéo $8 \times 8$ $\tilde{\mathbf{M}} = \mathbf{I}_4 \otimes \mathbf{M}$ và cập nhật:
  $$\hat{\mathbf{x}}'_{k|k-1} = \tilde{\mathbf{M}} \hat{\mathbf{x}}_{k|k-1} + \tilde{\mathbf{T}}, \qquad \mathbf{P}'_{k|k-1} = \tilde{\mathbf{M}} \mathbf{P}_{k|k-1} \tilde{\mathbf{M}}^T$$
- **Chi phí tính toán & Bộ nhớ đệm L2/L3 trên Pi 5:**
  Pi 5 có `512 KB` L2/nhân và `2 MB` L3 dùng chung. Phân tích bộ nhớ cho thấy:
  - **Dense Optical Flow (`Farneback` `CV_32FC2` + buffer trung gian):** Tại `960×720`/`1280×720` tiêu tốn `~20–40 MiB`, tràn bộ đệm L3 hơn 10–15×, ngốn gần 100% cả 4 nhân (~6–12 FPS) — **loại bỏ hoàn toàn trên Pi 5**.
  - **Dense Inverse Search (`cv2.DISOpticalFlow`):** Nhanh hơn nhiều nhưng ở `640×480` vẫn tốn tải cao (~25–40 FPS ước lượng).
  - **Sparse Pyramidal Lucas-Kanade (`cv2.goodFeaturesToTrack` + `cv2.calcOpticalFlowPyrLK`, 100–200 điểm trên ảnh thu nhỏ `480×360` hoặc `320×240`):** Tập làm việc (ảnh xám + tháp 3 mức + 200 tọa độ float32) chỉ chiếm **`< 1 MiB`**, nằm gọn trong cache L2/L3 Cortex-A76, ước lượng chỉ tốn **`~5–15 ms`** trên 1–2 nhân và hoàn toàn có thể chạy song song trên CPU trong lúc Hailo-8L đang suy luận frame kế tiếp.

### 6.2. BoT-SORT vs. OC-SORT khi Camera chuyển động — Và khi nào CMC PHẢN TÁC DỤNG

- **So sánh trực tiếp trên drone:** Trong nghiên cứu đối chiếu UAVDT và MOT17 ([arXiv:2206.14651](https://arxiv.org/abs/2206.14651)), việc thêm CMC trên BoT-SORT tạo ra mức tăng lớn nhất trong mọi thành phần (`IDF1: 79.89 → 81.51`, `HOTA: 68.12 → 69.06`). Trong khi đó, **OC-SORT không có CMC tường minh**: cơ chế ORU/OCR xử lý rất tốt mục tiêu rẽ đột ngột và phục hồi sau khuất, nhưng khi drone xoay yaw 30°/s (làm dịch toàn ảnh ~15 px/frame ở FOV 82.6°), hộp quan sát cuối cùng vẫn bị lệch khỏi detection mới (đó là lý do [Deep-OC-SORT, arXiv:2302.11813](https://arxiv.org/abs/2302.11813) phải bổ sung thêm module CMC vào OC-SORT).
- **CẢNH BÁO — Khi nào CMC làm KẾT QUẢ TỆ ĐI (Không được mặc định bật mù quáng):**

| Kịch bản thực tế trên DJI Tello | Tác động của CMC | Nguyên nhân kỹ thuật |
| :--- | :--- | :--- |
| Mục tiêu nhỏ/vừa (<25% diện tích ảnh), nền có chi tiết, drone yaw/rung | **Cải thiện mạnh** | >70% pixel là nền tĩnh; RANSAC tách chính xác chuyển động camera. |
| **Mục tiêu lớn chiếm >35–50% khung hình** | **Phá hỏng tracking** | Quá ít góc nền ngoài vùng mask; RANSAC nhận nhầm chuyển động *mục tiêu* thành chuyển động *camera*, triệt tiêu vận tốc thực hoặc kéo lệch track. |
| **Bay thấp trong nhà có bàn ghế gần–xa (3D Parallax mạnh)** | **Gây sai lệch** | Mô hình 2D affine giả định nền phẳng ở xa; vật gần và tường xa dịch với vận tốc pixel khác nhau làm warp sai vị trí mục tiêu. |
| **Nền trơn ít chi tiết (tường trắng, trời trống)** | **Gây biến dạng nổ** | Điểm góc dồn vào nhiễu hoặc viền mục tiêu tạo ma trận biến đổi suy biến/nhảy vọt. |
| **Ảnh nhòe chuyển động nặng / hiệu ứng màn trập cuốn (Rolling-Shutter Jello)** | **Tăng nhiễu** | Giả định độ sáng không đổi của Lucas-Kanade bị phá vỡ. |
| **Quá tải CPU gây rớt FPS (`30 → 15 FPS`)** | **Hại nhiều hơn lợi** | Khoảng dịch chuyển giữa 2 frame tăng gấp đôi, làm giảm IoU nặng hơn cả mức lợi ích mà CMC mang lại. |

> [!TIP]
> **Thiết kế Cổng An toàn cho CMC (Gated CMC) & Yêu cầu Thực nghiệm**
> Bắt buộc cài 3 điều kiện khóa an toàn (rơi về ma trận đơn vị $\mathbf{I}$ nếu vi phạm): (1) Tổng diện tích box mục tiêu `< 40%` khung hình; (2) Số điểm inlier RANSAC `>= 15` và tỷ lệ inlier `>= 0.5`; (3) Chặn ngưỡng vật lý của ma trận ước lượng ($0.92 < s < 1.08$, $|\Delta\theta| < 10^\circ$/frame, $\|\mathbf{T}\| < 15\%$ chiều rộng ảnh). Phải chạy thí nghiệm **A/B Ablation (`CMC=OFF` vs `Gated CMC=ON`)** trên cùng bộ video Tello thu ở môi trường thực tế của bạn trước khi quyết định bật mặc định.

### 6.3. Kalman Filter, Dự đoán mất Detection, Làm mượt Box & Ước lượng vị trí

1. **Lựa chọn bộ lọc Kalman:**
   - **Linear KF 8 chiều (`[x_c, y_c, w, h, vx, vy, vw, vh]`):** Tối ưu nhất cho tracking 2D trên mặt phẳng ảnh (`< 0.05 ms/track`). Cần áp dụng quy tắc chuẩn của ByteTrack/BoT-SORT: **gán $\dot{w} = 0, \dot{h} = 0$ trong các frame bị mất detection (`COAST`)** để hộp dự đoán không tự teo về 0 hoặc phình to vô hạn, đồng thời nhân hệ số tắt dần vận tốc $\gamma \in [0.85, 0.95]$ sau 3–5 frame không có detection.
   - **EKF / UKF:** Không cần thiết cho bounding box 2D; chỉ dùng EKF khi nâng cấp lên bài toán hợp nhất quỹ đạo 3D với phép chiếu phối cảnh phi tuyến và dữ liệu IMU.
   - **Giới hạn tin cậy khi dự đoán mù (Coasting):** Không có CMC trong lúc drone quay: chỉ tin cậy `3–8 frame` (~0.1–0.25 s). Có CMC + tắt dần vận tốc: tin cậy hình học khoảng `10–25 frame` (~0.33–0.83 s). Quá ngưỡng `25–30 frame` (`~1.0 s`), phải chuyển sang trạng thái `LOST` an toàn thay vì tiếp tục ngoại suy mù.
2. **Làm mượt Bounding Box — Tách biệt Tracker và đầu ra điều khiển:**
   - **EMA cố định:** Bị đánh đổi cứng giữa rung (nếu $\alpha$ lớn) và trễ pha nặng (nếu $\alpha$ nhỏ).
   - **Bộ lọc 1€ (One-Euro Filter, [Casiez et al., CHI 2012](https://doi.org/10.1145/2207676.2208639)):** Bộ lọc thông thấp thích nghi tự động tăng tần số cắt $f_c = f_{c_{\min}} + \beta |\hat{\dot{X}}_i|$ khi mục tiêu di chuyển nhanh (giảm trễ pha) và siết chặt khi đứng yên (khử rung hộp INT8 gây giật khâu đạo hàm `D` trong bộ mô phỏng PID).
   - **Nguyên tắc kiến trúc:** Giữ Kalman Filter thô bên trong Module 4 (Tracking), chỉ áp dụng **1€ Filter ở đầu ra Module 5 (Target State Estimation)** (dùng $f_{c_{\min}}$ chặt hơn cho kích thước $w, h$ so với tâm $x_c, y_c$), và **không bao giờ đẩy ngược hộp đã làm mượt quay lại vào trạng thái tracker**.
3. **Ước lượng vị trí mục tiêu kết hợp Telemetry Tello & Giới hạn đơn mắt (Monocular):**
   - Với camera cố định nhìn ngang của Tello (FOV đường chéo `82.6°`, cần hiệu chuẩn ma trận nội tại $\mathbf{K}$ bằng bàn cờ OpenCV cho khung `960×720`), ta có hai phương án ước lượng khoảng cách tương đối:
     - *Giao điểm mặt phẳng đất (Ground-Plane Ray Intersection):* Chiếu tia từ điểm đáy-giữa $(u, v_{\max})$ qua góc xoay thái độ `(pitch, roll, yaw)` và độ cao `tof`/`h`. **Rất nhạy sai số góc `pitch` ($\pm 1^\circ\text{–}2^\circ$)** khi tia gần đường chân trời.
     - *Tiên nghiệm chiều cao vật thể ($Z_c \approx f_y \cdot H_{\text{real}} / h_{\text{px}}$):* Ổn định hơn với camera nhìn ngang, nhưng bị nhiễu mạnh khi đối tượng thay đổi tư thế (ví dụ người ngồi xuống làm chiều cao giảm 40%).
   - **Giới hạn đồng bộ thời gian:** Telemetry `UDP 8890` chỉ về ở **`10 Hz`** (100 ms/gói), bất đồng bộ với video `30 Hz` bị trễ decode `~100–200 ms`. Cần lưu bộ đệm vòng (ring buffer) telemetry có gắn timestamp cục bộ để nội suy tuyến tính khớp với thời điểm ước lượng của frame ảnh.
4. **Xử lý tình huống biên (Edge Cases):**
   - **Mục tiêu ra khỏi khung hình:** Phát hiện khi cạnh/tâm hộp vượt lề an toàn (`< 3%` hoặc `> 97%` khung ảnh) kèm mất detection → khóa $(w, h)$, lưu vector hướng rời khung $(\dot{x}_c, \dot{y}_c)$ và báo cờ `EXIT_BOUNDARY` sang Module 6 & 7.
   - **Mất detection $N$ frame:** Dùng máy trạng thái trễ (Hysteresis): `1–5 frame` (`COAST`, nội suy Kalman có tắt dần) → `6–25 frame` (`OCCLUDED`, mở rộng ngưỡng khớp bằng Mahalanobis/Buffered-IoU + histogram màu HSV `< 0.2 ms`) → `> 25–30 frame` (`LOST`, hủy bám mục tiêu và chuyển trạng thái mô phỏng về `HOVER_SAFE`).

---

## 7. Latency Analysis & Optimization Solutions

> [!CAUTION]
> **Cảnh báo phương pháp luận:** **TUYỆT ĐỐI KHÔNG dùng FPS inference của Hailo (`105–201 FPS`) để đại diện cho FPS hay độ trễ toàn hệ thống.** Trên chuỗi Tello → Pi 5 → Hailo, tốc độ thực tế bị chặn trên bởi tần số phát thực của Tello (`~22–30 FPS`), còn tổng độ trễ bị thống trị bởi truyền dẫn Wi-Fi + mã hóa H.264 và bất kỳ điểm nghẽn hàng đợi (queueing) nào trên CPU Pi 5.

### 7.1. Phân rã Độ trễ End-to-End theo từng thành phần

| Thành phần Pipeline | Dải tối ưu (Pi 5 + Hailo-8L, Gen 3) | Dải chưa tối ưu / Mắc bẫy | Nguyên nhân gây nghẽn / Giật (Jitter) | Cơ sở nguồn / Mức độ kiểm chứng |
| :--- | :---: | :---: | :--- | :--- |
| **1. Tello Capture + H.264 Encode + Wi-Fi UDP TX** | **80–219 ms** *(trung bình **~174.5 ms** ở 10 m thoáng; riêng link Wi-Fi ~25.9 ms)* | **300–800+ ms** *(nhiễu 2.4 GHz / EMI khi bay)* | Mã hóa Myriad 2 đóng kín + 802.11n MAC retries + không có FEC/ARQ | **Đo thực nghiệm:** [AirSwarm (`arXiv:2503.06890v1`)](https://arxiv.org/html/2503.06890v1), [`arXiv:2607.03818`](https://arxiv.org/abs/2607.03818), [`arXiv:2609.25511v1`](https://arxiv.org/html/2609.25511v1) |
| **2. Giải mã H.264 trên CPU Pi 5 (`avdec_h264`)** | **~3–12 ms** *(ước lượng phân tích thời gian CPU/P-frame, `max-threads=1`)* | **+33 đến +500+ ms** *(trễ hàng đợi)* | Không có HW H.264 trên BCM2712; `avdec_h264` đa luồng thêm 1 frame/thread; `CAP_PROP_BUFFERSIZE` bị bỏ qua | [gstreamer-devel](https://lists.freedesktop.org/archives/gstreamer-devel/2021-March/077802.html), [opencv #23430](https://github.com/opencv/opencv/issues/23430), [BCM2712 Docs](https://www.raspberrypi.com/documentation/computers/processors.html#bcm2712) |
| **3. Tiền xử lý (`960×720 → 640×640` RGB `uint8`)** | **~1–3 ms** *(ước lượng phân tích OpenCV NEON + chuẩn hóa trên HEF)* | **5–15+ ms** *(PIL copy / FP32 NumPy)* | Dùng `frame.to_image()` PIL, đổi màu trước khi resize, cấp phát `float32` mỗi frame | [`yolov8n.alls`](https://raw.githubusercontent.com/hailo-ai/hailo_model_zoo/master/hailo_model_zoo/cfg/alls/generic/yolov8n.alls), [blog.mhmasum.dev](https://blog.mhmasum.dev/posts/profiling-a-python-vision-pipeline/) |
| **4. Suy luận Hailo-8L (`BS=1`) + PCIe Gen 3 x1** | **~7–14 ms** (`yolov8n`) / **~20 ms** (`yolov8s`) | **~25–40+ ms** *(quên bật PCIe Gen 3 hoặc gọi `activate()` mỗi frame)* | Giới hạn 1 làn `x1`, mặc định Gen 2 (giảm 2×), chuyển đổi 3 context | **Đo thực nghiệm Pi 5:** [hailo-uav-tracker](https://github.com/pierrosimonestd-cpu/hailo-uav-tracker), [aaronk2001](https://github.com/aaronk2001/yolov8-hailo-pi5), [Hailo Forum #19461](https://community.hailo.ai/t/how-to-increase-the-speed-of-using-raspberry-pi-5-hailo-8l-to-detect-twice-awithin-one-frme/19461) |
| **5. Hậu xử lý NMS + Tracking + State Estimation** | **~0.5–3 ms** *(ByteTrack/OC-SORT)*<br>**~6–18 ms** *(nếu bật Gated CMC)* | **15–40+ ms** *(Python NMS / DeepSORT CPU)* | Chạy NMS bằng Python/TF (`30 FPS @ 65% CPU` vs `60 FPS @ 25% CPU` trên HailoRT C++) | [Hailo Forum #7411](https://community.hailo.ai/t/inference-performance-issue-of-hailo-8l-on-rpi5/7411), [ultralytics #13583](https://github.com/ultralytics/ultralytics/issues/13583) |
| **6. Hiển thị (`cv2.imshow` / OSD)** | **0 ms** *(headless)* hoặc **tách luồng 10 Hz** | **5–20+ ms** *(VSync / XWayland block)* | `opencv-python` PyPI chỉ có `xcb`, chạy qua XWayland trên Bookworm/Trixie gây nghẽn vòng chính | [opencv-python #729](https://github.com/opencv/opencv-python/issues/729), [DJITelloPy #166](https://github.com/damiafuentes/DJITelloPy/issues/166) |
| **TỔNG ĐỘ TRỄ END-TO-END (Headless, Wi-Fi sạch)** | **~95–260 ms** *(trong đó xử lý cục bộ trên Pi 5 chỉ ~12–35 ms)* | **400–1,000+ ms** | **Wi-Fi + H.264 Tello chiếm >80%** khi Pi 5 được tối ưu đúng | Tổng hợp thực nghiệm AirSwarm + Pi 5 Hailo-8L |

### 7.2. Phương pháp đo chính xác từng thành phần & Tổng độ trễ (Khi Tello không có đồng hồ truy cập được)

Vì Tello **không hỗ trợ NTP/PTP và không nhúng timestamp capture (PTS) vào gói UDP `11111`**, việc chỉ bấm giờ trên Pi 5 (`time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)` — miễn nhiễm sai lệch NTP) chỉ đo được **Local Wire-to-Decision Latency** (từ lúc gói chạm card mạng Pi 5 đến lúc ra trạng thái mục tiêu). Để đo **True Glass-to-Decision Latency** (bao gồm độ trễ cảm biến + encode Myriad 2 + Wi-Fi) với **0.0 ms lệch đồng hồ**, áp dụng một trong hai phương pháp phần cứng khép kín:

1. **Phương pháp GPIO Optical LED Flash (Độ chính xác cao nhất, `< 1 ms`):** Nối 1 đèn LED vào chân GPIO của Pi 5 đặt trong vùng nhìn camera Tello. Pi 5 bật LED theo chu kỳ 1 giây và ghi `t_flash_ns = now_ns()`. Khi pipeline nhận frame thấy độ sáng vùng ROI vượt ngưỡng, ghi `t_detect_ns`. Hiệu `t_detect_ns - t_flash_ns` đo trực tiếp trọn vẹn `Exposure + H.264 Encode + Wi-Fi + Decode + Preprocess` mà không dính độ trễ tần số quét màn hình.
2. **Phương pháp Single-Clock QR / Đồng hồ trên màn hình Pi 5:** Màn hình nối Pi 5 hiển thị số mili-giây từ chính đồng hồ `CLOCK_MONOTONIC_RAW` kèm mã ArUco/QR; Tello quay thẳng vào màn hình; luồng hậu kiểm đọc lại mã trên ảnh đã xử lý để trừ ra tổng độ trễ (cần đo trừ độ trễ refresh màn hình riêng).

**Chỉ số thống kê bắt buộc thu thập** (sau tối thiểu 30 frame warm-up, trên $\ge 1,000$ frame):
- **Phân vị độ trễ:** `Mean`, `P50 (Median)`, `P95`, `P99`, `Max`, `StdDev` cho từng module và tổng E2E.
- **FPS thực tế (Effective Throughput):** Tính bằng số frame duy nhất đã đi qua trọn bộ Module 1 → Module 6 mỗi giây (tách biệt với Hailo NPU FPS).
- **Độ giật (Jitter) chuẩn [RFC 3550 §6.4.1](https://datatracker.ietf.org/doc/html/rfc3550):**
  $$D(i-1, i) = (R_i - R_{i-1}) - \Delta T_{\text{nom}}, \qquad J_i = J_{i-1} + \frac{|D(i-1, i)| - J_{i-1}}{16}$$
  với $\Delta T_{\text{nom}} = 33.333\text{ ms}$ (30 fps).
- **Phân tách Frame Drop:** Đếm riêng **Upstream Network/Decode Drop** (so sánh `decoded_frames` với `elapsed_s * 30` và log lỗi `concealing ... errors` của `libavcodec`) và **Application Drop** (số lần frame mới ghi đè frame chưa kịp xử lý trong `LatestFrameBuffer`).

### 7.3. Đánh giá tính tương thích thực tế các Giải pháp Tối ưu trên Raspberry Pi 5

| Giải pháp tối ưu | Tương thích thực tế trên Pi 5 + Hailo-8L? | Đánh giá kỹ thuật & Cách triển khai chính xác |
| :--- | :---: | :--- |
| **1. Multi-threading + Python GIL** | **Rất phù hợp (Khuyến nghị)** | Đã xác minh mã nguồn [`infer_model_api.cpp`](https://raw.githubusercontent.com/hailo-ai/hailort/master/hailort/libhailort/bindings/python/src/infer_model_api.cpp): toàn bộ `run()`, `run_async()`, `wait_for_async_ready()`, `AsyncInferJob::wait()` đều nhả GIL (`py::gil_scoped_release`). Tương tự với OpenCV C++/NEON, GStreamer và PyAV. Dùng **1 tiến trình Python + 4 luồng** tránh chi phí `pickle` ảnh `2.07 MB` giữa các process. |
| **2. Latest-Frame-Only Buffer** | **Bắt buộc** | Dùng 1 khe ghi đè duy nhất bảo vệ bởi `threading.Lock` + `threading.Event` thay cho `queue.Queue` vô hạn. Đảm bảo độ trễ hàng đợi luôn bị chặn dưới 1 chu kỳ frame (`<= 33.3 ms`). |
| **3. Frame Skipping có kiểm soát + Bù `dt` cho Kalman** | **Bắt buộc** | `LatestFrameBuffer` tự động thực hiện adaptive skipping khi có spike. **CẢNH BÁO:** `KalmanFilterXYAH` mặc định gán cứng `dt = 1.0`. Khi bỏ qua $k$ frame (do nhảy khung hình hoặc rớt Wi-Fi), phải tính `dt = (rx_ns - prev_rx_ns) / 33_333_333.0` và cập nhật khối vận tốc `_motion_mat[:4, 4:] = np.eye(4) * dt` trước `predict()`, nếu không hộp dự đoán sẽ hụt mục tiêu và nhảy ID. |
| **4. Asynchronous Inference + Ping-Pong Double Buffering** | **Phù hợp cao** | Dùng 2 cặp bộ đệm C-contiguous `uint8` gán sẵn cho `bindings[0]` và `bindings[1]`. Trong khi Hailo-8L chạy `run_async()` trên frame $N$, CPU Pi 5 song song thực hiện CMC/Tracking cho frame $N-1$ và letterbox frame $N+1$. Luôn giữ `batch_size=1` cho luồng đơn (dùng `BS=8` gây trễ gom batch `233 ms`). |
| **5. GStreamer Low-Latency Pipeline** | **Phù hợp cao** | Bắt buộc đặt `avdec_h264 max-threads=1` (tránh trễ 1 frame/luồng của frame-threading), `udpsrc buffer-size=524288` (tránh tràn socket kernel), `videoconvert n-threads=2 ! video/x-raw,format=RGB`, và `appsink drop=true max-buffers=1 sync=false`. |
| **6. HailoRT C++ NMS Postprocessing** | **Bắt buộc** | Luôn giữ `nms_postprocess(..., engine=cpu)` biên dịch sẵn trong HEF; giảm ~40% tải CPU so với hậu xử lý Python ([Hailo Forum #7411](https://community.hailo.ai/t/inference-performance-issue-of-hailo-8l-on-rpi5/7411)). Dùng `scipy.optimize.linear_sum_assignment` thay vì `lapjv` (nhanh hơn ~2× ở quy mô 10–100 track theo [ultralytics #13583](https://github.com/ultralytics/ultralytics/issues/13583)). |
| **7. Zero-Copy & DMA-BUF** | **DMA-BUF: KHÔNG khả thi**<br>**Pre-allocated View: Khả thi** | Kỹ sư Hailo xác nhận ([Forum #17779](https://community.hailo.ai/t/dmabuf-on-rpi-5-hailo-8/17779), [#19617](https://community.hailo.ai/t/is-dma-buf-supported-with-mps/19617)): vì Pi 5 giải mã H.264 bằng phần mềm vào `sysmem` (không có V4L2 H.264 DMA-BUF), và HailoRT ở chế độ trực tiếp (`multi_process_service=False`) đã tự ánh xạ DMA trực tiếp từ bộ đệm user-space (tốc độ tương đương DMA-BUF: `8.10 ms` vs `8.16 ms`). Tối ưu thực tế nhất là **cấp phát trước mảng canvas `uint8` `(640,640,3)` tô nền `114` một lần duy nhất** rồi dùng `cv2.resize(..., dst=canvas[80:560, :])` ghi trực tiếp không cấp phát lại. |
| **8. OpenCV NEON vs. `cv2.UMat`** | **Dùng NEON; TRÁNH `UMat`** | Bật NEON SIMD sẵn có trên `python3-opencv` ARM64 và giới hạn `cv2.setNumThreads(2)` để tránh tranh chấp luồng. **Tránh `cv2.UMat`** vì VideoCore VII trên Pi 5 hỗ trợ Vulkan/GLES chứ không có OpenCL ICD ổn định — `UMat` gây chậm hơn CPU NEON. |

---

## 8. Software Architecture (7-Module Modular Design)

Hệ thống được thiết kế theo kiến trúc **7 module tách biệt hoàn toàn bằng giao diện dữ liệu bất biến (immutable dataclasses)** và ranh giới luồng chặt chẽ. Đặc biệt, **Module 6 (Safety Supervisor)** đóng vai trò cổng chặn bắt buộc trước **Module 7 (Simulation & Visualization)**, và hoàn toàn **không tồn tại đường ghi lệnh điều khiển bay tự động** từ pipeline thị giác ra socket `UDP 8889` của Tello.

### 8.1. Sơ đồ Kiến trúc & Luồng dữ liệu

```mermaid
flowchart LR
    subgraph DRONE["DJI Tello TLW004 (192.168.10.1)"]
        CAM["Camera 960x720 H.264"]
        IMU["Telemetry 10 Hz"]
        SDK["SDK 1.3 Command Port 8889"]
    end

    subgraph M1["Module 1: Tello Video & Telemetry Receiver"]
        GST["GStreamer udpsrc 11111 -> h264parse -> avdec_h264 1T -> RGB"]
        TEL["UDP 8890 Listener + Ring Buffer"]
        KEEP["Safe Session Manager: command / streamon / keepalive ONLY"]
        LFB["LatestFrameBuffer (Capacity 1, Drop-Oldest)"]
    end

    subgraph M2["Module 2: Preprocessing"]
        PREP["Pre-allocated 640x640 RGB uint8 Letterbox (INTER_AREA)"]
        GRAY["Downscaled Grayscale 480x360 (for Gated CMC)"]
    end

    subgraph M3["Module 3: Hailo Inference (Ping-Pong Async)"]
        HEF["HailoRT InferModel BS=1 + On-HEF UINT8 Norm + C++ NMS"]
        UNPAD["Axis Swap ymin/xmin -> x1/y1 + Unpad 960x720"]
    end

    subgraph M4["Module 4: Object Tracking"]
        CMC["Gated Sparse LK CMC (Optional / Ablation Toggle)"]
        TRK["Pluggable Tracker: ByteTrack / OC-SORT / BoT-SORT"]
        KF["Dynamic-dt 8D Kalman + Lost Coasting"]
    end

    subgraph M5["Module 5: Target State Estimation"]
        EST["Primary ID Lock + 1-Euro Filter + Velocity + Monocular Est."]
    end

    subgraph M6["Module 6: Safety Supervisor"]
        SAFE["Watchdog: Stale Frame / Link Loss / Lost Target / Temp / Bounds"]
    end

    subgraph M7["Module 7: Simulation & Visualization (Decoupled Thread)"]
        SIM["Virtual Drone Closed-Loop Feedback Simulator (NO TX to Real Drone)"]
        VIS["Optional 10 Hz HUD / Metrics Logger (Headless Toggle)"]
    end

    CAM -- "UDP 11111 Raw Annex-B" --> GST
    IMU -- "UDP 8890 ASCII 10 Hz" --> TEL
    KEEP -- "UDP 8889 Init/Read ONLY" --> SDK

    GST --> LFB
    LFB -- "FramePacket (frame_id, rx_ns, rgb)" --> PREP
    LFB --> GRAY
    PREP -- "Slot Buffer 0/1" --> HEF
    HEF --> UNPAD
    UNPAD -- "DetectionBatch (conf >= 0.10)" --> TRK
    GRAY --> CMC
    CMC -- "Gated Affine Matrix A" --> TRK
    TRK --> KF
    KF -- "TrackList" --> EST
    TEL -- "Interpolated Attitude / ToF / Temp" --> EST
    TEL --> SAFE
    EST -- "TargetState" --> SAFE
    SAFE -- "ValidatedState + SafetyMode" --> SIM
    SAFE --> VIS
    LFB -. "Preview Frame Copy (10 Hz)" .-> VIS
```

### 8.2. Luồng tương tác bất đồng bộ & Ngăn chặn tắc nghẽn (Sequence Flow)

```mermaid
sequenceDiagram
    participant T1 as Thread 1: GStreamer Rx
    participant Slot as LatestFrameBuffer
    participant T2 as Thread 2: Hailo Async + Tracker
    participant NPU as Hailo-8L PCIe Gen3
    participant T3 as Thread 3: Safety & Sim/Vis

    T1->>Slot: push(frame_N, rx_ns) [overwrite unread if busy]
    T2->>Slot: pop_latest() -> frame_N
    T2->>NPU: run_async(slot_0, frame_N) [GIL released]
    par CPU Parallelism during NPU Inference
        T2->>T2: Compute Gated CMC (frame_N-1 -> frame_N)
    and NPU Execution
        NPU-->>T2: Callback / Job Done -> Detections_N (~7-20 ms)
    end
    T2->>T2: Update Tracker (dynamic dt) + Target State Est.
    T2->>T3: publish(TargetState_N, StageTimings_N)
    T3->>T3: Safety Supervisor Validation (Stale / Link / Temp / Lost)
    T3->>T3: Step Virtual Control Simulator (NO physical RC TX)
```

### 8.3. Đặc tả chi tiết 7 Module & Hợp đồng Dữ liệu (Interfaces)

1. **Module 1 — Tello Video & Telemetry Receiver (`tello_receiver.py`):**
   - Khởi chạy phiên SDK tối giản (`command`, `streamon`, gửi `battery?` mỗi 8 giây nếu cần giữ session, hỗ trợ `streamoff` sạch khi thoát).
   - Chạy pipeline GStreamer `appsink drop=true max-buffers=1 sync=false` với `avdec_h264 max-threads=1`, gắn ngay `rx_ns = time.clock_gettime_ns(CLOCK_MONOTONIC_RAW)` và tăng bộ đếm `frame_id` ngay tại callback `new-sample`, đẩy vào `LatestFrameBuffer`.
   - Chạy luồng UDP `8890` phân tích chuỗi ASCII lưu vào ring buffer 50 phần tử `(ts_ns, pitch, roll, yaw, tof, h, bat, templ, temph, vgx, vgy, vgz)`.
2. **Module 2 — Preprocessing (`preprocessor.py`):**
   - Sở hữu 2 vùng nhớ `in_bufs[0..1]` kích thước `(640, 640, 3)` `uint8` tô sẵn `(114, 114, 114)`.
   - Chạy `cv2.resize(rgb_960x720, (640, 480), dst=in_bufs[slot][80:560, :], interpolation=cv2.INTER_AREA)`.
   - Nếu chế độ CMC được bật trong cấu hình thử nghiệm, đồng thời tạo ảnh xám `480×360` (`downscale=2`) hoặc `320×240` (`downscale=3`).
3. **Module 3 — Hailo Inference (`hailo_detector.py`):**
   - Mở `VDevice` duy nhất một lần lúc khởi động (`multi_process_service=False`), nạp `.hef`, đặt `batch_size=1`, `FormatType.UINT8`, kích hoạt 1 lần duy nhất.
   - Đọc đầu ra `HAILO_NMS`, đổi trục `[ymin, xmin, ymax, xmax] → [x1, y1, x2, y2]`, khử lề letterbox (`y_orig = (y_640 - 80) / 0.6667`, `x_orig = x_640 / 0.6667`), kẹp trong biên `[0..960, 0..720]`, trả về toàn bộ detection có `score >= 0.10` (nuôi ByteTrack Stage 2).
4. **Module 4 — Object Tracking (`tracker_engine.py`):**
   - Thiết kế theo mẫu Strategy Pattern (`BaseTracker.update(detections, frame_gray, dt_frames)`) cho phép hoán đổi nóng giữa **`ByteTrack`**, **`OC-SORT`**, **`BoT-SORT (no ReID)`** và **`SORT`** bằng 1 tham số config mà không sửa phần còn lại của hệ thống.
   - Bao gồm lớp `GatedCMC` bật/tắt được và bộ đếm tuổi mất mục tiêu (`time_since_update`).
5. **Module 5 — Target State Estimation (`state_estimator.py`):**
   - Quản lý chọn/khóa `primary_track_id` (lớn nhất, gần tâm nhất hoặc chỉ định thủ công), giữ chữ ký dự phòng (histogram màu HSV 2D cập nhật chậm $\alpha=0.05$ khi `conf > 0.7` và không chồng lấn).
   - Áp dụng **1€ Filter** lên $(c_x, c_y, w, h)$ và xuất cấu trúc `TargetState`: `track_id`, `bbox_raw`, `bbox_smooth`, `center_norm_xy` ($[-1, 1]$), `velocity_px_s`, `est_distance_m` (kèm cờ độ tin cậy), `confidence`, `status` (`LOCKED | COASTING | OCCLUDED | EXIT_BOUNDARY | LOST`), `frame_rx_ns`, `state_ready_ns`.
6. **Module 6 — Safety Supervisor (`safety_supervisor.py`):**
   - Máy trạng thái hữu hạn xác định (`NOMINAL → DEGRADED → SAFE_HALT`):
     - **Kiểm tra Frame Stale:** `(now_ns - target_state.frame_rx_ns) > 250 ms` → `DEGRADED`; `> 500 ms` → `SAFE_HALT`.
     - **Kiểm tra Mất kết nối:** Không có gói UDP `8890` quá `1.5 s` hoặc không có frame mới quá `1.0 s` → `SAFE_HALT`.
     - **Kiểm tra Nhiệt độ & Nguồn:** Tello `temph >= 82°C` hoặc `bat <= 15%`, hoặc Pi 5 `vcgencmd get_throttled != 0x0` / nhiệt độ CPU `>= 78°C` → phát cảnh báo `THERMAL/POWER_FAULT` và dừng mô phỏng/stream an toàn.
     - **Kiểm tra Dữ liệu không hợp lệ:** Lọc `NaN`/`Inf`, tọa độ ngoài biên, nhảy vị trí phi vật lý (`> 35%` khung hình trong 1 frame khi không có cờ tái khóa), hoặc `status == LOST` → ép đầu ra điều khiển mô phỏng về `0` (trạng thái `HOVER_SAFE`).
7. **Module 7 — Simulation & Visualization (`sim_visualizer.py`):**
   - **Virtual Feedback Control Simulator:** Mô hình hóa động học đơn giản hóa 4 bậc tự do (yaw rate, forward/lateral/vertical velocity) nhận sai số chuẩn hóa `(e_x, e_y, e_size)` kèm **độ trễ thực đo được và jitter thực từ luồng video** để đánh giá độ vọt lố (overshoot), dao động (oscillation) và biên độ ổn định của bộ điều khiển PID/PD ảo — hoàn toàn cô lập, **không kết nối tới socket `8889`**.
   - **Visualizer & Telemetry Logger:** Chạy trên luồng riêng giới hạn 10 Hz (hoặc tắt hoàn toàn ở chế độ `--headless` khi benchmark), ghi log CSV/JSONL từng frame để vẽ đồ thị latency/jitter sau thử nghiệm.

---

## 9. GitHub Repository Analysis

Tất cả các kho lưu trữ dưới đây đều đã được kiểm tra trạng thái hoạt động, ngày commit gần nhất, số issue mở, đọc trực tiếp mã nguồn trọng yếu và tách bạch rõ phần **đã chạy thực tế trên phần cứng Pi** với phần **chỉ chạy trên desktop hoặc tuyên bố của tác giả** (dữ liệu truy vấn ngày `2026-11-27`).

### 9.1. Nhóm Kho lưu trữ DJI Tello

| Repository | Stars | Open Issues | Commit gần nhất | Trạng thái & Tương thích Pi 5 | Kết quả kiểm toán mã nguồn & Thực tế chạy phần cứng |
| :--- | :---: | :---: | :---: | :--- | :--- |
| [damiafuentes/DJITelloPy](https://github.com/damiafuentes/DJITelloPy) | 1,494 | 40 | `2025-01-27` | Bảo trì chậm (PyPI `2.5.0` dừng từ `2023-06`). Chạy được trên ARM64 nhưng vướng `av` trên Python 3.11/3.12. | **Code chạy thực tế** (cộng đồng rộng). Đọc `tello.py` phát hiện 4 lỗi: `frame.to_image()` PIL RGB swap, thiếu `nobuffer`, `stop()` treo khi mất stream, và bug `time.sleep(diff)` ở L448. **Chưa có benchmark Pi 5.** |
| [dji-sdk/Tello-Python](https://github.com/dji-sdk/Tello-Python) | 1,451 | 60 | `2019-02-15` | **Ngừng bảo trì (Obsolete).** Python 2.7 + C++ Boost.Python `libh264decoder`. | Không tương thích Pi OS Bookworm/Trixie; chỉ đọc để tham khảo khung gói 1460B. |
| [hanyazou/TelloPy](https://github.com/hanyazou/TelloPy) | 721 | 38 | **`2026-10-03`** | **Hoạt động trở lại** (`0.7.0`). Dùng giao thức nhị phân dịch ngược (`UDP 6038`), không phải SDK văn bản. | Có cơ chế cắt 2-byte header video (`data[2:]`) và bỏ gói lệch đồng bộ. Đã chạy trên Pi Zero W; không khuyến nghị nếu muốn bám chuẩn SDK 1.3 chính thức. |
| [clydemcqueen/tello_ros](https://github.com/clydemcqueen/tello_ros) | 227 | 29 | `2025-08-23` | **Hoạt động tốt** (ROS 2 C++ + Boost.Asio). | Mã nguồn `video_socket.cpp` + `H264Decoder` (`libavcodec` trực tiếp ra `BGR24`) **sạch và chuẩn nhất** trong các repo Tello; xác nhận cấu trúc 1460B + SPS 8B + PPS 13B. |
| [robagar/tello-asyncio](https://github.com/robagar/tello-asyncio) | 30 | 0 | `2023-12-22` | Ổn định, ít hoạt động (PyPI `2.1.3`, thuần Python `asyncio`). | Kiến trúc UDP `8889/8890/11111` sạch nhất bằng Python 3, không ép cài `cv2`/`av`. Tham khảo tuyệt vời để tự viết Module 1 gọn nhẹ. |
| [dronefreak/dji-tello-target-tracking](https://github.com/dronefreak/dji-tello-target-tracking) | 56 | 0 | `2025-11-11` | Còn cập nhật (Python + `DJITelloPy` + centroid tracker + PID). | Có chế độ giả lập webcam, nhưng dùng centroid đơn giản (không phải ByteTrack/CMC) và **không có bằng chứng test trên Pi 5 + Hailo**. |
| [Norbera0/Tello-Horizontal-Autonomous-Navigation-PID](https://github.com/Norbera0/Tello-Horizontal-Autonomous-Navigation-PID) | 1 | 0 | `2025-05-05` | Chạy trên Pi Zero 2W Bookworm (`nmcli`). | **Phát hiện quan trọng khi đọc code:** Dù tiêu đề là Tello, `cam_handler.py` thực chất đọc **Pi Camera cục bộ (`VideoCapture(DEVICE_ID)`)**, KHÔNG giải mã video Wi-Fi của Tello! |
| [microlinux/tello](https://github.com/microlinux/tello) | 173 | 2 | `2025-04-27` | Chỉ gửi lệnh chữ, **không có video**. | Tác giả ghi rõ trong README: *"I do not own a Tello"* — **chưa chạy kiểm chứng phần cứng bởi tác giả**. |

### 9.2. Nhóm Kho lưu trữ Hailo-8/8L & Tracking trên Raspberry Pi 5

| Repository | Stars | Commit gần nhất | Trạng thái & Tương thích Pi 5 + H8/H8L | Kết quả kiểm toán mã nguồn & Thực tế chạy phần cứng |
| :--- | :---: | :---: | :--- | :--- |
| [hailo-ai/hailo-rpi5-examples](https://github.com/hailo-ai/hailo-rpi5-examples) | 959 | `2026-01-25` | **ĐÃ NGỪNG BẢO TRÌ (`Outdated Repository`).** | Chỉ đọc tham khảo lịch sử; **không khởi tạo dự án mới từ đây**. |
| [hailo-ai/hailo-apps](https://github.com/hailo-ai/hailo-apps) | 541 | **`2026-11-25`** | **Hoạt động mạnh nhất (Khuyến nghị chính thức).** Thay thế `hailo-rpi5-examples`. | Đã kiểm toán mã nguồn: có cả GStreamer (`hailo-detect`, `hailo-tiling`) lẫn standalone async `HailoInfer` + `BYTETracker` + `YOLO26`. Xác nhận nhánh `udp://` hardcode `rtph264depay` (cần sửa cho Tello). |
| [hailo-ai/hailo_model_zoo](https://github.com/hailo-ai/hailo_model_zoo) | 727 | **`2026-11-15`** | **Hoạt động mạnh.** **Bắt buộc dùng nhánh `v2.x` (`v2.20.0`)** cho Hailo-8/8L (`master` là Hailo-10/15). | Nguồn gốc chuẩn của 62 HEF detection, file `.alls` (`normalization1`, `nms_postprocess`), và `repvgg_a0_person_reid_512`. |
| [hailo-ai/tappas](https://github.com/hailo-ai/tappas) | 205 | `2026-10-26` | **Hoạt động mạnh.** Dùng bản `v4.24.0` cho Hailo-8/8L. | Chứa mã nguồn C++ của `hailotracker`, `hailocropper`, `hailotilecropper` và `libyolo_hailortpp_postprocess.so`. |
| [pierrosimonestd-cpu/hailo-uav-tracker](https://github.com/pierrosimonestd-cpu/hailo-uav-tracker) | 0 | `2026-09-21` | **Chất lượng kỹ thuật rất cao dù 0 sao.** Đã chạy thực trên **Pi 5 4GB + Hailo-8L**. | Cung cấp benchmark UAV thật đầy đủ p50/p95/p99 (`yolov8n: 13.8 ms`, `yolov8s: 20.2 ms`), script DFC custom, và ablation `INTER_AREA`. Bằng chứng thực nghiệm đáng tin cậy. |
| [aaronk2001/yolov8-hailo-pi5](https://github.com/aaronk2001/yolov8-hailo-pi5) | 1 | `2026-10-09` | Gọn (~300 dòng Python), đã chạy thực trên **Pi 5 16GB + Hailo-8L (HailoRT 4.23.0)**. | Kết hợp `InferVStreams` + `supervision` ByteTrack; chỉ rõ lỗi hiệu năng gọi `activate()` mỗi frame (`80.99 → 144.74 FPS`) và lỗi đảo trục `[y0, x0, y1, x1]`. |
| [DanielDubinsky/yolo26_hailo](https://github.com/DanielDubinsky/yolo26_hailo) | 41 | `2026-02-18` | Đã chạy kiểm chứng COCO val2017 thực trên **Pi 5 + Hailo-8L**. | Nguồn duy nhất có số liệu mAP INT8 + FPS E2E đầy đủ cho `YOLO26n/s/m/l` trên Pi 5 + H8L. |
| [Seeed-Projects/YOLOv11-Hailo-Tracker](https://github.com/Seeed-Projects/YOLOv11-Hailo-Tracker) | 13 | `2026-01-20` | Đã chạy thực trên HailoRT `4.23.0`. | Tham khảo tốt cho kết hợp YOLOv11 + ByteTrack + ước lượng vận tốc trên Hailo. |
| [MatinRafiei/pi5-hailo-yolo-tracker](https://github.com/MatinRafiei/pi5-hailo-yolo-tracker) | 3 | `2026-06-01` | Đã chạy thực trên **Pi 5 + Hailo-8L** (Python & C++). | Kết hợp `YOLO26n` + BoT-SORT + làm mượt EMA; có đối chiếu tốc độ Python (~20 ms) vs C++ (~15–16 ms). |
| [mikel-brostrom/boxmot](https://github.com/mikel-brostrom/boxmot) & [cj-mills/cjm-byte-track](https://github.com/cj-mills/cjm-byte-track) | Rất cao | Hoạt động liên tục | Tương thích tốt ARM64 / Pi 5 (`cjm-byte-track` có sẵn wheel trên `piwheels.org`). | `boxmot` là công cụ lý tưởng để benchmark công bằng `ByteTrack`, `OC-SORT`, `BoT-SORT` trên cùng 1 khung code Python/C++. |
| [DeGirum/hailo_examples](https://github.com/DeGirum/hailo_examples) | 65 | `2025-10-29` | **CẢNH BÁO PHỤ THUỘC VENDOR:** DeGirum ngừng hoạt động & đóng AI Hub/Cloud Compiler từ `30/09/2026`. | Chỉ đọc tham khảo thuật toán ghép mảnh tile; **không phụ thuộc vào PySDK/Cloud của DeGirum**. |

---

## 10. Detailed Implementation Roadmap (6 Phases — Tránh viết lại kiến trúc)

Để tránh phải viết lại toàn bộ hệ thống khi mở rộng, nguyên tắc xuyên suốt là **đóng băng giao diện dữ liệu (`FramePacket`, `DetectionBatch`, `TrackList`, `TargetState`) và `LatestFrameBuffer` ngay từ Phase 1**.

### Phase 1: Tello Connectivity & Deterministic Video Ingestion
- **Công việc cụ thể:**
  1. Cấu hình Pi 5: cài Active Cooler + nguồn 5V/5A, bật `dtparam=pciex1_gen=3`, cấu hình Ethernet/USB Wi-Fi dự phòng, tắt `wifi.powersave 2` và vá `bgscan` NetworkManager cho `wlan0`.
  2. Xây dựng **Module 1** gồm socket UDP mỏng cho `8889` (`command`, `streamon`, `streamoff`) + luồng telemetry `8890` + **GStreamer `PyGObject` receiver** (`h264parse ! avdec_h264 max-threads=1 ! videoconvert ! RGB ! appsink drop=true max-buffers=1 sync=false`) đẩy vào `LatestFrameBuffer`.
  3. Ghi lại **bộ video thử nghiệm chuẩn (Golden Dataset)** gồm 5 kịch bản (đứng yên/đi bộ, Tello xoay yaw nhanh, che khuất một phần & toàn phần, ra/vào khung hình, thay đổi khoảng cách xa–gần) kèm file telemetry `8890` đồng bộ timestamp.
- **Tiêu chí nghiệm thu (Exit Gate):** Chạy liên tục 10 phút trên bàn (có quạt USB thổi mát Tello để `temph < 75°C`) không treo `stop()`, không sai kênh màu, đo được FPS thực nhận (`~22–30 FPS`), jitter RFC 3550, và `vcgencmd get_throttled == 0x0`.

### Phase 2: Hailo-8/8L Integration & Local Latency Profiling
- **Công việc cụ thể:**
  1. Cài `hailo-all` (nhánh Hailo-8/8L), khóa `numpy==1.26.4`, kiểm tra `lspci -vv` xác nhận `Speed 8GT/s, Width x1` và `dmesg | grep hailo` không lỗi page size 16 KB.
  2. Xây dựng **Module 2 (Pre-allocated `INTER_AREA` RGB Letterbox)** và **Module 3 (`PingPongHailoYOLOv8` với `run_async`, `BS=1`)**.
  3. Tải HEF chính thức `yolov8n.hef` và `yolov8s.hef` (`v2.20.0`), xác minh chuyển đổi trục `[ymin, xmin, ymax, xmax]`, bỏ đệm letterbox, và **kiểm tra ngưỡng NMS của HEF** (biên dịch lại `.hef` với `score_threshold=0.10` trên máy x86_64 nếu cần để chuẩn bị cho Phase 3).
- **Tiêu chí nghiệm thu (Exit Gate):** Chạy trực tiếp từ luồng Tello (và phát lại Golden Dataset), tổng thời gian xử lý cục bộ (`Decode + Preprocess + Hailo Async + Unpad`) **P95 `< 28 ms`** (dưới khung 33.3 ms của 30 fps), CPU tổng `< 45%`, không tăng RAM theo thời gian (no memory leak).

### Phase 3: Pluggable Object Tracking & Comparative Benchmark
- **Công việc cụ thể:**
  1. Xây dựng **Module 4** với giao diện `BaseTracker` hỗ trợ bù `dt` động cho Kalman khi có frame bị bỏ qua.
  2. Tích hợp tuần tự: (a) **ByteTrack** (`cjm-byte-track` / `boxmot`) làm baseline; (b) **OC-SORT** (`boxmot`); (c) **BoT-SORT (`with_reid=False`)** kèm lớp **`GatedCMC`** (`sparseOptFlow`, `downscale=2` và `downscale=4`); (d) Ghi nhận thêm mốc đối chiếu `SORT`, `KCF`, `CSRT` (và `TrackerVit` tùy chọn).
  3. Chạy trọn bộ benchmark offline 2 pha (Mục 11) trên **cùng Golden Dataset & cùng tệp Detection đã lưu từ Hailo-8L**, kèm thí nghiệm ablation `CMC=OFF` vs `Gated CMC=ON`.
- **Tiêu chí nghiệm thu (Exit Gate):** Có bảng số liệu thực nghiệm thật trên Pi 5 (HOTA, IDF1, IDSW, P50/P95/P99 latency, CPU%) làm bằng chứng chọn cấu hình tracker tối ưu.

### Phase 4: Target State Estimation & Stability Hardening
- **Công việc cụ thể:**
  1. Xây dựng **Module 5**: logic chọn/khóa `primary_track_id`, bổ sung **1€ Filter** tách riêng cho đầu ra `(c_x, c_y, w, h)` (khử rung hộp INT8), máy trạng thái `LOCKED / COASTING / OCCLUDED / EXIT_BOUNDARY / LOST` với giới hạn tắt dần vận tốc và giữ chữ ký màu HSV dự phòng khi tái khóa.
  2. Hiệu chuẩn camera Tello `960×720` bằng bàn cờ OpenCV để lấy ma trận nội tại $\mathbf{K}$, xây dựng bộ nội suy telemetry `8890` và kiểm thử sai số ước lượng khoảng cách tương đối.
- **Tiêu chí nghiệm thu (Exit Gate):** Khi mục tiêu đứng yên, độ lệch chuẩn jitter tâm hộp giảm `>= 60%` sau 1€ Filter; khi mục tiêu di chuyển đột ngột, trễ pha do bộ lọc `< 1.5 frame`; mất detection 5 frame không gây nhảy đột biến vận tốc.

### Phase 5: Closed-Loop Feedback Simulation (Không phát lệnh bay thật)
- **Công việc cụ thể:**
  1. Xây dựng **Module 7 (Virtual Feedback Simulator)**: mô hình động học tuyến tính/bậc nhất của Tello (giới hạn tốc độ yaw/pitch/roll/throttle thực tế) tiêu thụ **tọa độ mục tiêu thực + timestamp thực + độ trễ/jitter Wi-Fi đo thật** từ Module 5–6.
  2. Thử nghiệm ảnh hưởng của độ trễ E2E (`100 ms` vs `200 ms` vs `400 ms`) và jitter mạng lên độ ổn định vòng phản hồi PD/PID ảo (vẽ đáp ứng bước, đo độ vọt lố, kiểm tra giới hạn khuếch đại gây dao động tự kích).
- **Tiêu chí nghiệm thu (Exit Gate):** Xác minh qua kiểm tra mã nguồn tĩnh rằng Module 7 **không có bất kỳ tham chiếu nào tới socket `UDP 8889`**; chứng minh được biên độ ổn định của bộ điều khiển ảo dưới độ trễ E2E thực đo bằng GPIO LED flash.

### Phase 6: Safety Validation & Supervised Readiness Protocol
- **Công việc cụ thể:**
  1. Xây dựng & ép lỗi (Fault Injection) cho **Module 6 (Safety Supervisor)**:
     - Rút nguồn/ngắt Wi-Fi Tello đột ngột → xác nhận chuyển `SAFE_HALT` trong `< 1.0 s`.
     - Chèn độ trễ giả `300 ms` / `600 ms` vào luồng frame → xác nhận kích hoạt `DEGRADED` / `SAFE_HALT`.
     - Che kín ống kính Tello / đưa mục tiêu ra khỏi khung hình → xác nhận chuỗi chuyển đổi `COASTING → OCCLUDED → LOST` và đầu ra điều khiển ảo về `0.0` tức thì.
     - Đưa dữ liệu lỗi (`NaN`, box ngoại cỡ, `temph = 85°C`, `bat = 12%`) → xác nhận chặn 100% đầu ra không hợp lệ.
  2. **Quy trình an toàn giám sát:** Mọi thử nghiệm ghi hình ngoài bàn test (bay thủ công có người điều khiển giữ tay cầm/điện thoại giám sát trong không gian kín, có lưới bảo hộ, có người điều khiển kinh nghiệm luôn sẵn sàng cắt khẩn cấp) chỉ thu dữ liệu thụ động; mọi đánh giá điều khiển khép kín tiếp tục giữ ở môi trường mô phỏng.

---

## 11. Benchmark Methodology (Đo lường Công bằng & Xác định Bottleneck)

### 11.1. Phương pháp Benchmark So sánh Tracker 2-Pha (Deterministic Offline Replay)

Bay trực tiếp để so sánh từng tracker là **không công bằng** vì mất gói UDP, ánh sáng và độ rung thay đổi giữa các lần bay. Quy trình khoa học chuẩn gồm 3 bước:
1. **Ghi bộ Golden Dataset từ Tello thật (`960×720@30fps`):** Gồm 5 nhóm kịch bản thách thức + nhãn Ground Truth (có thể gắn nhãn bán tự động bằng CVAT trên các đoạn 30–60 giây) và bổ sung kiểm chứng chéo trên các tập chuẩn công khai **VisDrone2019-MOT**, **UAVDT**, **UAV123 (UAV20L)**.
2. **Chạy suy luận Hailo-8L ĐÚNG 1 LẦN DUY NHẤT:** Xuất toàn bộ detection thô `(frame_id, rx_ns, x1, y1, x2, y2, score, class_id)` với ngưỡng NMS thấp (`conf >= 0.10`) ra file MOTChallenge `.txt`/JSON.
3. **Phát lại đồng nhất (Identical Replay) trên chính Raspberry Pi 5:** Khóa chế độ CPU (`performance` governor), tắt GUI (`headless`), chạy lần lượt từng tracker (`SORT`, `ByteTrack`, `OC-SORT`, `BoT-SORT-noReID [CMC=OFF]`, `BoT-SORT-noReID [Gated CMC downscale=2 & 4]`, `DeepSORT`, và nhóm SOT `KCF / CSRT / TrackerVit` khởi tạo từ frame 0) đọc cùng file detection + cùng frame ảnh.

### 11.2. Bộ chỉ số Đánh giá Bắt buộc

- **Độ chính xác Tracking (tính bằng [`JonathonLuiten/TrackEval`](https://github.com/JonathonLuiten/TrackEval)):**
  - **HOTA** ($\sqrt{\text{DetA} \cdot \text{AssA}}$): Chỉ số cân bằng tốt nhất giữa phát hiện và duy trì ID.
  - **IDF1:** Đo trực tiếp độ ổn định gắn đúng 1 ID duy nhất vào mục tiêu chính suốt chuỗi video.
  - **MOTA, MOTP, IDSW (Identity Switches), Frag (Fragmentations):** Mỗi lần IDSW là một rủi ro chuyển hướng nhầm trong vòng phản hồi.
- **Hiệu năng Hệ thống thực trên Pi 5:**
  - `P50 / P95 / P99 / Max` độ trễ từng module (`T_decode`, `T_prep`, `T_hailo`, `T_cmc`, `T_track`, `T_est`) và **True Glass-to-Decision Latency** (đo bằng GPIO LED flash).
  - **FPS thực tế (Effective System FPS)**, **RFC 3550 Jitter (ms)**, **Upstream Drop %**, **App Drop %**.
  - **Tải CPU từng nhân (`psutil`)**, **Peak RSS RAM (MB)**, **Nhiệt độ SoC & cờ throttle (`vcgencmd measure_temp`, `vcgencmd get_throttled`)**.

### 11.3. Quy trình Xác định Bottleneck trên Pi 5 (`aarch64`)

1. **Vòng ngoài (Coarse Timers):** Dùng `CLOCK_MONOTONIC_RAW` đo thời gian giữa 7 ranh giới module để thấy ngay khâu nào vượt ngân sách `33.3 ms`.
2. **Kiểm tra GStreamer:** Chạy biến môi trường `GST_TRACERS="latency(flags=pipeline+element)" GST_DEBUG=GST_TRACER:7` để nhìn chính xác micro-giây của `h264parse`, `avdec_h264`, `videoconvert`.
3. **Kiểm tra NPU Hailo:** Bật `HAILO_MONITOR=1` và chạy `hailortcli monitor` ở terminal thứ hai để kiểm tra % bận của NPU và device FPS thực tế.
4. **Hồ sơ hóa Python/C++ trực tiếp không dừng dịch vụ:** Dùng [`py-spy`](https://github.com/benfred/py-spy) (`sudo py-spy record -o flame.svg --native --subprocesses --pid <PID>`) — hỗ trợ `aarch64` bản địa để soi xuyên qua tầng Python xuống tận `libhailort`, `libavcodec` và `libopencv`, kết hợp [`line_profiler`](https://github.com/pyutils/line_profiler) khi cần soi từng dòng sao chép bộ nhớ.

---

## 12. Technical Risks and Mitigation

| Rủi ro kỹ thuật | Mức độ nghiêm trọng | Dấu hiệu nhận biết | Biện pháp giảm thiểu đã xác minh |
| :--- | :---: | :--- | :--- |
| **1. Giả định nhầm tính năng Tello EDU (`SDK 2.0`) trên Tello thường (`TLW004`)** | Cao | Gửi `ap`, `setfps`, `downvision`, `motoron` nhận `'unknown command'`. | Khóa danh sách lệnh chỉ dùng **SDK 1.3**; thiết kế cấu hình mạng dùng `wlan0` (Tello AP) + `eth0`/`wlan1` (SSH); làm mát bench test bằng quạt USB ngoài. |
| **2. Sụp đổ liên kết Wi-Fi 2.4 GHz khi bay (Airborne EMI + NM 1.52.1 `bgscan`)** | Rất cao | Bench test 22 fps nhưng bay thực tế tụt xuống ~8 fps, mất gói, `wpa_supplicant` crash. | Tắt `wifi.powersave 2`, tắt MAC randomization & `bgscan` trên Pi OS, tăng `udpsrc buffer-size=524288`, thử nghiệm môi trường ít AP 2.4 GHz, và bật Watchdog `SAFE_HALT` ở Module 6. |
| **3. Dồn hàng đợi độ trễ (Buffer Bloat 300–800 ms)** | Rất cao | Video hiển thị chậm nửa giây so với chuyển động tay; `cv2.imshow` giật cục. | Tuyệt đối không dùng `cv2.VideoCapture("udp://...")`; dùng GStreamer `avdec_h264 max-threads=1` + `appsink drop=true max-buffers=1 sync=false` + `LatestFrameBuffer` + chạy headless. |
| **4. Đứt gãy luồng GStreamer vì `hailo-apps` ép RTP / cắt nhầm 2 byte** | Cao | Pipeline treo không ra frame hoặc ảnh bị nhòe xanh cạnh dưới. | Không dùng `rtph264depay` và **không** dùng `skip-first-bytes=2` cho cổng `11111`; luôn dùng `stream-format=byte-stream` + `h264parse`. |
| **5. Mất 50% hiệu năng Hailo do PCIe Gen 2 / Lỗi page size 16 KB / NumPy 2.x** | Cao | `yolov8s` chỉ ~41 FPS; lỗi `max_desc_page_size 16384`; lỗi `Input buffer size 0`. | Bật `dtparam=pciex1_gen=3` (kiểm tra `lspci -vv`), thêm `force_desc_page_size=4096` vào `hailo_pci.conf`, khóa `numpy==1.26.4` cho `HailoRT 4.23.0`, không gọi `activate()` trong vòng lặp frame. |
| **6. Hailo NMS `conf=0.25` làm "chết đói" ByteTrack Stage-2 & Đảo trục tọa độ** | Cao | Mục tiêu hơi nhòe lập tức đứt ID; bounding box vẽ lệch hoàn toàn. | Đổi trục `[ymin, xmin, ymax, xmax] → [x1, y1, x2, y2]`; hạ ngưỡng NMS xuống `0.10–0.15` (biên dịch custom HEF trên máy x86_64) để nuôi Stage-2 của ByteTrack. |
| **7. CMC làm hỏng tracking khi mục tiêu lớn / nền trơn / parallax trong nhà** | Trung bình–Cao | Track bị giật ngược chiều chuyển động hoặc nhảy ID dù mục tiêu rõ. | Bắt buộc dùng **Gated CMC** (tự tắt khi diện tích mục tiêu `> 40%`, inlier thấp hoặc ma trận biến đổi vượt biên vật lý) và xác minh bằng thí nghiệm A/B ablation. |
| **8. Pi 5 bóp xung nhiệt (`85°C`) hoặc tụt áp nguồn (`3A PSU`)** | Cao | Latency đột ngột tăng 1.5× sau 1 phút, rớt PCIe Hailo. | Dùng bắt buộc **Active Cooler** + nguồn **5V/5A (27W USB-PD)**; Module 6 giám sát `vcgencmd get_throttled == 0x0` liên tục. |
| **9. Quá nhiệt Tello khi chạy thử nghiệm tĩnh trên bàn** | Trung bình–Cao | `temph` chạm `85–90°C`, Tello tự tắt nguồn giữa chừng. | Tello thường không có lệnh `motoron`; đặt quạt USB mini thổi trực tiếp vào thân Tello suốt quá trình test bench và đặt cảnh báo ở `temph >= 82°C`. |

---

## 13. Final Recommended Architecture & Direct Answers to the 8 Conclusion Questions

### 13.1. Trả lời trực tiếp 8 câu hỏi kết luận cốt lõi

1. **Kiến trúc nào phù hợp nhất với DJI Tello + Pi 5 + Hailo?**
   Kiến trúc **đơn tiến trình Python, 4 luồng tách biệt (Single-Process Multi-Threaded Pipeline)** gồm 7 module độc lập giao tiếp qua `LatestFrameBuffer` (dung lượng 1, drop-oldest): **GStreamer `PyGObject` (nhận H.264 Annex-B `11111` ra `RGB`) + Socket UDP mỏng (`8889/8890`) → OpenCV NEON `INTER_AREA` Letterbox (`uint8`) → HailoRT Python Async (`run_async`, Ping-Pong Double Buffering, `BS=1`) → Pluggable MOT Tracker + Gated CMC trên CPU → Target State Estimator (1€ Filter) → Safety Supervisor → Virtual Feedback Simulator (cô lập hoàn toàn khỏi socket lệnh drone)**.
2. **Nên sử dụng YOLO nào?**
   - **Lựa chọn chính:** **`YOLOv8s` (`640×640` INT8 HEF)** trên Hailo-8L (`~49.5 FPS` / `~20.2 ms` E2E thực trên Pi 5, mAP INT8 `43.9` — cân bằng tốt nhất giữa độ chính xác vật thể nhỏ và biên an toàn dưới `33.3 ms`). Nếu cần dư giả tối đa cho CMC hoặc thêm tác vụ trên Hailo-8L, chọn **`YOLOv8n`** (`~72.7 FPS` / `~13.8 ms`). Nếu dùng **Hailo-8 (26 TOPS)**, ưu tiên **`YOLOv11s`** (`~19 ms` inference, mAP INT8 `45.1`) hoặc biên dịch custom **`YOLOv8s` chữ nhật `960×736`** cho mục tiêu ở xa.
   - **Không chọn làm mặc định giai đoạn đầu:** `YOLO26` (mất nhiều mAP hơn khi lượng tử hóa INT8 trên `s/m/l` và bỏ qua HailoRT C++ NMS).
3. **Nên sử dụng tracker nào?**
   - Khởi đầu (Phase 3 Baseline): **ByteTrack** (hạ NMS HEF xuống `0.10–0.15`, bổ sung bù `dt` động cho Kalman) — siêu nhẹ (`< 3 ms`), dễ kiểm soát.
   - Đích đến khuyến nghị sau benchmark thực nghiệm: **BoT-SORT không ReID (`with_reid=False`)** dùng **Gated Downscaled `sparseOptFlow` CMC** (kết hợp ý tưởng **ORU/OCR của OC-SORT** nếu kịch bản có nhiều chuyển động phi tuyến/che khuất lâu). Không chạy ReID CNN mỗi frame trên CPU Pi 5.
4. **Có cần kết hợp Optical Flow và Kalman Filter không?**
   - **Kalman Filter:** **BẮT BUỘC** (là xương sống của ByteTrack/OC-SORT/BoT-SORT để dự đoán vị trí, bù frame skip và nội suy `COASTING`), kết hợp **1€ Filter** ở đầu ra Module 5 để khử rung bounding box.
   - **Optical Flow:** **CHỈ dùng Sparse Pyramidal Lucas-Kanade (`calcOpticalFlowPyrLK`) thu nhỏ (`480×360` / `320×240`) cho Gated CMC** (chống nhảy ID khi drone quay yaw/rung) và **bật dựa trên kết quả thực nghiệm A/B**; **KHÔNG** dùng Dense Optical Flow (`Farneback`) vì làm bão hòa 4 nhân CPU Pi 5, và **KHÔNG** cần dùng Optical Flow để chạy xen kẽ bỏ qua frame YOLO vì Hailo-8L đã chạy thừa tốc độ 30 FPS của Tello.
5. **Nên dùng OpenCV hay GStreamer để nhận video?**
   **Chọn GStreamer (`gi.repository.Gst` với `appsink drop=true max-buffers=1 sync=false`, `h264parse`, `avdec_h264 max-threads=1`)**. OpenCV `cv2.VideoCapture("udp://...")` bỏ qua `CAP_PROP_BUFFERSIZE`, dễ treo trên luồng H.264 lỗi và bản `pip` thiếu `WITH_GSTREAMER=ON`.
6. **Làm thế nào giảm latency?**
   Xếp theo thứ tự tác động thực tế từ lớn nhất đến nhỏ nhất: (1) Loại bỏ hoàn toàn hàng đợi tích lũy bằng **`appsink drop=true max-buffers=1 sync=false` + `LatestFrameBuffer`** (cắt được `200–600+ ms`); (2) Ép **`avdec_h264 max-threads=1`** (cắt `100+ ms` trễ frame-threading); (3) Tắt `wifi.powersave 2` & giữ môi trường 2.4 GHz sạch; (4) Bật **`dtparam=pciex1_gen=3`**, giữ **`batch_size=1`**, chạy **`run_async` Ping-Pong**, và giữ **UINT8 normalization + C++ NMS trong HEF**; (5) Chạy **headless** (tách hoàn toàn `cv2.imshow` khỏi vòng xử lý chính).
7. **Những bottleneck lớn nhất là gì?**
   - **Toàn hệ thống (E2E):** Đường truyền **Wi-Fi 2.4 GHz + mã hóa H.264 trên Myriad 2 của Tello (`80–219 ms`)** chiếm >80–90% tổng trễ và gây suy giảm băng thông nặng nhất khi bay có nhiễu EMI.
   - **Cục bộ trên Pi 5 (nếu cấu hình sai):** Hàng đợi giải mã/OpenCV (300–800 ms), chạy sai PCIe Gen 2 (mất 2× tốc độ Hailo), chạy hậu xử lý NMS hoặc ReID CNN bằng Python trên CPU, hiển thị `cv2.imshow` qua XWayland trên luồng chính, và bóp xung nhiệt khi thiếu Active Cooler.
8. **Nên triển khai theo thứ tự nào để tránh phải viết lại toàn bộ hệ thống?**
   Triển khai đúng theo **6 Phase ở Mục 10**, nhưng **đóng băng sớm 3 thành phần nền tảng ngay trong tuần đầu (Phase 1)**: (1) Hợp đồng dữ liệu bất biến (`FramePacket`, `DetectionBatch`, `TargetState`) gắn `CLOCK_MONOTONIC_RAW`; (2) `LatestFrameBuffer` + bộ ghi/phát lại Golden Dataset (`replay_source.py` dùng chung giao diện với `tello_receiver.py`); (3) Giao diện trừu tượng `BaseTracker`. Nhờ đó mọi thử nghiệm mô hình YOLO mới (Phase 2), đổi tracker/CMC (Phase 3), tinh chỉnh 1€ Filter (Phase 4), mô phỏng phản hồi (Phase 5) và tiêm lỗi an toàn (Phase 6) đều cắm nóng được mà không phải sửa kiến trúc gốc.

---

### 13.2. Phương án Khuyến nghị Chính & Hai Phương án Dự phòng

| Hạng mục | **PHƯƠNG ÁN CHÍNH (Khuyến nghị)**<br>*Hybrid GStreamer + HailoRT Async Python* | **PHƯƠNG ÁN DỰ PHÒNG 1**<br>*Pure-Python `venv` (Low-Delay PyAV + HailoRT)* | **PHƯƠNG ÁN DỰ PHÒNG 2**<br>*Full C++ GStreamer TAPPAS / ROS 2* |
| :--- | :--- | :--- | :--- |
| **Video Ingestion** | GStreamer `PyGObject` (`h264parse ! avdec_h264 max-threads=1 ! RGB ! appsink drop=true`). | Custom `PyAV` (`fflags=nobuffer`, `flags=low_delay`, `to_ndarray(format="rgb24")`) + watchdog tự nối lại. | Pipeline C++ `hailo-apps` đã vá `SOURCE_PIPELINE` (bỏ `rtph264depay`), hoặc ROS 2 C++ `clydemcqueen/tello_ros`. |
| **Detection (Hailo)** | `YOLOv8s` (hoặc `YOLOv8n`) HEF `BS=1`, `run_async` Ping-Pong, NMS C++ `conf=0.10`. | Giống Phương án chính (`HailoRT` Python Async `BS=1`, `numpy==1.26.4`). | GStreamer `hailocropper ! hailonet ! hailofilter` C++ zero-overhead. |
| **Tracking & CMC** | `ByteTrack` (baseline) → `BoT-SORT (no ReID)` + `Gated Sparse LK CMC` + `OC-SORT` benchmark qua `boxmot`. | Giống Phương án chính (dễ dàng đổi tracker hoàn toàn trong Python). | C++ `hailotracker` (JDE Kalman + IoU tích hợp sẵn trong TAPPAS) hoặc port C++ `OC_SORT_CPP` / `boxmot --tracker-backend cpp`. |
| **State Est. & Sim** | Python Module 5 (1€ Filter + Telemetry `8890`) → Module 6 (Safety) → Module 7 (Sim). | Giống Phương án chính. | Trích xuất metadata tại GStreamer pad probe đẩy qua hàng đợi bất đồng bộ sang bộ mô phỏng Python/C++. |
| **Ưu điểm nổi bật** | Độ trễ giải mã thấp & phục hồi mất gói H.264 ổn định nhất; cực kỳ linh hoạt cho nghiên cứu tracker, CMC ablation và benchmark khoa học. | Đóng gói hoàn toàn trong Python `venv` tiêu chuẩn, không cần cài `python3-gi` cấp hệ thống (`--system-site-packages`). | Tải CPU Pi 5 **thấp nhất** và hiệu năng sát phần cứng nhất; sẵn sàng nếu sau này cần mở rộng sang nhiều camera hoặc Tiling `3×2` tốc độ cao. |
| **Khi nào chuyển sang phương án này?** | **Mặc định cho toàn bộ lộ trình nghiên cứu 6 Phase.** | Khi gặp rắc rối xung đột gói `PyGObject`/`gi` với môi trường `venv` trên OS Pi mục tiêu. | Khi đo profiling ở Phase 2–3 thấy CPU Pi 5 vượt ngưỡng `> 75%` (ví dụ khi bật `hailo-tiling` cho vật thể siêu nhỏ hoặc tăng thêm tác vụ nặng). |


---

## 14. Phụ lục Chuyên biệt: Bài toán Drone-to-Drone Tracking với AI HAT+ 26T (Hailo-8) & `YOLO26s-P2`

> [!IMPORTANT]
> **Cập nhật theo cấu hình thực tế của dự án:**
> - **Phần cứng xử lý:** Raspberry Pi 5 + **AI HAT+ 26T (Hailo-8, 26 TOPS INT8)** — PCIe Gen 3 x1 tự động kích hoạt qua EEPROM.
> - **Mục tiêu theo dõi:** **Drone mục tiêu bay trên không (Drone-to-Drone / Anti-UAV visual tracking)**.
> - **Mô hình detection đã huấn luyện & chạy được trên Pi 5:** **`YOLO26s-P2`** (biến thể YOLO26s bổ sung đầu nhận diện độ phân giải cao **P2 / stride-4** chuyên dụng cho vật thể rất nhỏ ở khoảng cách xa).

### 14.1. Thay đổi Kiến trúc trọng yếu khi đối tượng là Drone và model là `YOLO26s-P2`

1. **Giải phóng hoàn toàn nút thắt ngưỡng NMS cho ByteTrack / OC-SORT:**
   - Khác với `YOLOv8` dùng HailoRT C++ NMS hay cắt cứng ở `0.25`, `YOLO26` xuất các raw tensor trực tiếp (thiết kế NMS-free dual head) để giải mã trên CPU. Nhờ đó, toàn bộ detection điểm thấp (`0.10–0.45`) của drone khi bị nhòe cánh quạt hoặc bay chéo góc đều đến được tay tracker **mà không cần biên dịch lại `.hef`**.
2. **Bẫy hiệu năng CPU của đầu P2 (`160×160` = 34,000 điểm lưới):**
   - Một mô hình 3 đầu tiêu chuẩn (`P3/8, P4/16, P5/32` ở `640×640`) có `6,400 + 1,600 + 400 = 8,400` ô lưới. Khi thêm đầu **P2/4 (`160×160`)**, riêng P2 đã thêm **`25,600` ô**, nâng tổng lên **`34,000` ô (gấp 4.05×)**.
   - Nếu giải lượng tử (dequantize `uint8/uint16 → float32`), tính `sigmoid` và giải mã bounding box cho toàn bộ `34,000` ô bằng vòng lặp Python trên Pi 5, thời gian hậu xử lý dễ vọt lên **`25–80 ms`** — phá vỡ ngân sách `33.3 ms`.
   - **Giải pháp bắt buộc (Pre-Thresholding trên miền thô):** Quy đổi ngưỡng xác suất $p_{\min}$ (ví dụ `0.10`) ngược sang ngưỡng logit $l_{\min} = \ln\left(\frac{p_{\min}}{1 - p_{\min}}\right)$ (hoặc ngưỡng số nguyên lượng tử $q_{\min} = \text{round}(l_{\min} / s_q + z_q)$), lọc mặt nạ NumPy `idx = np.nonzero(raw_cls > q_min)` **TRƯỚC** khi giải lượng tử và tính tọa độ hộp. Khi chỉ còn vài chục ô vượt ngưỡng thay vì `34,000` ô, thời gian giải mã `YOLO26s-P2` trên Cortex-A76 giảm xuống mức **`~1–3 ms`** *(ước lượng phân tích — cần đo xác minh trực tiếp với cấu trúc tensor thật của file `.hef`)*.
3. **Vấn đề `IoU = 0` trên mục tiêu Drone siêu nhỏ & Giải pháp Buffered-IoU (`B-IoU`):**
   - Với drone mục tiêu kích thước chỉ `20×20` đến `40×40 px` trong khung `960×720`, chỉ cần Tello xoay yaw nhẹ hoặc drone mục tiêu lách ngang `25 px` trong 1 frame, hộp dự đoán Kalman và hộp detection mới sẽ **không chồng lấn nhau (`IoU = 0.0`)** → cả ByteTrack lẫn BoT-SORT dùng IoU thuần đều mất track ngay lập tức.
   - **Khắc phục trong Module 4:** Sử dụng **Buffered-IoU (B-IoU)** — nới rộng đồng tâm hộp dự đoán và hộp detection theo hệ số đệm $b$ (ví dụ $b = 0.3\text{–}0.5$ theo kích thước hộp, hoặc đệm tối thiểu `±12–18 px` với hộp rất nhỏ `< 32 px`) trong ma trận chi phí Hungarian, kết hợp cơ chế **OC-SORT (ORU + OCM + OCR)** để bám sát chuyển động 3D phi tuyến của drone.
4. **Cổng khóa nền trời bắt buộc cho CMC (`Sky-Safe Gated CMC`):**
   - Khi camera Tello hướng lên trời/trần nhà đồng màu để bám drone, ảnh nền gần như không có điểm góc (`goodFeaturesToTrack`). `SkySafeGatedCMC` phải kiểm tra đồng thời 4 cổng an toàn: (1) tỷ lệ diện tích box `< 40%`, (2) số điểm inlier RANSAC `>= 15`, (3) tỷ lệ inlier `>= 0.5`, (4) biên vật lý scale/xoay/tịnh tiến. Khi gặp nền trời trơn, CMC tự động rơi sạch về ma trận đơn vị $\mathbf{I}$ trong `< 1 ms` thay vì tạo biến dạng sai.
5. **Thay đổi mô hình Ước lượng khoảng cách (Module 5):**
   - Mục tiêu là **vật thể bay (airborne)** nên phương pháp chiếu giao điểm mặt phẳng đất ($Z_w = 0$) **không hợp lệ**. Module 5 dùng cặp tín hiệu:
     - **Chính:** Sai số góc nhìn chuẩn hóa $(e_x, e_y) \in [-1, 1]$ và vận tốc góc mục tiêu $(\dot{e}_x, \dot{e}_y)$ đã lọc qua **1€ Filter**.
     - **Phụ (ước lượng cự ly tương đối):** Dựa trên sải cánh/đường chéo vật lý biết trước $D_{\text{drone}}$ của mẫu drone mục tiêu ($Z_c \approx f \cdot D_{\text{drone}} / \sqrt{w^2 + h^2}$), luôn gắn cờ độ bất định cao khi $d_{\text{px}} < 25\text{ px}$ do sai số lượng tử hóa pixel lớn.
6. **Xác minh cấu trúc `.hef` thực tế (Không giả định trước):**
   - Trước khi nối cứng bộ giải mã tensor của `yolo26s-p2.hef`, chạy công cụ `scripts/inspect_hef.py` (hoặc `hailortcli parse-hef <model.hef>`) trên Pi 5 để ghi nhận chính xác tên output vstream, thứ tự trục `(H, W, C)`, kiểu dữ liệu (`UINT8`/`UINT16`/`FLOAT32`), và hệ số `qp_scale`/`qp_zp` nhằm khớp 100% với tệp `.hef` bạn đã biên dịch.


---

## 15. Kết quả Thực nghiệm Đầy đủ (Phase 1–6) trên Phần cứng Thật

Toàn bộ kết quả dưới đây được đo **trực tiếp trên hệ thống phần cứng thật**: **DJI Tello tiêu chuẩn (`TLW004`, SDK 1.3)** + **Raspberry Pi 5 (`BCM2712`, Debian 13 Trixie, Python `3.13.5`)** + **AI HAT+ 26T (`Hailo-8`, `HailoRT 4.23.0`)** chạy mô hình custom **`models/best.hef` (`yolo26s_p2`, 5 contexts, 8 đầu ra `UINT16`)**.

### 15.1. Phase 1 & 2 — Thông lượng Luồng Video, Tối ưu Kiến trúc & Hiệu năng Phần cứng

| Phiên bản tối ưu (đo thực tế trên Pi 5 + Hailo-8 `best.hef`) | `decode` (ms) | `preprocess` (ms) | `infer` (ms) | `postproc` (ms) | `cmc` (ms) | `track` (ms) | `local_e2e` (ms) | FPS xử lý thực | App Drops | Nhiệt độ Pi 5 / Throttle |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **V1 — Tuần tự (Headless, bench)** | — | `4.22` | `30.60` | `0.60` | `8.03` *(nối tiếp)* | `8.65` *(gồm CMC)* | `44.45` | `22.36 FPS` | `0` | `43.9°C` / `0x0` |
| **V2 — Chồng lấp Async CPU/NPU + Async `vcgencmd` (Headless, bench)** | — | `2.72` | `31.20` | `0.50` | `6.65` *(ẩn trong NPU)* | `0.42` | **`34.99`** | **`27.88 FPS`** | `0` | `47.2°C` / `0x0` |
| **V3 — Tello thật + `cv2.imshow` đồng bộ luồng chính (`22:37:25`)** | `1.97` | `2.86` | `30.72` | `0.59` | `8.93` *(ẩn trong NPU)* | `0.55` | `54.15` | `20.55 FPS` | `31.6%` (`489/1,549`) | `56.5°C` / `0x0` |
| **V4 — Tello thật + Tách luồng `hdmi-display` (`22:53:21`, 57.6s)** ★ | **`2.05`** | **`3.03`** | **`31.61`** | **`0.58`** | `10.69` *(ẩn trong NPU)* | **`0.56`** | **`49.68`** *(chu kỳ trung vị `34.04 ms`)* | **`26.68 FPS`** *(luồng Tello `30.02 FPS`)* | **`11.1%`** (`192/1,728`) | **`58.2°C` / `0x0`** |

- **Ghi nhận phần cứng quan trọng:**
  - Bộ giải mã **Native `UINT16` Zero-Dequant** lọc thẳng trên số nguyên cho `34,000` ô lưới (`P2/4–P5/32`) chỉ tốn **`0.50–0.59 ms`** trên ARM Cortex-A76.
  - Sửa lỗi GStreamer `gstcapsfilter` (`Output caps are unfixed, error -5`) bằng chuỗi `udpsrc address=0.0.0.0 port=11111 buffer-size=524288 ! h264parse ! avdec_h264 max-threads=1 ! videoconvert n-threads=2 ! video/x-raw,format=RGB ! appsink drop=true max-buffers=1 sync=false` giúp nhận ổn định **`30.02 FPS`** với `0` lỗi bus.
  - Quá nhiệt tĩnh của Tello xảy ra thật ở phiên `22:37:25` (`78°C → 86°C` sau `51.6 s`, tự ngắt video) và được `SafetySupervisor` bắt đúng `tello_overheat(86C)`. Khi làm mát trước test, Tello duy trì an toàn `58°C → 74°C`.

### 15.2. Phase 3 — Benchmark Công bằng 6 Cấu hình Tracker & A/B Ablation CMC trên Golden Dataset Thật

Tập dữ liệu chuẩn **`golden_20261127_230543_tello_live`**: `1,253` frame (`49.8 s`, `960×720`, `0` frame drop khi ghi, `1,083` frame có detection thô từ `best.hef`), phát lại đồng nhất trên **Raspberry Pi 5 `aarch64`**:

| Cấu hình Tracker / CMC | Lock / Det (%) | IDSW | Unique IDs | Frag | Chuỗi bám liền dài nhất | CMC bật (%) | Track P95 (ms) | CMC P95 (ms) | Jitter Raw → Smooth (px) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ByteTrack (IoU chuẩn)` | `59.1%` | `12` | `13` | `19` | `395` | `0%` | `0.56` | `0.00` | `21.39 → 20.10` |
| `ByteTrack (B-IoU)` | `87.1%` | `3` | `4` | `12` | `550` | `0%` | `0.43` | `0.00` | `20.68 → 18.32` |
| **`OC-SORT (B-IoU, CMC=OFF)`** ★ | **`93.5%`** | **`2`** | **`3`** | **`5`** | **`646` frame** | `0%` | **`0.55`** | **`0.00`** | `24.86 → 21.54` |
| `OC-SORT (B-IoU, Gated CMC)` | `93.5%` | `2` | `3` | `5` | `646` frame | `70%` | `0.71` | `9.68` | `26.89 → 22.34` |
| `BoT-SORT-noReID (B-IoU, CMC=OFF)` | `87.1%` | `3` | `4` | `12` | `550` | `0%` | `0.42` | `0.00` | `20.68 → 18.32` |
| `BoT-SORT-noReID (B-IoU, Gated CMC)` | `83.6%` | `3` | `4` | `14` | `491` | `70%` | `0.69` | `9.66` | `22.77 → 19.50` |

**Kết luận thực nghiệm Phase 3:**
1. **`Buffered-IoU` (`B-IoU`)** nâng tỷ lệ khóa của `ByteTrack` từ `59.1% → 87.1%` (`+28.0%`) và giảm `75%` số lần nhảy ID (`12 → 3`).
2. **`OC-SORT (B-IoU, CMC=OFF)` thắng tuyệt đối** (`93.5%` Lock/Det, chỉ `2` IDSW, giảm hơn một nửa số lần đứt quãng `Frag = 5` vs `12–14`, chạy chỉ `0.55 ms` P95).
3. **Bằng chứng thực nghiệm về CMC:** Trên cảnh trong nhà / cự ly gần nhiều thị sai 3D, bật CMC không cải thiện `OC-SORT` (tốn thêm `9.68 ms` CPU) và làm giảm `BoT-SORT` (`87.1% → 83.6%`). Do đó cấu hình mặc định trong `configs/default_yolo26s_p2.yaml` được chốt là **`tracker.algorithm: ocsort`, `use_buffered_iou: true`, `cmc.enabled: false`** (bật `--cmc on` khi thử nghiệm ngoài trời tầm xa).

### 15.3. Phase 5 — Mô phỏng Vòng điều khiển Phản hồi Kín dưới Độ trễ E2E (`scripts/run_phase5_simulation.py`)

Chạy trên đúng chuỗi tọa độ thực từ `golden_20261127_230543_tello_live` (`1,253` frame, `48.93 s`, **Air-Gapped `physical_tx=False`**):

| Cấu hình bộ điều khiển ảo | E2E Latency (ms) | RMS Err (°) | Max Err (°) | Chatter RMS (°/s) | Step Overshoot (%) | Đánh giá ổn định |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Conservative PD (Kp=2.2, Kd=0.25) + 1-Euro` | `50 / 120 / 175` | `7.99 / 9.04 / 10.33` | `29.5 / 34.7 / 41.2` | **`20.92 / 20.92 / 20.79`** | **`0.0%`** | Đáp ứng bước không vọt lố; cắt ~11–12% chattering so với hộp thô |
| `Conservative PD (Kp=2.2, Kd=0.25) + 1-Euro` *(DEGRADED 50% gain)* | `250 / 400` | `10.30 / 11.15` | `36.3 / 37.9` | **`11.16 / 12.10`** | `0.0% / 0.2%` | Giảm độ lợi 50% giữ hệ ổn định biên, cắt gần nửa chattering |
| `Conservative PD (Kp=2.2, Kd=0.25) + Raw Box` | `50 / 120 / 175` | `7.96 / 8.96 / 10.21` | `29.6 / 34.4 / 41.0` | `23.86 / 23.35 / 23.36` | `0.0%` | Nhiễu đạo hàm cao hơn 1€ Filter ~12% |
| `Aggressive PD (Kp=4.5, Kd=0.45) + 1-Euro` | `175 / 250 / 400` | `11.47 / 12.20 / 15.25` | `48.1 / 46.9 / 54.1` | `32.82 / 18.99 / 23.46` | **`11.3% / 7.8% / 34.1%`** | **`UNSTABLE`** ngay từ mốc trễ Wi-Fi thực `175 ms` của Tello |

### 15.4. Phase 6 — Kiểm chứng An toàn & Tiêm lỗi Tự động (`scripts/run_phase6_safety_validation.py`)

- **Kết quả kiểm toán trực tiếp trên Pi 5:** **`10/10 PASS`** (xác minh đầy đủ: trạng thái `NOMINAL`, frame quá hạn `300 ms → DEGRADED` & `550 ms → SAFE_HALT`, mất telemetry `> 1.5 s`, quá nhiệt Tello `86°C`, pin yếu `12%`, chu trình `COASTING → OCCLUDED → LOST`, tách riêng `target_out_of_bounds` khỏi `NaN`, chặn nhảy vị trí `> 35%`, tường lửa SDK chặn toàn bộ lệnh bay vật lý, và kiểm tra AST tĩnh xác nhận `simulator.py` + `run_phase5_simulation.py` hoàn toàn cô lập mạng).
- **Kiểm thử phần mềm tự động:** **`17/17 pytest PASS`** trên cả máy phát triển Windows (`1.85s`) và Raspberry Pi 5 ARM64 (`3.16s`).
