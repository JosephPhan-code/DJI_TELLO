# Hướng dẫn tối ưu độ trễ Hailo-8 DFC cho `YOLO26s-P2` (`5 contexts → 1–2 contexts`)

## 1. Kết quả đo thực tế của `models/best.hef` trên Raspberry Pi 5 + AI HAT+ 26T

Đo trực tiếp bằng `hailortcli` trên Pi 5 (PCIe Gen 3 x1, Hailo-8 FW `4.23.0`):

| Phép đo | Kết quả hiện tại (`best.hef`) | Ý nghĩa kỹ thuật |
|---|---|---|
| Kiến trúc & Contexts | `HAILO8`, **5 contexts**, 8× `UINT16` out | Đầu P2 (`160×160`) quá lớn với SRAM on-chip → bị tách 5 contexts |
| `HW Latency` (`batch=1`) | `30.77 ms` | Thời gian tính toán thuần trên NPU |
| `hw_only` FPS (`batch=1`) | **`27.91 FPS` (`35.83 ms/frame`)** | Mất thêm **~`5.0 ms` chuyển context** giữa các frame → **nghẽn cứng dưới 30 FPS** |
| `hw_only` FPS (`batch=2`) | **`36.41 FPS` (`27.46 ms/frame`)** | Chia sẻ chi phí chuyển context cho 2 frame (chỉ phù hợp **offline validation**, không dùng bay live vì cộng `+33.3 ms` đợi gom frame) |

---

## 2. Ba phương án phá vỡ trần `27.91 FPS` khi biên dịch lại `.hef` trên máy x86 (Hailo DFC)

### Phương án A — Giữ nguyên `YOLO26s-P2 (640×640)` nhưng tối ưu DFC sang chế độ `latency`
Dùng file model script `.alls` dưới đây khi chạy `hailo compiler` trên máy Ubuntu x86:

```text
# yolo26s_p2_latency.alls
normalization1 = normalization([0.0, 0.0, 0.0], [255.0, 255.0, 255.0])
performance_param(compiler_optimization_level=max)
resources_param(max_control_utilization=0.75, max_compute_utilization=0.75, max_memory_utilization=0.80)
```

Lưu ý khi biên dịch:
1. Bắt buộc truyền đúng mục tiêu **`--hw-arch hailo8`** (tránh nhầm sang `hailo8l`).
2. Giữ nguyên **NMS chạy trên CPU Pi 5** (đã vector hóa chỉ mất `0.60 ms` ở [hailo_yolo26_p2.py](../src/tello_tracker/detector/hailo_yolo26_p2.py)) để tránh DFC sinh thêm context cho tầng hậu xử lý.
3. Sau khi biên dịch, kiểm tra ngay số context và trần `batch=1`:
   ```bash
   hailortcli parse-hef best_opt.hef
   hailortcli run best_opt.hef --time-to-run 3 --mode hw_only
   ```

### Phương án B — Giảm độ phân giải đầu vào `640×640 → 512×512` (Giữ đầu P2, dự kiến 2–3 contexts)
- Đầu P2 giảm từ `160×160` xuống `128×128` (giảm **36%** dung lượng SRAM của feature map lớn nhất).
- Trên camera Tello `960×720`, kích thước `512×384` vẫn thừa đủ độ sắc nét cho drone ở cự ly 0,5–8 m, trong khi giảm mạnh số context và kéo FPS `batch=1` vượt **`40+ FPS`** (`< 22 ms`).
- Khi đổi sang `512×512`, chỉ cần sửa `preprocess.input_width: 512` và `preprocess.input_height: 512` trong YAML — decoder trong `hailo_yolo26_p2.py` tự tính lưới anchor động.

### Phương án C — Bản Indoor **3-head (`P3–P5`, bỏ đầu `P2 160×160`)** hoặc `YOLO26n-P2` (Khuyến nghị mạnh nhất cho bay trong nhà `< 5 m`)
- Trong nhà (cự ly `0.5–4 m`), kích thước drone trên ảnh `960×720` luôn đạt `80–650 px` (`d_norm = 0.10–0.70`), nằm trọn vùng làm việc tối ưu của 3 đầu **P3/stride-8 (`80×80`), P4/stride-16 (`40×40`), P5/stride-32 (`20×20`)** — đầu P2 (`160×160`) gần như không đóng góp thêm recall nhưng lại chiếm phần lớn SRAM gây tách 5 contexts.
- Bỏ đầu P2 giúp Hailo DFC đóng gói vào **1–2 contexts**, đạt **`60–110 FPS` (`9–16 ms`)** ở `batch=1`, vừa triệt tiêu 100% `app_drops` vừa để dư công suất NPU chạy thêm **OSNet ReID** (`ISS-004`) cho kịch bản 2+ drone!

---

## 3. Lưu ý INT8 Calibration bắt buộc
Khi chạy `hailo optimize` trên x86, nên lấy **500–1,000 ảnh trích xuất trực tiếp từ `raw.mkv` của Flight Blackbox** (gồm cả cảnh drone cận cảnh, xa, motion blur và nền phòng trống) làm tập calibration thay vì ảnh web/COCO — giúp giảm mạnh độ lệch điểm tự tin (`mean Δconf` hiện là `-0.042`) và hạn chế hộp giả nền phòng.
