# Báo cáo Khảo sát Hệ thống ADAS, Máy tính Huấn luyện & Test3D (Giai đoạn 0 – 1 – 2)

Ngày khảo sát: **07/12/2026**  
Nhiệm vụ: **Nhiệm vụ B — Nghiên cứu, thiết kế và huấn luyện model AI chuyên biệt cho xe ADAS trên Raspberry Pi 4**  
Nguyên tắc bảo toàn: Toàn bộ công việc Nhiệm vụ B đặt độc lập trong `D:\DO_AN_MH\da2\train_adas\`, tuyệt đối không ghi đè `ADAS_XE/`, `Test_adas_3D/` hay nhánh tối ưu của Hướng A.

---

## 1. Khảo sát Hệ thống ADAS & Model Hiện tại (Giai đoạn 0)

### 1.1. Kiến trúc phần cứng & luồng điều khiển hiện hành
- **Camera:** OV5647 kết nối CSI vào Raspberry Pi 4 Model B (4GB RAM), thu ảnh gốc `640×480` (`RGB888` / thứ tự byte BGR trong OpenCV).
- **Xử lý trên Raspberry Pi 4 (`ADAS_XE/pi_recovery_moi_nhat/run.py` — bản fix8b):**
  1. Đọc khung hình mới nhất (`Latest()` buffer, bỏ khung cũ quá hạn `FRESH = 0.45s`).
  2. Cắt vùng `ROI` (`pi_tune/camera_roi.json`), resize nếu chiều ngang `> 640`.
  3. Gọi `ExperimentModel.predict(frame, 0.25, 0.45)` với model `trilitenet-tiny-320-fp32` (ONNX Runtime CPU, 4 threads, `cv2.setNumThreads(1)`).
  4. Nhận bộ 3 đầu ra `(boxes, road_mask, lane_mask)`:
     - `boxes`: mảng `float32 [N, 6]` gồm `[x1, y1, x2, y2, score, class_id]` trên hệ tọa độ ảnh sau crop.
     - `road_mask`: mảng `uint8 [H, W]` giá trị `{0, 1}`.
     - `lane_mask`: mảng `uint8 [H, W]` giá trị `{0, 1}`.
  5. Đưa vào `SessionPlanner` (`adas_policy.py` + `road_assessment.py`):
     - `road_assessment.py` quét 3 dải mặt đường gần xe tại `BANDS = (0.75, 0.85, 0.92)` và tìm tâm làn đang đi (`ego_lane`) từ hai vạch gần tâm ảnh nhất trên `EGO_ROWS = (0.62, 0.65, 0.68, 0.71, 0.74)`. Hỗ trợ nhớ bề rộng làn khi chỉ thấy 1 vạch và nối khe hẹp `<= 3%` chiều rộng.
     - `adas_policy.py` lọc hộp phương tiện (`confidence >= 0.35`, diện tích `>= 0.5%` ảnh), xét cạnh đáy hộp chuẩn hóa (`FOLLOW_START=0.58`, `NEAR=0.72`, `TOO_CLOSE=0.82`, `CRITICAL=0.92`) và điều kiện che đường (`lead_occludes_road`) để quyết định pha `CLEAR / SLOW93 / SLOW80 / LEFT / RIGHT / STOP / WAIT / ROAD_WEAK / IMAGE_PAUSE` cùng góc lái `angle` (`±15`).
  6. Truyền UART `115200 8N1` (`/dev/serial0`) lệnh `ASSIST,<phase>,<angle>\n` xuống **ESP32-S3** (`adas_car_fix6.ino` rev52).

### 1.2. Giải phẫu TriLiteNet Tiny & Nguyên nhân giới hạn hiệu năng trên Raspberry Pi 4
Kiểm tra trực tiếp file ONNX `trilitenet-tiny-256-fp32.onnx` (trong `TEST_TINY256/Tiny256_test.tar.gz`, cùng họ kiến trúc với `trilitenet-tiny-320-fp32`):
- **Dung lượng & Tham số:** `1.28 MB`, **`151,360` tham số** (`151,413` theo metadata), Opset 13.
- **Đầu vào:** `images [1, 3, H, W]` (chuẩn hóa RGB `/ 255.0` và normalize ImageNet `mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]`).
- **Đầu ra:**
  - `det_out`: `[1, 4032, 6]` ở input 256×256 (`[1, 6300, 6]` ở input 320×320).
  - `drive_area_seg`: `[1, 2, H, W]`.
  - `lane_line_seg`: `[1, 2, H, W]`.
- **Thống kê toán tử (Operators) trong đồ thị ONNX:**
  `Conv: 78`, `PRelu: 27`, `Add: 23`, `Reshape: 22`, `Concat: 13`, `Mul: 13`, `Transpose: 9`, `Slice: 6`, `ScatterND: 6`, `ConvTranspose: 6`, `BatchNormalization: 4`, `Sigmoid: 4`, `MatMul: 4`, `AveragePool: 3`, `MaxPool: 3`, `Gemm: 3`, `Resize: 2`, `Softmax: 2`.
- **Phân tích điểm nghẽn trên ARM Cortex-A72 (Raspberry Pi 4):**
  1. **Benchmark lịch sử ghi nhận (`PROJECT_STATUS.md`):**
     - `Tiny320 FP32`: ~11.12 – 12.47 FPS khi chạy camera/benchmark riêng (`infer ~68.77 ms`), và ~6.3 – 7.2 FPS (`infer ~90 ms`) khi chạy đầy đủ hệ thống `fix7/fix8`.
     - `Tiny256 FP32`: ~13.54 FPS (`infer ~53.03 ms`) nhưng chất lượng mask đường/làn suy giảm rõ so với 320.
     - Thử nghiệm lượng tử hóa/chuyển runtime trên 6 ảnh đối chứng: Baseline FP32 đạt `9.24 FPS`, trong khi `INT8 QDQ` chỉ đạt `9.00 FPS` (lane agreement tụt xuống `0.825`), `UINT8 QOperator` đạt `7.97 FPS` (lane agreement `0.719`), `NCNN FP32` đạt `7.07 FPS`.
  2. **Nguyên nhân kỹ thuật từ đồ thị toán tử:**
     - **27 toán tử `PRelu`:** Không thể gộp (fuse) trực tiếp vào nhân `Conv` như `ReLU`/`ReLU6`/`SiLU` chuẩn trên ONNX Runtime ARM, gây phát sinh 27 lượt đọc/ghi bộ nhớ RAM cho toàn bộ feature map.
     - **6 toán tử `ConvTranspose`:** Tốn băng thông bộ nhớ ở các tầng giải mã độ phân giải cao.
     - **2 toán tử `Softmax` ở độ phân giải gốc `[1, 2, 320, 320]`:** Thực hiện hàm mũ `exp()` trên `409,600` phần tử mỗi khung hình, hoàn toàn dư thừa khi suy luận (chỉ cần so sánh logit hoặc dùng 1 kênh logit `> 0`).
     - **6 toán tử `ScatterND` + `MatMul`/`Gemm`:** Phá vỡ luồng thực thi tuần tự thân thiện với SIMD NEON, khiến lượng tử hóa INT8 phải chèn rất nhiều nút `QuantizeLinear/DequantizeLinear` xen kẽ, làm INT8 chạy chậm hơn cả FP32.
     - **Tỷ lệ khung hình vuông `320×320`:** Ảnh gốc `640×480` (4:3) hoặc cảnh màn hình `16:9` khi letterbox vào `320×320` bị lãng phí `25% – 44%` diện tích tính toán vào hai dải padding màu xám (`114`) ở trên/dưới! Nếu thiết kế model nhận trực tiếp tỷ lệ `4:3` hoặc `16:10` / `5:3` (ví dụ `320×192` hoặc `320×240`), ta giữ nguyên độ phân giải ngang `320 px` cho vạch làn mỏng nhưng cắt bỏ hoàn toàn vùng trời/viền padding vô ích, giảm ngay `25% – 40%` FLOPs và activation memory mà không giảm độ nét ngang!

---

## 2. Báo cáo Cấu hình Máy tính Huấn luyện (Giai đoạn 1)

Kết quả kiểm tra trực tiếp trên laptop Windows 11 của người dùng:

| Hạng mục | Thông số thực tế | Đánh giá phục vụ Training |
|---|---|---|
| **Hệ điều hành** | Windows 11 Home Single Language (Build 26300) | Chạy tốt native PyTorch + Panda3D, không cần WSL2/VM |
| **CPU** | 12th Gen Intel Core i5-12500H (12 nhân / 16 luồng) | Xử lý tốt sinh dữ liệu 3D và tiền xử lý đa luồng |
| **RAM hệ thống** | 15.73 GB (trống ~0.85 GB khi mở nhiều app) | Cần giới hạn `num_workers` (2–4) và tránh load toàn bộ dataset vào RAM |
| **GPU** | **NVIDIA GeForce RTX 3050 Laptop GPU** | Kiến trúc Ampere, hỗ trợ Tensor Cores FP16 (AMP) |
| **VRAM** | **4096 MiB (4 GB)** | Phù hợp hoàn hảo cho các model Edge AI (batch size 16–32 với AMP FP16 ở 320×240 / 320×192) |
| **Driver / CUDA** | NVIDIA Driver **576.02** / Hỗ trợ tới **CUDA 12.9** | Tương thích tốt các bản PyTorch CUDA `cu121` / `cu124` / `cu126` |
| **Dung lượng ổ đĩa** | Ổ `D:` còn trống **16.16 GB**; Ổ `C:` còn trống **52.49 GB** | **Ràng buộc quan trọng:** Phải cài gói với `--no-cache`, nén ảnh/mask hiệu quả (JPG quality 92 + PNG 8-bit) và giới hạn số lượng checkpoint giữ lại (`best` + `last`) |

---

## 3. Báo cáo Khảo sát Test3D (Giai đoạn 2)

Kiểm tra mã nguồn `D:\DO_AN_MH\da2\Test_adas_3D\` (bản rev54):
- **Engine:** Python 3.12 + **Panda3D 1.10.16**.
- **Chế độ Offscreen độc lập:** `adas3d/camera_view.py` đã hỗ trợ tham số `offscreen=True` (`window-type offscreen`), cho phép dựng cảnh và xuất ảnh hoàn toàn độc lập không cần kết nối ESP32, WebSocket hay Raspberry Pi.
- **Hình học cảnh (`world.py` & `models3d.py`):**
  - Mặt đường `RoadSpec` hỗ trợ số làn tùy chỉnh (2 hoặc 3 làn), bề rộng làn (`lane_width`), lề đường (`shoulder`), đoạn mất vạch (`marking_gap`), và đường cong trơn dạng hàm cosin `cx(y) = A * (1 - cos(2*pi*u)) / 2`.
  - Phương tiện procedural có chiều sâu hình học (thân xe lofted, kính, cản, đèn hậu, biển số, bánh xe, bóng đổ): `car` (`4.5×1.8×1.45 m`) và `truck` (`8.6×2.5×3.3 m`).
  - Camera ảo gắn cứng trên xe (`ego`): cấu hình mặc định `1280×720`, `hfov = 70°`, `pos = [0.0, 0.6, 1.25]`, `pitch = -2.0°`.
- **Phân biệt Ground Truth hiện có và Ground Truth cần cho AI:**
  - `World.truth()` hiện chỉ xuất Ground Truth mức tọa độ/hình học 2D mặt đất (`lane_offset`, `front_gap`, `collision`, `out_of_road`) để chấm điểm kịch bản.
  - Để huấn luyện AI đa nhiệm, cần xây dựng **Dataset Generator** kết xuất thêm một lượt **Unlit Flat Color-ID Pass** (tắt MSAA, tắt sương mù, tắt ánh sáng, tắt bóng mờ) nhằm thu được nhãn **Pixel-exact Segmentation Mask** cho từng loại vạch làn, vùng đường trống khả dụng, và **2D Bounding Box + tỷ lệ che khuất (occlusion)** cho mọi phương tiện và vật cản.
