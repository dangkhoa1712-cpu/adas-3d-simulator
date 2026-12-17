# Báo cáo Tổng kết Nghiên cứu, Huấn luyện & Đối chiếu Model Edge AI ADAS (Nhiệm vụ B)

Ngày hoàn thành đợt nghiên cứu nền tảng & huấn luyện B1: **08/12/2026**  
Thư mục dự án độc lập: `D:\DO_AN_MH\da2\train_adas\` (Bảo toàn 100% `ADAS_XE/`, `Test_adas_3D/` và nhánh tối ưu Hướng A).

---

## 1. Tóm tắt Kết quả Nghiên cứu Kiến trúc & Tối ưu Toán tử cho Raspberry Pi 4

Từ việc giải phẫu đồ thị ONNX của TriLiteNet Tiny (`151,360` tham số nhưng mất `~68.8–90 ms` trên Raspberry Pi 4 và thất bại khi thử INT8/NCNN), Nhiệm vụ B đã loại bỏ hoàn toàn 5 nút thắt trên ARM Cortex-A72:
1. **Chuyển từ khung vuông letterbox `320×320` sang tỷ lệ tự nhiên `4:3` (`320×240` và `256×192`):** Giữ nguyên 100% độ phân giải ngang `320 px` cho vạch làn mỏng như `Tiny-320` trên ảnh camera OV5647 `640×480`, nhưng cắt bỏ hoàn toàn 25% vùng đệm xám vô ích.
2. **Loại bỏ 100% toán tử chậm trên ARM CPU:** `0 PRelu`, `0 ConvTranspose`, `0 ScatterND`, `0 full-res Softmax`.
3. **Hợp nhất cấu trúc (`RepConvBlock` Structural Re-parameterization):** Huấn luyện đa nhánh (`3×3 + 1×1 + Identity + BN`) để học biên vạch mảnh, sau đó gộp đại số thành một lớp `Conv2d + ReLU` duy nhất khi xuất ONNX (`sai số gộp < 2.4e-6`, `0` pixel sai lệch mask).
4. **In-Graph C++ `ArgMax + Cast(uint8)` & `3×3 MaxPool` Center Peak-Picking:** Giảm 32 lần băng thông copy tensor từ C++ sang Python, hạ thời gian hậu xử lý (`postprocess_ms`) hơn **12 lần** (từ `~4.28 ms` xuống **`~0.30 ms`**).

---

## 2. Bảng Đối chiếu Hiệu năng Inference (Cùng điều kiện ONNX Runtime CPU 4 Threads)

*(Nguồn số liệu: `reports/04_architecture_profile_benchmark.json`, đo trực tiếp trên cùng máy Windows 11 với ONNX Runtime Sequential 4-thread. Hiệu năng thực trên phần cứng ARM Cortex-A72 cần chạy script `benchmarks/pi4_hardware_benchmark.py` trực tiếp trên Raspberry Pi 4 để nghiệm thu phần cứng).*

| Phiên bản Model | Input (H×W) | Fused Params | Kích thước ONNX | MACs | Infer Median (4T) | Postproc (4T) | End-to-End FPS (Laptop 4T) | Tỷ lệ tăng tốc E2E so với TriLiteNet-256 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **YOLOP-320** (Tham chiếu) | 320×320 | ~7.9M | 30.34 MB | — | 73.33 ms | 3.52 ms | 12.2 FPS | 0.18× |
| **TriLiteNet-Tiny-256** (A0 Archive) | 256×256 | 151,360 | 1.28 MB | — | 8.67 ms | 2.40 ms | 68.9 FPS | **1.00×** *(Tiny-320 chậm hơn ~1.3–1.5×)* |
| **B1 `PiRepADAS-Nano` (256×192)** | 192×256 | 250,376 | 0.97 MB | 187.5M | 4.17 ms | **0.30 ms** | **139.3 FPS** | **2.02×** |
| **B1 `PiRepADAS-Nano` (320×240)** | 240×320 | 250,376 | 0.97 MB | 293.0M | 5.88 ms | **0.38 ms** | **120.9 FPS** | **1.75×** *(độ nét ngang bằng Tiny-320)* |
| **B1 `MobileV3ADAS` (320×240)** | 240×320 | 219,432 | **0.85 MB** | **137.7M** | **4.09 ms** | **0.32 ms** | **162.0 FPS** | **2.35×** |
| **B1 `PiRepADAS-Small` (320×240)** | 240×320 | 421,480 | 1.62 MB | 508.5M | 6.11 ms | **0.29 ms** | **129.0 FPS** | **1.87×** |

### Kết quả thực nghiệm Lượng tử hóa INT8 PTQ (`reports/06_int8_ptq_experiment.json`)
- Thử nghiệm lượng tử hóa tĩnh `QDQ INT8` trên `B1_pirep_nano_320x240`: dung lượng giảm từ `0.973 MB` xuống `0.315 MB`, độ đồng thuận mask đường đạt `99.60%`, vạch làn đạt `93.97%`, nhưng thời gian suy luận median là `5.961 ms` so với `5.940 ms` của FP32 (do chi phí chèn nút `QuantizeLinear/DequantizeLinear`).
- **Quyết định kỹ thuật:** Giữ **ONNX FP32** làm bản triển khai chính thức (dung lượng vốn đã `< 1.7 MB`, giữ trọn 100% độ sắc nét vạch làn mỏng ở xa và không chịu overhead QDQ trên CPU).

---

## 3. Đánh giá Chất lượng Nhận diện trên Tập Test Holdout Độc lập (`240 ảnh / 30 kịch bản`)

*(Nguồn số liệu: `reports/05_final_evaluation_and_comparison.json` — tập Test chia theo kịch bản độc lập, hoàn toàn không dùng để train hay chọn hyperparameter).*

| Chỉ số Đánh giá | `B1_pirep_nano_320x240` | `B1_mobilev3_320x240` | **`B1_pirep_small_320x240` (Đề xuất chính)** |
|---|---:|---:|---:|
| **Composite Multi-Task Score** | 0.9056 | 0.8864 | **0.9252** |
| **Road Drivable IoU / Dice** | 0.9854 / 0.9927 | **0.9885 / 0.9942** | 0.9870 / 0.9935 |
| **Road Shoulder IoU / Mean IoU** | 0.9277 / 0.9693 | **0.9374 / 0.9730** | 0.9340 / 0.9713 |
| **Lane Binary F1 (Dice) / IoU** | 0.9434 / 0.8929 | 0.9420 / 0.8903 | **0.9441 / 0.8942** |
| **Lane F1 — Vạch đứt (`dashed`)** | 0.9145 | **0.9291** | 0.9197 |
| **Lane F1 — Vạch liền (`solid`)** | 0.9395 | **0.9466** | 0.9424 |
| **Lane F1 — Vạch biên (`edge`)** | 0.9293 | **0.9330** | 0.9319 |
| **Object Detection mAP@50 (4 class)** | 0.7860 | 0.7434 | **0.8533** |
| **Object Detection mAP@50:95** | 0.4236 | 0.4063 | **0.4773** |
| **Detection Precision / Recall (@0.35)** | 0.7924 / 0.8098 | 0.7812 / 0.7927 | **0.8611 / 0.8317** |
| **ADAS Ego-Lane Match Rate** | **98.70%** | 98.05% | 97.40% |
| **ADAS Sai số tâm làn chuẩn hóa** | 0.00120 (~0.77 px) | 0.00117 (~0.75 px) | **0.00100 (~0.64 px)** |

---

## 4. Kiểm chứng Khả năng Hoạt động Thực tế Ngoài Test3D (Zero-Shot trên 35 Ảnh Camera OV5647 Pi)

Chạy trực tiếp trên **35 ảnh camera OV5647 thực tế** thu từ Raspberry Pi (`ADAS_XE/log_tu_pi/`, bao gồm các ca lỗi lịch sử `f8_012.png`, `f8_014.png` mất đường và `000_raw.png` lọt cửa sổ VNC Viewer vào khung hình) và chấm qua chính hàm cổng điều khiển `road_assessment.assess()` của xe:

| Model | Tỷ lệ `CLEAR_CANDIDATE` (Nhận diện đường đạt chuẩn) | Tỷ lệ `LOST` (Mất đường) | Tỷ lệ tìm thấy `ego_lane` (2 vạch tĩnh) | Ghi chú thực nghiệm (`reports/real_ov5647_comparisons/`) |
|---|---:|---:|---:|---|
| **TriLiteNet-Tiny-256** | **17.14%** (6/35) | **74.29%** (26/35) | **14.29%** (5/35) | Mất hoàn toàn mask đường ở `f8_012`, `f8_014`, `000_raw`; tràn mask ra ngoài vạch biên ở `f8_008`. |
| **B1 `PiRepADAS-Nano`** | **91.43%** (32/35) | **5.71%** (2/35) | **45.71%** (16/35) | Khôi phục đầy đủ mặt đường ở `f8_012/014`, loại bỏ đúng cửa sổ VNC ở `000_raw`. |
| **B1 `MobileV3ADAS`** | **91.43%** (32/35) | **8.57%** (3/35) | **48.57%** (17/35) | Tốc độ nhanh nhất, biên đường & vạch làn mượt. |
| **B1 `PiRepADAS-Small`** | **94.29%** (33/35) | **5.71%** (2/35) | **51.43%** (18/35) | Ổn định nhất trên ảnh camera thực tế OV5647. |

---

## 5. Hạn chế Đã Phát hiện Trung thực & Công việc Tiếp theo (Hướng B2 / B3)

1. **Chưa đo FPS trực tiếp trên bo mạch Raspberry Pi 4 vật lý trong phiên này:** Mọi con số tốc độ hiện tại là phép đo đối chứng công bằng trên ONNX Runtime CPU 4 luồng của laptop (nơi `MobileV3ADAS` nhanh gấp `2.35×` và `PiRepADAS-Small` nhanh gấp `1.87×` so với `TriLiteNet-Tiny-256`). Cần chạy `benchmarks/pi4_hardware_benchmark.py` trực tiếp trên Pi 4 trước khi đề xuất thay thế chính thức `TriLiteNet Tiny 320`.
2. **False Positives của Detection ở ngưỡng thấp (`conf = 0.25–0.35`) trên hiện vật màn hình/VNC:** Khi ảnh OV5647 chưa cắt ROI và dính cửa sổ VNC có biểu tượng hình hộp (`000_raw.png`) hoặc nhiễu răng cưa màn hình ở chân trời, nhánh Detection (vốn mới chỉ học trên dữ liệu tổng hợp `B1`) có xuất hiện một số hộp báo nhầm ở ngưỡng `0.25–0.35`. Cách khắc phục rất gọn cho bản `B2/B3`:
   - Đặt ngưỡng lọc hộp `confidence >= 0.40–0.45` khi chạy thực tế.
   - Đưa `100–200` ảnh OV5647 thực tế (gồm cả các ảnh đường trống quay màn hình / đường thử thật làm *hard-negative samples*) vào fine-tune 10–15 epochs theo hướng dẫn tại `docs/RETRAINING_AND_REAL_DATA_GUIDE.md`.
3. **Trường hợp đặt camera quá xa màn hình không cắt ROI:** Hiện pipeline bao phủ biến thiên khoảng cách `±15%` và lọt viền biên `4%–13%`. Khi chạy vòng kín Test3D với xe thật, vẫn cần giữ cố định vị trí camera/màn hình và dùng `camera_roi.json` theo đúng quy trình chuẩn của dự án.
