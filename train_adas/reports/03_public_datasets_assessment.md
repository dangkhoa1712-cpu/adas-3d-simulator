# Đánh giá Kỹ thuật Các Dataset Công khai cho Xe Mô hình ADAS (Giai đoạn 6)

Ngày lập: **07/12/2026**  
Ràng buộc hệ thống thực tế: Ổ cứng `D:` còn trống **~16.16 GB** (sau khi cài môi trường PyTorch CUDA còn **~12.5 – 13.0 GB**).

---

## 1. Bảng Đối chiếu Các Dataset Công khai

| Dataset | Giấy phép | Nhãn có sẵn | Góc nhìn & Môi trường | Dung lượng gốc | Mức độ phù hợp với dự án |
|---|---|---|---|---|---|
| **BDD100K** | BSD 3-Clause / Custom Non-commercial Research | Road (drivable: direct/alternative), Lane types, 2D BBox (car, truck, bus...) | Dashcam xe thật trên cao tốc & đô thị, nhiều điều kiện sáng | ~70 GB (ảnh + nhãn) | **Cao nhất** (cùng bài toán với YOLOP/TriLiteNet), nhưng **không tải bản đầy đủ** do giới hạn ổ cứng. Chỉ dùng tập con chọn lọc (1,000–2,000 ảnh đường cao tốc ban ngày) nếu cần tăng khả năng tổng quát hóa xe thật. |
| **TuSimple** | Apache-2.0 / Research | Polyline vạch làn đường cao tốc | Dashcam đường cao tốc nhiều làn, thời tiết quang đãng | ~12 GB | **Trung bình – Khá** cho riêng nhiệm vụ Lane (vạch trắng đường nhựa), nhưng thiếu nhãn Drivable Mask và BBox phương tiện/vật cản (phải dùng Masked Loss nếu ghép). |
| **CULane** | Non-commercial Research | Spline 4 vạch làn chính | Đô thị Bắc Kinh + cao tốc, nhiều cảnh tắc đường/đêm | ~35 GB | **Thấp – Trung bình**: Dung lượng quá lớn so với ổ `D:`, nhiều cảnh đô thị phức tạp ngoài phạm vi đường thử xe mô hình. |
| **KITTI (Road / Object)** | CC BY-NC-SA 3.0 | Road area (289 train), 2D/3D Vehicle BBox (7,481 ảnh) | Camera gắn nóc xe, góc rộng `1242×375` (tỷ lệ ~3.3:1) | ~15 GB (Object) / ~0.5 GB (Road) | **Trung bình**: Tỷ lệ khung hình cực dẹt (`3.3:1`) khác xa camera OV5647 (`4:3`), bộ Road quá nhỏ và không có nhãn vạch làn chi tiết. |
| **Cityscapes** | Non-commercial Research (cần tài khoản phê duyệt) | Semantic Seg 19 class (có `road`, `car`, `truck`, **không có class `lane_line` riêng**) | Đô thị châu Âu | ~11 GB (`leftImg8bit`) | **Không phù hợp cho Lane**: Mặt đường và vạch kẻ bị gộp chung vào class `road`, không huấn luyện được Lane Head. |
| **Mapillary Vistas** | Research / Commercial tiers | Panoptic/Semantic rất chi tiết (có `lane-marking`, `road`, `vehicle`, `traffic-cone`, `barrier`) | Đa dạng camera toàn cầu | >25 GB | **Tốt về mặt ngữ nghĩa** (có cả `cone` và `barrier`), nhưng dung lượng nặng và độ phân giải ảnh rất lớn (tốn chi phí tiền xử lý). |
| **COCO** | CC BY 4.0 (ảnh theo Flickr terms) | 2D BBox & Instance Seg (`car`, `truck`, **không có `cone` chuẩn, không có `road/lane` chuẩn**) | Ảnh đời thường đa góc chụp (không phải góc dashcam cố định) | ~20 GB | **Không khuyến nghị tải toàn bộ**: Góc chụp lệch hẳn góc camera hành trình gắn trên xe mô hình. |

---

## 2. Quyết định Chiến lược Dữ liệu cho Nhiệm vụ B

1. **Không tải đại trà dataset lớn về ổ `D:`** để bảo vệ dung lượng trống (~13 GB) dành cho dữ liệu chuyên biệt của xe.
2. **Nguồn chủ lực 1 — Synthetic Domain-Randomized từ Test3D (`test3d_synth`):**
   - Tương thích 100% với môi trường kiểm thử vòng kín `Test_adas_3D` và hình học đường 2–3 làn, vạch trắng liền/đứt, xe `car`/`truck` và vật cản `cone`/`barrier`.
   - Có đủ cả 3 nhãn chính xác tới từng pixel (`road_mask`, `lane_mask` đa lớp, `2D bbox` có hệ số `occlusion`).
   - Chi phí lưu trữ cực nhẹ: `5,000` ảnh `640×480` + masks chỉ chiếm khoảng **~350 – 450 MB**!
3. **Nguồn chủ lực 2 — Dữ liệu Camera OV5647 Thực tế (`real_ov5647`):**
   - Dùng để thu hẹp **Sim-to-Real Gap** (đặc tính quang học ống kính OV5647, nhiễu ánh sáng phòng thí nghiệm/đường thử thật, hoặc hình ảnh màn hình khi quay Test3D qua camera thật).
   - Quy trình đã được chuẩn hóa sẵn trong `data_tools/real_capture_and_prelabel.py` với cờ `task_valid` (Masked Loss) và khóa riêng tập `datasets/real_eval_locked` không bao giờ đưa vào train.
4. **Nguồn bổ trợ tùy chọn — Knowledge Distillation / Subset nhỏ (< 1 GB):**
   - Thay vì tải 70 GB BDD100K, khi cần tăng khả năng nhận diện xe thật ngoài mô phỏng, ta có thể trích xuất một subset nhỏ (500–1,000 ảnh đường cao tốc, < 150 MB) hoặc dùng **Feature/Logit Knowledge Distillation** từ trọng số pretrained sẵn có trong workspace (`YOLOP/weights/End-to-end.pth` hoặc `trilitenet-tiny-256-fp32.onnx`) trên tập ảnh thực tế không nhãn!
