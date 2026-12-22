# CHANGELOG — Nhiệm vụ B (`train_adas`)

## [Unreleased]
### Added (2026-12-22 — model v3 for the Pi camera filming the 3D screen)
- `ADAS_train_20261222`: 7,145 Pi OV5647 frames filtered by `data_tools/filter_pi_screen_images.py` + MobileNetV3 clustering → 3,654 kept; 3,491 moved to `ADAS_train_20261222/_loai_bo/<reason>/` (duplicate 2,870, not_sim 596 [code/desktop/cafe windows], real_photo_video 22, too_dark 3). Decisions in `ADAS_train_20261222/loc_anh.csv`.
- `data_tools/pseudo_label_pi_screen.py` → `datasets/pi_screen_v1` (3,104 train / 550 val, split by session): v2 + h-flip TTA pseudo-labels, uncertain pixels = 255, cone/barrier detections dropped (Test_adas_3D renders only car/truck; 6,427 dash-as-cone FPs became negatives), ambiguous vehicle frames (438) have detection disabled.
- `configs/finetune_pirep_small_v3_pi_screen.yaml` → `checkpoints/B1_pirep_small_320x240_v3_pi/` (12 epochs from v2, synthetic sets kept in the mix). Same ONNX graph (122 nodes, 0 ScatterND), same speed.
- `evaluation/pi_screen_eval.py`: label-free metrics on held-out real Pi sessions (854 frames). v2 → v3: cone/barrier FP 0.136 → 0.000 per frame, vehicle blink 0.0152 → 0.0047, offset jitter median 5.73 → 3.76 %. Synthetic: TC8 det TP/FP 61/7 → 64/2, cone recall 0.848 → 0.886, ego IoU 0.9316 = 0.9316, straddle 4/4 at 100 %.
- `infer_image.py` default model → v3. Pi deployment NOT done.
- Limitation: pseudo-labels come from v2, so v3 cannot learn what v2 never saw (e.g. far vehicles v2 missed); no hand-labelled real ground truth yet.

### Fixed (2026-12-17 — straddling a dashed divider)
- `deployment/ego_lane.py`: vehicle/obstacle boxes standing on the road are passed in as occluders; road-edge rows that are really a vehicle silhouette are excluded from the edge fit, and a side ≥50% occluded reuses the last trusted edge (≤15 frames). Fixes the ego lane collapsing (IoU 0.35) when a near car hides the road edge while the ego car sits on a divider.
- Markings vanishing for a frame while following one lane of a multi-lane road now hold that lane (`held`) instead of ballooning to the whole road.
- Both road edges outside the image (low camera close to the road): link marking segments directly into image-space lines and take the pair around the car (previously returned the full frame).
- `tests/test_ego_lane.py`: 2 tests updated to the intended unmarked-road behavior (whole road = one lane); 12/12 unit tests pass.
- Visualization-only: `predict()` output used by the Pi pipeline is unchanged.
### Added
- `evaluation/straddle_testcases.py` (+ `datasets/straddle_v1`, `test_results/straddle_test/`): 4 scenarios / 98 frames of driving on and across dashed dividers. All 4 at 100% correct-lane, 1 lane switch each, det TP 138/140.
### Known issue
- Real dashcam video `Recording 2026-12-08 122346`: many tall false-positive boxes on trees/houses (389 of 842 `truck` boxes extend above the horizon). Domain gap; needs real-camera fine-tuning. Not filtered because it would change `predict()` output used by the car.

### Fixed
- Select the adjacent lane boundaries enclosing the vehicle instead of falling back to the middle third of the road. Fit dashed markings across gaps and preserve the geometric center when boundaries extend outside the image.
- Smooth lane visualization across video frames, hold missing observations for at most five frames, and reset state for each independent image/video. Overlay reports observed/held/lost; no steering policy or model weights are changed.
- Added regression coverage for outer lanes, curves, lane changes, dropouts, resolution changes, and offscreen dashed boundaries.

## [1.0.0] - 2026-12-08
### Kiến trúc Edge AI, Huấn luyện RTX 3050, Xuất ONNX & Đối chiếu Thực tế (Giai đoạn 8 – 16)
- Thiết kế và triển khai hai họ kiến trúc đa nhiệm chuyên biệt cho Raspberry Pi 4 (`models/architectures.py`):
  - `PiRepADAS` (`pirep_nano` 250K fused params, `pirep_small` 421K fused params): CNN tái tham số hóa cấu trúc, gộp thành mạng đơn nhánh phẳng khi suy luận, `0 PRelu / 0 ConvTranspose / 0 ScatterND / 0 Softmax`.
  - `MobileV3ADAS` (`mobilev3_small` 219K params): Backbone `MobileNetV3-Small` pretrained ImageNet kết hợp FPN nhẹ và Anchor-free CenterNet-lite stride-8 Head.
- Tối ưu `EdgeDeployWrapper` (`export/onnx_exporter.py`) với `ArgMax + Cast(uint8)` và `3x3 MaxPool` ngay trong đồ thị ONNX, giảm thời gian hậu xử lý xuống `~0.30 ms` và đạt `0` pixel sai lệch mask giữa PyTorch và ONNX Runtime.
- Xây dựng pipeline huấn luyện AMP FP16 (`training/dataset.py`, `losses/multitask_loss.py`, `evaluation/metrics.py`, `training/trainer.py`) có cache RAM tốc độ cao, Masked Loss cho mẫu thiếu nhãn, và tích hợp trực tiếp hàm `ego_lane()` của xe thật để chấm điểm sai số tâm làn.
- Sinh và kiểm chứng bộ dữ liệu `datasets/synth_full_v1` (`2,400` mẫu, `300` kịch bản độc lập, `4,674` đối tượng, `0` lỗi).
- Hoàn tất huấn luyện 3 model (`B1_pirep_nano_320x240`, `B1_mobilev3_320x240`, `B1_pirep_small_320x240`), đánh giá trên tập Test Holdout 240 ảnh (`PiRepADAS-Small` đạt `Road IoU = 0.9870`, `Lane F1 = 0.9441`, `4-class mAP@50 = 0.8533`, sai số tâm làn `0.10%`).
- Đánh giá Zero-Shot trên 35 ảnh camera OV5647 thực tế từ Pi (`ADAS_XE/log_tu_pi/`): nâng tỷ lệ `CLEAR_CANDIDATE` từ `17.14%` (TriLiteNet-Tiny-256) lên `94.29%` (`PiRepADAS-Small`), khắc phục ca mất đường `f8_012/014` và loại bỏ nhiễu cửa sổ VNC `000_raw`.
- Thực nghiệm lượng tử hóa tĩnh `INT8 QDQ` (`export/quantize_and_compare.py`), đóng gói Adapter tích hợp không xâm lấn `deployment/pi_adas_adapter.py`, bộ benchmark Pi 4 `benchmarks/pi4_hardware_benchmark.py`, và hoàn thiện bộ tài liệu hướng dẫn (`docs/`, `reports/07_final_research_and_comparison_report.md`).

## [0.2.0] - 2026-12-07
### Môi trường Huấn luyện & Dataset Generator (Giai đoạn 3 – 7)
- Thiết lập môi trường `.venv` (Python 3.12) với `torch==2.6.0+cu124` (kích hoạt GPU NVIDIA GeForce RTX 3050 Laptop), `panda3d==1.10.16`, `onnx`, `onnxruntime`, `opencv-python`, `scipy`, `matplotlib`.
- Xây dựng **Dual-Pass Panda3D Dataset Generator** (`dataset_generator/content3d.py`, `renderer.py`, `generate.py`):
  - Tái sử dụng engine `Test_adas_3D` ở chế độ `offscreen` mà không sửa mã gốc.
  - Mở rộng mô hình 3D procedural cho vật cản `cone` (cọc tiêu) và `barrier` (rào chắn/thùng chắn) bên cạnh `car` và `truck`.
  - Pass 1 kết xuất ảnh RGB sạch với Domain Randomization (đường 2–3 làn, đường thẳng/cong, vạch liền/đứt/biên/mờ/mất đoạn, bóng đổ mặt đường, biến thiên ánh sáng, rung/lệch camera và hiệu ứng quang học OV5647 vignetting/noise/blur).
  - Pass 2 kết xuất Flat Color-ID không răng cưa để trích xuất nhãn Pixel-exact `masks_road` (`drivable_road` loại trừ vùng bị vật cản chiếm chỗ), `masks_lane` đa lớp (`0..4`) và `labels_det` kèm tỷ lệ `visibility_ratio` (occlusion).
- Xây dựng công cụ kiểm chứng tự động & xuất overlay `data_tools/verify_and_visualize.py`, công cụ nhập dữ liệu camera OV5647 thực tế & xuất manifest Label Studio `data_tools/real_capture_and_prelabel.py`, cùng báo cáo đánh giá dataset công khai `reports/03_public_datasets_assessment.md`.
- Sinh và kiểm chứng thành công bộ Pilot Dataset 200 mẫu (`datasets/synth_pilot_v1`) với `0` lỗi và `0%` rò rỉ kịch bản giữa `train/val/test`.

## [0.1.0] - 2026-12-07
### Khảo sát & Khởi tạo
- Khảo sát toàn bộ kiến trúc ADAS hiện tại (`ADAS_XE/pi_recovery_moi_nhat` fix8b, firmware ESP32-S3 rev52, lịch sử benchmark TriLiteNet Tiny 320/256/192 và YOLOP).
- Giải phẫu đồ thị ONNX của TriLiteNet Tiny (`151,360` params) và xác định các điểm nghẽn trên ARM Cortex-A72: `27 PRelu`, `6 ConvTranspose`, `2 full-res Softmax`, `6 ScatterND`, và chi phí letterbox vuông `320x320`.
- Kiểm tra phần cứng máy tính huấn luyện Windows 11 (i5-12500H, 16GB RAM, RTX 3050 4GB VRAM, CUDA 12.9, ổ `D:` trống 16.16 GB).
- Khảo sát mã nguồn `Test_adas_3D` (Panda3D 1.10.16, chế độ offscreen).
- Tạo cấu trúc thư mục độc lập tại `D:\DO_AN_MH\da2\train_adas\`, thiết lập `.gitignore`, báo cáo khảo sát `reports/01_system_and_hardware_survey.md` và chuẩn dữ liệu `docs/DATASET_SCHEMA.md`.
