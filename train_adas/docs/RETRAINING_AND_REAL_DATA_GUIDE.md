# Hướng dẫn Thu thập Dữ liệu Mới & Huấn luyện lại / Fine-tune Sim-to-Real

Tài liệu này hướng dẫn quy trình mở rộng dữ liệu và huấn luyện lại hệ thống AI của Nhiệm vụ B (`D:\DO_AN_MH\da2\train_adas\`) trong tương lai.

---

## 1. Kích hoạt môi trường phát triển trên Windows 11

```powershell
Set-Location "D:\DO_AN_MH\da2\train_adas"
.\.venv\Scripts\Activate.ps1
```

---

## 2. Sinh thêm dữ liệu tổng hợp từ Test3D / Panda3D

1. Sao chép hoặc chỉnh sửa file cấu hình trong `configs/` (ví dụ `configs/generator_full_v1.yaml`), đặt `version` mới và `seed` mới.
2. Chạy bộ sinh dữ liệu Dual-Pass và công cụ kiểm chứng nhãn:

```powershell
python -m dataset_generator.generate --config configs/generator_full_v1.yaml
python -m data_tools.verify_and_visualize `
  --dataset datasets/synth_full_v1 `
  --vis-dir reports/full_v1_visual_inspection `
  --num-vis 20 `
  --report-out reports/04b_full_dataset_verification.json
```

Chỉ tiến hành train khi `passed: true` và `num_errors: 0`.

---

## 3. Thu thập, Gán nhãn & Khóa tập Test Thực tế từ Camera OV5647

1. **Thu ảnh sạch trên xe:** Lưu khung hình gốc `640×480` từ `Picamera2` **trước khi vẽ overlay AI** (ví dụ từ thư mục `evidence/*_raw.png` của `run.py` hoặc quay video `.mp4` độc lập).
2. **Tách riêng tập đánh giá cố định (`real_eval_locked`):** Chọn các phiên chạy độc lập (đường thẳng, đường cong, lệch làn, ánh sáng thay đổi, có vật cản) đưa vào tập khóa đánh giá — tuyệt đối không đưa vào `dataset_dirs` của quá trình train:

```powershell
python -m data_tools.real_capture_and_prelabel `
  --source "D:\duong_dan_phien_test_xe_that" `
  --out datasets/real_eval_locked `
  --session "run_eval_track_01" `
  --every 5 `
  --locked-eval `
  --export-label-studio datasets/real_eval_locked/label_studio_import.json
```

3. **Chuẩn bị tập Fine-tune thực tế (`real_train_v1`):**

```powershell
python -m data_tools.real_capture_and_prelabel `
  --source "D:\duong_dan_phien_train_xe_that" `
  --out datasets/real_train_v1 `
  --session "run_train_track_01" `
  --every 4 `
  --split train `
  --export-label-studio datasets/real_train_v1/label_studio_import.json
```

4. **Lưu ý về Masked Loss:** Mặc định công cụ gán `255` (`ignore_index`) cho mask chưa gán nhãn và đặt `task_valid = false` trong `meta/<sample_id>.json`. Khi bạn hoàn tất gán nhãn nhiệm vụ nào (ví dụ chỉ gán nhãn `masks_road` và `masks_lane`), hãy bật cờ `task_valid.road_seg = true`, `task_valid.lane_seg = true`. Hệ thống `MultiTaskADASLoss` sẽ tự động học các nhiệm vụ có nhãn và bỏ qua nhiệm vụ chưa gán nhãn mà không coi là background.

---

## 4. Huấn luyện mới hoặc Fine-tune từ Checkpoint đã Pretrain

- **Huấn luyện từ cấu hình:**

```powershell
python -m training.trainer --config configs/train_pirep_small_320x240.yaml
```

- **Tiếp tục huấn luyện khi bị gián đoạn (`--resume`):**

```powershell
python -m training.trainer --config configs/train_pirep_small_320x240.yaml --resume
```

- **Kết hợp dữ liệu Tổng hợp + Thực tế:** Trong file YAML, liệt kê cả hai nguồn dưới `data.dataset_dirs`:

```yaml
data:
  dataset_dirs:
    - "datasets/synth_full_v1"
    - "datasets/real_train_v1"
```

Khi kết thúc, `trainer.py` tự động gộp cấu trúc `RepConvBlock` (`switch_to_deploy()`), xuất file `<experiment_name>_best.onnx`, kiểm tra sai số số học ONNX Runtime (`< 1e-5`, `0` pixel sai lệch mask) và vẽ biểu đồ hội tụ tại `reports/<experiment_name>/loss_and_metrics_curves.png`.
