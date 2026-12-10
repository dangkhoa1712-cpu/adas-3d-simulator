# Hướng dẫn Tích hợp ADAS, Kiểm thử An toàn Xe thật & Rollback (Giai đoạn 14 – 16)

## 1. Nguyên tắc An toàn Bắt buộc
- **Không tự động ghi đè model đang chạy trên xe** và **không thay đổi firmware ESP32-S3** (`adas_car_fix6.ino` rev52 / giao thức `ASSIST,<phase>,<angle>`).
- Bảo toàn 100% cơ chế **Fail-safe** (`FRESH = 0.45s`, `DEMO_TIMEOUT = 600ms`, `StableRoad`, khóa mềm / khóa cứng STOP) và **Manual Override**.
- Tuân thủ đúng thứ tự 6 bước kiểm thử trước khi cho bánh xe chạm đất.

---

## 2. Thứ tự 6 Bước Kiểm thử & Triển khai trên Raspberry Pi 4

### Bước 1 & 2 — Kiểm thử Offline & Video/Ảnh đã ghi trên Laptop
```powershell
Set-Location "D:\DO_AN_MH\da2\train_adas"
.\.venv\Scripts\python.exe -m evaluation.compare_models_and_real_logs `
  --dataset datasets/synth_full_v1 `
  --experiments B1_pirep_nano_320x240 B1_mobilev3_320x240 B1_pirep_small_320x240
```

### Bước 3 — Benchmark Độc lập Trực tiếp trên Raspberry Pi 4 (Chưa mở UART/Motor)
Chép file ONNX đã chọn, `benchmarks/pi4_hardware_benchmark.py` và `deployment/pi_adas_adapter.py`, `deployment/ego_lane.py` sang một thư mục riêng trên Pi (`/home/phuong/Khoa_da2/task_b_trial/`):

```bash
mkdir -p /home/phuong/Khoa_da2/task_b_trial
# Chạy trên Pi (dùng sẵn venv ONNX Runtime hiện có, không cần cài PyTorch):
/home/phuong/Khoa_da2/yolop_pi/.venv/bin/python /home/phuong/Khoa_da2/task_b_trial/pi4_hardware_benchmark.py \
  --model /home/phuong/Khoa_da2/task_b_trial/B1_pirep_small_320x240_best.onnx \
  --threads 4 --runs 200 --out /home/phuong/Khoa_da2/task_b_trial/pi4_bench_B1.json
```
Kiểm tra `throttled=0x0`, nhiệt độ `< 75°C`, RAM và `steady_e2e_fps` thực tế trên Pi 4, đối chiếu cùng điều kiện với `trilitenet-tiny-320-fp32.onnx`.

### Bước 4 — Tích hợp qua Adapter (Chuyển đổi A0 / A1 / B không sửa Planner)
`deployment/pi_adas_adapter.py` cung cấp lớp `PiADASModelAdapter` có chữ ký giống hệt `ExperimentModel` trong `ADAS_XE/pi_recovery_moi_nhat/run.py`:
```python
# Thay vì sửa planner hay UART, chỉ chọn backend qua biến môi trường hoặc cờ CLI:
import os
if os.environ.get("ADAS_MODEL_BACKEND", "A0") == "B":
    from pi_adas_adapter import PiADASModelAdapter
    model = PiADASModelAdapter("/home/phuong/Khoa_da2/task_b_trial/B1_best.onnx", threads=4, spin=False)
else:
    model = ExperimentModel(find_model("trilitenet-tiny-320-fp32"), 4, False)
```

### Bước 5 — Kiểm thử Quan sát Camera & Vòng kín Test3D (Xe kê bánh khỏi mặt đất!)
1. **Kê chắc 4 bánh xe khỏi mặt đất**, tắt service `adas-pi` nền để tránh tranh chấp camera/UART.
2. Chạy chế độ **chỉ quan sát (`MONITOR ONLY`, không có `--bench-motors`)**:
   ```bash
   ADAS_MODEL_BACKEND=B /home/phuong/Khoa_da2/yolop_pi/.venv/bin/python run.py --view --seconds 60
   ```
   Xác nhận vùng đường xanh lá, vạch làn và hộp phương tiện/vật cản hiển thị ổn định.
3. Mở `Test_adas_3D` trên laptop (`run_real.cmd`), chạy cùng bộ kịch bản chuẩn (`T_LR`, `A5` giữ làn, `D1`/`E1` dừng và phục hồi) trên cả `ADAS_MODEL_BACKEND=A0` và `ADAS_MODEL_BACKEND=B` để đối chiếu công bằng.

### Bước 6 — Kiểm thử Xe thực tế trên Đường thử Khép kín
Chỉ thực hiện sau khi Bước 1–5 đạt yêu cầu:
- Đường thử khép kín, không có người/vật nuôi cắt ngang.
- Bắt đầu ở chế độ **MANUAL + ADAS** tốc độ thấp nhất ổn định (`PWM 80%`), luôn giữ tay trên nút **STOP khẩn cấp** của điện thoại/laptop.
- Xác minh dừng an toàn trước vật cản tĩnh ở nhiều khoảng cách và xác minh STOP tay giữ nguyên trạng thái dừng.

---

## 3. Quy trình Rollback Tức thời về TriLiteNet Tiny 320 (`A0`)
Nếu phát hiện bất kỳ hiện tượng bất thường nào về nhận diện hoặc độ trễ:
1. Bấm **STOP** trên giao diện điều khiển và nhấn `Ctrl+C` dừng tiến trình `run.py`.
2. Chạy lại ngay model gốc `TriLiteNet Tiny 320` bằng cách bỏ biến môi trường `ADAS_MODEL_BACKEND` (mặc định luôn về `A0`):
   ```bash
   /home/phuong/Khoa_da2/yolop_pi/.venv/bin/python run.py --view --seconds 120
   ```
Không có bất kỳ file cấu hình gốc, ROI, trọng số TriLiteNet hay firmware ESP32 nào bị thay đổi, nên việc rollback diễn ra tức thời 100%.
