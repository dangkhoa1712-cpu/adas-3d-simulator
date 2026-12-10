# Gói model B1 để nạp lên Raspberry Pi khi cần

Model: `B1_pirep_small_320x240_best.onnx` (PiRepADAS Small, FP32, 320×240), cùng adapter và bộ vẽ tâm làn chụp từ nguồn laptop tại lúc đóng gói. Xem VERSION và SHA256SUMS để xác định chính xác bản nguồn.

## 1. Chép từ Windows

Nhấp đôi **CHEP_MODEL.cmd**, nhập `phuong@IP_PI` hoặc `phuong@hostname`, rồi nhập mật khẩu SSH nếu được hỏi. Windows cần OpenSSH Client (`ssh`, `scp`).

Script chép gói, giải nén vào **thư mục mới** `/home/phuong/adas_models/B1_20261208_XXXXXX`, kiểm tra hash và chạy model trên ảnh mẫu. Lưu lại đường dẫn `MODEL DIRECTORY` in ra. Thành công phải có `VERIFIED` và `READY`.

Không tự nối tới Pi trong lúc tạo gói này. Khi bạn chạy script, nó không ghi đè model cũ, không đổi service, không mở camera/UART và không nạp ESP32. Chép xong chưa có nghĩa `run.py` đã chọn model mới.

## 2. Kiểm tra lại trên Pi

```bash
cd /home/phuong/adas_models/B1_20261208_XXXXXX
bash KIEM_TRA.sh
```

Mặc định dùng `/home/phuong/Khoa_da2/yolop_pi/.venv/bin/python`. Nếu venv khác:

```bash
PYTHON_BIN=/duong/dan/venv/bin/python bash KIEM_TRA.sh
```

Cần Python >=3.10, numpy, OpenCV, ONNX Runtime CPU tương thích Raspberry Pi OS/kiến trúc CPU. Không cần PyTorch. Script không tự cài hoặc nâng cấp thư viện. Khi thiếu thư viện, dùng môi trường Pi tương thích rồi chạy lại; file đã chép vẫn ở đường dẫn được in ra.

## 3. Xem kết quả và đo trên Pi

```bash
PY=/home/phuong/Khoa_da2/yolop_pi/.venv/bin/python
"$PY" monitor.py --image sample.jpg --out preview.jpg
"$PY" pi4_hardware_benchmark.py --model model.onnx --runs 150 --out benchmark_pi.json
```

Benchmark đo suy luận/hậu xử lý, không bao gồm vẽ làn hoặc camera–servo.

Để xem camera trên màn hình desktop của Pi, đóng ứng dụng đang chiếm camera, rồi chỉ rõ thư mục **chứa vision_core.py của bản Pi đang dùng**:

```bash
"$PY" monitor.py --camera-bundle /home/phuong/Khoa_da2/ADAS_Pi_Experiments --seconds 60
```

Nếu `vision_core.py` ở chỗ khác, thay đường dẫn. Đây là preview toàn khung; không áp dụng ROI của pipeline xe. Cần phiên desktop và OpenCV có GUI. Nhấn Q/Esc để thoát. Preview không có planner hay lệnh UART.

## 4. Chọn model trong pipeline hiện có

Bản `pi_recovery_moi_nhat/run.py` trên laptop hiện khởi tạo `ExperimentModel` cố định; chỉ đặt `ADAS_MODEL_BACKEND=B` sẽ chưa có tác dụng. Gói này không tự vá `run.py`, vì bản thật trên Pi có thể đã thay đổi.

Khi chủ động tích hợp vào bản làm việc trên Pi, thay **dòng khởi tạo model** bằng đoạn dưới (điền thư mục `MODEL DIRECTORY` thực tế):

```python
import sys
sys.path.insert(0, '/home/phuong/adas_models/B1_20261208_XXXXXX')
from load_model import load_model
model = load_model(threads=4)
```

Giữ nguyên lời gọi `model.predict(frame, confidence, iou)`; giá trị trả về vẫn là `((boxes, road_bin, lane_bin), timing)`. Muốn vẽ đúng tâm làn của gói, dùng `model.annotate(frame, boxes, road_bin, lane_bin)`. Bộ vẽ cũ trong viewer không tự chuyển theo model mới.

Các lớp boxes là 0=car, 1=truck, 2=cone, 3=barrier. Road mask là vùng drivable, lane mask gồm các vạch. Cần đối chiếu cách policy hiện tại lọc lớp; chỉ khớp chữ ký predict không chứng minh tương thích toàn bộ điều khiển. Tâm làn hiển thị không thay thuật toán giữ làn trong planner.

Quay về model cũ: khôi phục dòng khởi tạo cũ trong bản làm việc. Gói không sửa bản vận hành hoặc firmware. Chưa xác nhận hoạt động trên Pi, chưa đo tốc độ trên Pi hoặc thử điều khiển xe.
