# Quy trình kiểm thử (Windows)

Điều kiện: xe **kê bánh khỏi mặt đất**; nguồn motor có thể ngắt nhanh; điện thoại mở sẵn trang điều khiển (nút STOP vật lý trong tầm tay).
Ứng dụng không phát lệnh chuyển động khi mở và USB không bao giờ gửi lệnh.

## A. Không phần cứng
1. `setup.cmd` (tạo venv, chạy 72 test).
2. `run_fake.cmd`. Chọn ca → **Reset cảnh** → **Bắt đầu**. Kiểm tra banner cam "TELEMETRY GIẢ", log `_FAKE`, kết quả `SIM_ONLY`.
3. Tab *Camera / Fake*: chỉnh x/y/z/pitch/FOV; F11 trên cửa sổ camera chỉ khi có màn hình thứ hai.

## B. Nạp firmware V4 (do bạn thực hiện)
1. Mở `ADAS_DEMO_V4\esp32\adas_car_demo\adas_car_demo.ino`, board ESP32S3 Dev Module, USB CDC On Boot: Enabled. Ngắt nguồn motor/kê bánh khi nạp. Không xóa flash nếu muốn giữ hiệu chuẩn servo.
2. Dùng cổng USB native; đóng Serial Monitor. `python tools\usb_dump.py COM7`: ~10 dòng/s, `demoFirmware=4`, `pwmApplied=0`, `drive=0`.
3. Điện thoại: kiểm tra servo giữa/trái/phải trong MANUAL; lưu 50/90/130 nếu cần.
4. Pi: V4 vẫn `demoProtocol=2`, dùng `demo_runner.py` hiện có. Chạy Pi và chờ `CLEAR` trước các ca AUTO.

## C. Đối chiếu phần cứng (chưa có Pi)
`run_real.cmd COM5` → *Kết nối WebSocket* (Wi-Fi `ADAS_Car`). Dùng nút **GIỮ TIẾN** (gửi `DRIVE,F` + KEEP 200 ms). So sánh bảng ESP32 với motor/servo/đèn thật. Kiểm tra: nhả nút ⇒ drive=0 ≤ ~0,3 s; `STOP` ⇒ đèn hậu sáng 1–2 s.

## D. Chiều rẽ (ca T_LR)
Reset cảnh T_LR → Bắt đầu (xe thật chạy PWM 80 trên giá, servo ở phía >90°). Nhìn bánh trước thật: quay **trái** hay **phải**?
Nếu trái: `servo_high_turns="left"` (mặc định), nếu phải: `"right"`. Sửa `config.toml`, đặt `steer_direction_verified=true`, khởi động lại ứng dụng. Chưa làm bước này, các tiêu chí chiều lái/làn là INCONCLUSIVE.

## E. Ghép camera
1. OV5647 trước màn hình, đủ hình 640×480 chỉ gồm cửa sổ camera (đặt sát, không chéo). Cửa sổ giám sát nằm ngoài vùng này.
2. Chỉnh `camera.pos/pitch/hfov` đến khi cảnh trên Pi giống đường thật; ánh sáng màn hình: tắt tự đổi độ sáng, độ sáng cố định, tránh lóa.
3. Chạy Pi ở chế độ chỉ quan sát (`demo_runner.py --source picamera --uart /dev/serial0` không có `--bench-motors`) và xem Tiny 320 có nhận ra xe/vùng đường không. Nếu không: đổi màu xe, kích thước, độ sáng, vị trí camera ảo. Ghi lại thay đổi.

## F. Chạy các ca (mỗi ca: chọn → Reset → Bắt đầu → xác nhận)
Thứ tự: M0, M1, M2, M6, A1, A5, A8, A9, A6, M8, M8B, M9, M7, A7, rồi A2, A3, A4, M3, M4, M5, R1, R2.
Đường cùng chiều có đo lường (xem `TEST_PLAN_SAME_DIRECTION.md`): E1 → D1 → A2/A3 → A4 → X1; V1/V2 (mất hình ảnh do phần mềm, không cần thao tác tay).
- Pi chạy `demo_runner.py --source picamera --uart /dev/serial0 --bench-motors` (chương trình Pi hiện có) trước khi Bắt đầu; **khởi động lại Pi sau mọi ca có khóa STOP**.
- Ca có `THAO TÁC NGƯỜI` (A6, M9): làm đúng hướng dẫn rồi bấm *Đã thực hiện*.
- Reset cảnh chỉ được chấp nhận khi telemetry cho thấy `drive=0` và servo ≈ 90°.
- STOP trên giám sát gửi qua WebSocket; kết thúc ca ở trạng thái INVALID (không tính kết quả). Nếu mất WebSocket, dùng STOP trên điện thoại.

## G. Báo cáo
Tab *Kết quả* → *Xuất báo cáo*, hoặc `python tools\make_report.py` (gộp mọi `logs\*\result.json`). Báo cáo ghi: mã ca, cảnh, seed, kết quả từng tiêu chí, nguyên nhân gợi ý theo nhóm lỗi (nhận diện/quyết định, giao tiếp, thực thi ESP, mô phỏng), độ trễ trung vị/lớn nhất và định nghĩa đo.

## Khi có lỗi an toàn
Telemetry mất, ESP32 reset, WebSocket đứt ngoài kế hoạch, va chạm, ra ngoài đường, lỗi dựng hình: ca kết thúc, gửi `STOP` qua WebSocket nếu còn, ghi log. Kiểm tra xe và reset trước khi chạy lại. Bật lại ADAS không có nghĩa khóa STOP đã CLEAR.
