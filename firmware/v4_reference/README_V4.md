# Firmware ADAS DEMO V4 cho mô phỏng vòng kín

## Phạm vi
V4 bổ sung giao tiếp và bảo vệ ở ESP32 để laptop Panda3D phản ánh đầu ra xe. Không chứa Panda3D hoặc logic Pi trở về tâm làn. Pi vẫn phải tự nhận diện và phát lệnh. V3 được giữ riêng để quay lại khi cần.

## Nạp bằng Arduino IDE
1. Mở esp32/adas_car_demo/adas_car_demo.ino.
2. Board: ESP32S3 Dev Module; core đã kiểm thử 3.3.12.
3. USB Mode: USB-OTG (TinyUSB); USB CDC On Boot: Enabled. Cấu hình CLI: esp32:esp32:esp32s3:USBMode=default,CDCOnBoot=cdc.
4. Dùng cổng USB native của ESP32-S3 để nhận telemetry (cổng USB-UART riêng không phải USB CDC). Chọn COM đúng để nạp. Sau reset COM có thể thay đổi.
5. Không xóa toàn bộ flash nếu muốn giữ hiệu chỉnh servo đã lưu. Đóng Serial Monitor trước khi mở chương trình mô phỏng vì một COM chỉ nên có một bộ đọc.

## Thay đổi
- USB CDC xuất JSON sạch khoảng 10 Hz, không xen log debug. Không chờ laptop kết nối; bộ phát gửi từng phần, không tích lũy hàng đợi vô hạn.
- Có seq, ms, bootId, piAgeMs, assistAgeMs, pwmApplied, leftOutput, rightOutput, brake, stopReason, adasEnabled.
- AUTO chỉ từ WebSocket khi ADAS bật, không khóa, có ASSIST CLEAR mới trong 400 ms. Nếu bị từ chối trả ERR,AUTO_NOT_READY. Chạy Pi và chờ CLEAR trước khi bật AUTO.
- Tắt ADAS đưa về MANUAL và dừng. Điều khiển DRIVE/SPEED/STEER trong AUTO chuyển MANUAL và dừng trước; phải có thao tác tiếp theo mới chạy.
- HB từ Pi chỉ chứng minh kết nối, KHÔNG gia hạn lệnh chuyển động. ASSIST phải tiếp tục được gửi từ kết quả ảnh mới. Giữ timeout ASSIST 400 ms; không tăng lên 600 ms.
- WAIT trong MANUAL dừng và yêu cầu nhả rồi bấm TIẾN lại. WAIT khi AUTO đang chạy vẫn khóa. STOP và mất ASSIST vẫn khóa.
- LEFT/RIGHT đánh hết khoảng lái, tối đa 1000 ms liên tục; vượt giới hạn khóa với AVOID_TIMEOUT. Pi phải chấm dứt né trước giới hạn, không lặp LEFT/RIGHT vô hạn.
- Hướng lái V4 đặt âm=servoLeft, dương=servoRight. Mặc định 50/90/130; nếu đã lưu hiệu chỉnh thì dùng giá trị đang lưu. Đây là thay đổi so với đảo chiều lái trong V3: bắt buộc thử trái/phải khi kê bánh trước khi nối vòng kín.
- Giữ PWM 100/93/80/0, giới hạn không vượt tốc độ người dùng chọn; giữ quy tắc đèn và lưu bố cục trình duyệt từ V3.

## Thử ban đầu
Kê bánh khỏi đất. Bật nguồn, để MANUAL, không giữ TIẾN. Chưa bật ADAS demo. Mở USB bằng chương trình nhận ở laptop và xác nhận demoFirmware=4, pwmApplied=0, drive=0. Trên Pi vẫn dùng check_uart.py cũ, không mở cùng lúc với demo runner.

```powershell
py -m pip install pyserial
py monitor_usb.py --port COM7
```
Đổi COM7 thành cổng USB CDC thực tế. monitor_usb.py chỉ đọc, không gửi lệnh điều khiển; dùng Ctrl+C để dừng.

Dùng điện thoại kiểm tra servo giữa và từng bên trong MANUAL. Sau đó chạy Pi, bật ADAS demo, thử từng pha với bánh kê. Không dùng heartbeat để duy trì chạy khi model đứng hình.

## Tương thích Pi
Giữ demoProtocol=2 để chương trình demo hiện tại vẫn đọc trạng thái. Không cần chép lại model hoặc môi trường Python để thử UART/USB. Lệnh HB là tùy chọn, chương trình cũ chưa gửi HB vẫn dùng được vì ASSIST/GET_STATE đã cập nhật dấu hiệu kết nối.

Bản Pi hiện tại chưa triển khai đầy đủ thuật toán chỉnh từng nhịp về tâm làn. Firmware chỉ thực thi góc/pha; không tuyên bố vòng kín đã hoàn chỉnh. Khi phát triển Pi, LEFT/RIGHT chỉ dùng cho né hết lái; góc ASSIST CLEAR trong AUTO điều khiển chỉnh nhỏ. Nếu cần Pi chỉnh hướng hồi làn trong MANUAL, phải thiết kế pha riêng để phân biệt với lái tay; V4 chưa cho CLEAR ghi đè góc lái tay.

## Giới hạn
Không có encoder/cảm biến góc: servo là giá trị đã ghi tới thư viện, pwmApplied là duty đã đặt, không phải phép đo vật lý. Laptop phải dùng drive và pwmApplied, không dùng speed đơn lẻ để cho xe ảo chạy. Mất USB phải đóng băng mô phỏng và báo lỗi. ESP không tự dừng chỉ vì mất laptop trong MANUAL; bảo vệ Pi/KEEP vẫn chịu trách nhiệm. Khi lỗi ca, harness gửi STOP qua WebSocket nếu còn kết nối.

Đã kiểm thử phần mềm và biên dịch; chưa nạp hoặc thử V4 trên xe thật, chưa nghiệm thu USB/điện thoại thực.
