# Giao thức V4
USB: JSON UTF-8 một dòng, khoảng 100 ms/gói, chỉ đọc. Dùng bootId + seq để phát hiện reset/rớt gói. ms là millis ESP32, có tràn số; không trừ với timestamp Pi/laptop nếu chưa đồng bộ. Ghi thời gian nhận của laptop riêng.

| Trường | Ý nghĩa |
|---|---|
| demoFirmware | 4 |
| demoProtocol | 2, tương thích runner hiện có |
| seq | số vòng phát telemetry, có thể nhảy nếu laptop đọc chậm |
| bootId | số ngẫu nhiên mỗi lần boot, không phải UUID bảo đảm duy nhất |
| pwmApplied | 0..255 duty đặt vào hai động cơ; 0 khi dừng |
| speed | 0..100 mức tốc độ đặt; có thể khác 0 dù drive=0 |
| drive | -1 lùi, 0 dừng, 1 tiến |
| wheel | -90..90 góc điều khiển logic, không phải góc bánh đo được |
| servo, servoTarget | giá trị servo hiện tại/đích, 90 là giữa theo hiệu chỉnh |
| leftOutput, rightOutput | mức GPIO đèn tức thời, đã gồm nháy/phanh |
| brake | hiệu ứng phanh đang hoạt động, không phải GPIO luôn sáng |
| rear,left,right,hazard | các cờ đèn người dùng; không dùng làm mức đèn tức thời |
| piAgeMs | tuổi bất kỳ lệnh UART nhận từ Pi; -1 nếu chưa thấy |
| assistAgeMs | tuổi ASSIST hợp lệ gần nhất; -1 khi chưa có hoặc đã xóa trạng thái |
| demoResumeRequired | MANUAL cần nhả rồi bấm lại sau WAIT |
| stopReason | BOOT/NONE/RELEASE/MANUAL_TIMEOUT/ASSIST_TIMEOUT/VISION_WAIT/ASSIST_STOP/AVOID_TIMEOUT/COMMAND_STOP/MODE_CHANGE/DEMO_RESET/WS_DISCONNECT |

ASSIST age không phải tuổi khung hình. Pi phải kiểm tra tuổi ảnh trước khi gửi. HB không làm mới ASSIST.

UART 115200 8N1: ASSIST,<CLEAR|SLOW93|SLOW80|LEFT|RIGHT|STOP|WAIT>,<-20..20>; GET_STATE; HB; STOP. Xuống dòng LF. HB chỉ từ Pi, trả OK,HB. Đọc phản hồi liên tục.

WebSocket port81: DEMO,ON|OFF; MODE,MANUAL|AUTO; DRIVE,F|S; SPEED,n; STEER,n; KEEP; STOP; GET_STATE. DRIVE,R bị từ chối khi ADAS bật. USB không có parser lệnh tay.

ASSIST LEFT/RIGHT bỏ qua góc nhỏ đi kèm, áp hết khoảng hiệu chỉnh tương ứng. CLEAR/SLOW trong AUTO áp góc -20..20 theo ánh xạ wheelToServo; trong MANUAL giữ góc lái tay.

Telemetry dùng hai GPIO LED chung cho chức năng hậu/xi nhan như phần cứng hiện tại. Không giả định có GPIO đèn phanh riêng.
