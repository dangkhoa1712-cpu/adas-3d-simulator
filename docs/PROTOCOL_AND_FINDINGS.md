# Cập nhật cho firmware V4 (ưu tiên đọc phần này)

Đã đọc `ADAS_DEMO_V4/esp32/adas_car_demo/adas_car_demo.ino` (sha256 `7196210421e0…bcb8d`), `PROTOCOL_USB.md`, `README_V4.md`, `monitor_usb.py`.
Các mục 1–3 bên dưới viết cho V2; thay đổi nhờ V4:

| Phát hiện cũ (V2) | Với V4 |
|---|---|
| Không có JSON USB | **Có**: `seq, ms, bootId, piAgeMs, assistAgeMs, pwmApplied, leftOutput, rightOutput, brake, stopReason, adasEnabled, demoFirmware=4, demoResumeRequired`. Bản vá V2 không còn cần |
| `ASSIST ±20` chỉ ~20% hành trình | V4: `LEFT/RIGHT` áp hết khoảng lái, tối đa 1000 ms rồi khóa `AVOID_TIMEOUT`. Tiêu chí `avoid_side ≥ 0,9` giờ có thể đạt |
| `STEERING_REVERSED=true` | V4: `false`; wheel âm = `servoLeft(50)`, dương = `servoRight(130)`. Mặc định cấu hình đổi thành `servo_high_turns="right"`. **Chiều rẽ vật lý vẫn phải kiểm bằng T_LR**; V4 đổi chiều so với V3 nên hiệu chuẩn cũ không còn đúng |
| `MODE,AUTO` bật ngay | V4 từ chối (`ERR,AUTO_NOT_READY`) trừ khi ADAS bật, không khóa và có `CLEAR` mới <400 ms. Ca A* thử lại `MODE,AUTO` mỗi 0,5 s tới 8 s; **Pi phải đang chạy và thấy đường thông thoáng** |
| M9 | V4: `WAIT` trong MANUAL dừng và đòi nhả rồi bấm lại (`demoResumeRequired`). Tiêu chí hiện chỉ kiểm không tự chạy lại; chưa kiểm bước nhả-bấm lại |
| `DRIVE,R` | V4 từ chối khi ADAS bật |
| `assistCount` | Vẫn không có. Mốc mất Pi (A6) suy từ `assistAgeMs` (ASSIST mới ⇒ tuổi giảm); có thể lệch ~100 ms |
| `pwmPct` | V4 gửi `pwmApplied` là **duty 0..255**; đổi `round(duty·100/255)` (237→93, 204→80) |
| Tuổi nhận diện | Vẫn không có: `assistAgeMs` là tuổi ASSIST, không phải tuổi khung ảnh. Cần log Pi |
| R1/R2 | README V4 nói Pi chưa có logic về tâm làn từng nhịp: dự kiến FAIL/INCONCLUSIVE |
| `stopReason` | V4: `BOOT/NONE/RELEASE/MANUAL_TIMEOUT/ASSIST_TIMEOUT/VISION_WAIT/ASSIST_STOP/AVOID_TIMEOUT/COMMAND_STOP/MODE_CHANGE/DEMO_RESET/WS_DISCONNECT` (hiển thị nguyên văn, chưa chấm theo giá trị) |

Chưa xác minh với V4 (cần thử trên mạch): tần số USB thực, việc `DEMO,ON` có xóa khóa STOP như V2 hay không (V4 có `DEMO_RESET`), chiều quay servo thực.

---
# (V2) Giao thức và phát hiện gốc

Nguồn đã đọc (2026-11-15): `ADAS_DEMO_V2/esp32/adas_car_demo/adas_car_demo.ino` (= `adas_car_full.txt`, chỉ khác CRLF),
`ADAS_DEMO_V2/Tiny320_DEMO_V2.tar.gz` (`demo_runner.py`, `demo_policy.py`), `Tiny320_UART/pi_uart_adas.py`, `control_policy.py`.
Không có tệp nào chứa `demoFirmware` / `demoResumeRequired`; phần "V3" trong yêu cầu **chưa được xác minh**, chương trình không dựa vào nó.

## 1. Giao thức đã xác nhận

**UART Pi → ESP32 (115200, `\n`):** `ASSIST,<CLEAR|SLOW93|SLOW80|LEFT|RIGHT|STOP|WAIT>,<-20..20>`, `GET_STATE`, `STOP`.
ESP32 chỉ nhận ASSIST khi `demoEnabled` (bật từ điện thoại). Góc ASSIST là hệ góc vô-lăng firmware (`wheelAngle -90..90`), không phải góc servo.

**WebSocket (cổng 81):** `DEMO,ON|OFF`, `MODE,AUTO|MANUAL`, `DRIVE,F|R|S`, `SPEED,n`, `STEER,n`, `KEEP`, `STOP`, `GET_STATE`, `PING`, … Điện thoại: bấm giữ ⇒ `DRIVE,F` rồi `KEEP` mỗi 200 ms; nhả ⇒ `DRIVE,S`.

**Hằng số firmware:** `DEMO_TIMEOUT=400 ms`, `MANUAL_TIMEOUT=600 ms`, `AUTO_TIMEOUT=800 ms`, `PI_ONLINE_TIMEOUT=1500 ms`. Tuổi ảnh 300 ms nằm phía Pi (`Gate`/`demo_runner`). Không thay đổi.

**JSON trạng thái hiện có** (`buildStateJson`): `mode, speed, drive, wheel, servo, servoTarget, servoLeft, servoCenter, servoRight, rear, left, right, hazard, piOnline, seatbelt, volume, audioReady, demoProtocol, demoEnabled, demoStopLatched, manualIntent, adasPhase, adasSignal`.

**Đường USB hiện tại:** `Serial` (115200) chỉ in log text (`FWD PWM=…`, `PI >> …`, `MODE -> …`). **Không có JSON 10 Hz qua USB.** JSON chỉ ra WebSocket (khi đổi trạng thái, ≥100 ms) và `Serial2` (khi nhận `GET_STATE`).
⇒ Cần bản vá firmware. Không thể đối chiếu motor/servo/đèn qua USB nếu chưa vá.

## 2. Bản vá `firmware/apply_usb_telemetry_patch.py` (usbProto=1)

Tạo bản sao; 16 điểm neo, mỗi điểm phải khớp đúng 1 lần, nếu không script dừng. Biên dịch được (`esp32:esp32:esp32s3`, core 3.3.12, ESP32Servo 3.2.1, WebSockets 2.7.2). **Chưa nạp, chưa chạy trên mạch.**

Thêm **chỉ vào dòng USB** (WebSocket/UART giữ nguyên độ dài, vì UART Pi 115200 baud: thêm ~270 byte vào mỗi trả lời `GET_STATE` sẽ chặn vòng lặp ESP32 thêm ~23 ms):

| Trường | Định nghĩa |
|---|---|
| `usbProto`, `fw` | phiên bản giao thức USB (1) và nhãn firmware `V2-usbtele1` |
| `seq` | số thứ tự dòng USB; khoảng nhảy = dòng bị bỏ do bộ đệm đầy |
| `ms` | `millis()` ESP32 (không dùng để trừ với thời gian Pi/laptop) |
| `boot` | số ngẫu nhiên mỗi lần khởi động; đổi ⇒ ESP32 reset (ca INVALID) |
| `piAgeMs` | ms từ **bất kỳ** dòng nào của Pi (kể cả `GET_STATE`) = "Pi còn kết nối"; −1 nếu chưa từng |
| `assistAgeMs`, `assistCount` | ms từ / số lần ASSIST hợp lệ = "Pi còn gửi lệnh". **Không phải tuổi nhận diện**: Pi V2 gửi `ASSIST,WAIT` khi ảnh quá hạn nên `assistCount` vẫn tăng. Tuổi/khung nhận diện thật phải lấy từ log Pi |
| `manualAgeMs` | ms từ lệnh tay hợp lệ gần nhất (đường điều khiển tay còn sống) |
| `pwmPct`, `pwmDuty` | PWM % và duty 0..255 thực áp dụng (0 khi `drive=0`) |
| `ledL`, `ledR` | mức tức thời GPIO21/GPIO47 (khác `left/right/hazard` là cờ bật tắt chức năng) |
| `stopReason` | `BOOT, RELEASE, MANUAL_TIMEOUT, NO_ASSIST_YET, ASSIST_TIMEOUT, ADAS_STOP, ADAS_WAIT, STOP_CMD_WS, STOP_CMD_PI, WS_DISCONNECT, MANUAL_FAILSAFE, AUTO_FAILSAFE` |

Ba khái niệm mục 11: (1) Pi còn kết nối = `piAgeMs`; (2) Pi còn tạo kết quả mới = **chưa đo được từ ESP32** (chỉ có `assistCount`, cần log Pi); (3) ESP32 còn nhận lệnh hợp lệ = `assistAgeMs` (AUTO) / `manualAgeMs` (MANUAL). Heartbeat (`GET_STATE`, `PING`) chỉ cập nhật `piAgeMs`, không đụng `assistAgeMs`, đúng logic firmware (`GET_STATE/PING/LIGHT không gia hạn quyền chuyển động`).

Phụ: `Serial.setTxBufferSize(1024)` trước `begin()` và `availableForWrite()` trước khi ghi để không chặn vòng điều khiển. Nếu dùng cầu USB-UART 115200 baud, tải USB khoảng 5,6 KB/s trên 11,5 KB/s: nên chuyển sang USB-CDC gốc hoặc tăng baud và sửa `usb.baud`.

Tùy chọn `--avoid-full-lock` (**thay đổi hành vi**, mặc định tắt): xem phát hiện 2.

## 3. Phát hiện lệch so với yêu cầu (cần bạn quyết định)

1. **Không có JSON USB** (mục 1) ⇒ bản vá.
2. **Né chưa tới giới hạn lái.** `ASSIST,LEFT,-20` ⇒ `setSteering(-20)` ⇒ `wheelToServo` (có `STEERING_REVERSED`): servo ≈ 98° (với 50/90/130) hoặc 96° (mặc định firmware 60/90/120), tức ~20% hành trình, không phải 130°/50° như mục 7. Trong 1 s tối đa, xe ảo chỉ lệch ngang <1 m ở cấu hình mặc định ⇒ A2/A3/M3 sẽ FAIL (tiêu chí `avoid_side` yêu cầu ≥0,9 hành trình). Chọn: giữ nguyên (ghi nhận lỗi) hoặc dùng `--avoid-full-lock` (±90 ⇒ servo chạm giới hạn đã hiệu chỉnh). Pi `Tiny320_UART` (`CTRL,F,speed,angle` ±20) cũng giới hạn ±20.
3. **Hiệu chuẩn servo.** Firmware mặc định đọc `Preferences`: 60/90/120. Bạn xác nhận 50/90/130 ⇒ phải đã lưu bằng lệnh `CAL,50,90,130` trên điện thoại. Ứng dụng so telemetry (`servoLeft/Center/Right`) với `config.toml` và cảnh báo khi lệch.
4. **Chiều rẽ chưa biết.** `STEERING_REVERSED=true`: UI trái (`wheel<0`) ⇒ servo phía `servoRight`. Cấu hình mặc định `servo_high_turns="left"` là suy luận từ firmware, **chưa kiểm**. Cho tới khi chạy T_LR và đặt `steer_direction_verified=true`, mọi tiêu chí phụ thuộc chiều lái/làn là INCONCLUSIVE.
5. **Mở khóa STOP.** `DEMO,ON/OFF` từ WebSocket (laptop cũng qua được kiểm tra `source==WEBSOCKET`) xóa `demoStopLatched`. Nút Bắt đầu của ca gửi `DEMO,ON` (sau hộp thoại xác nhận) ⇒ đó là thao tác người điều khiển được định nghĩa để reset. `ASSIST,CLEAR` **không** mở khóa (xác nhận trong mã: nhánh `demoStopLatched` gọi `demoStop(true)` trước khi xét pha).
6. **Pi V2 tự khóa.** `Planner.stopped=True` giữ tới khi khởi động lại chương trình. Mỗi ca có khóa phải khởi động lại Pi.
7. **M9 (ảnh quá hạn).** Firmware khóa vĩnh viễn (`demoStopLatched`) thay vì "nhả rồi bấm lại khi dữ liệu hợp lệ" như mục 8. Tiêu chí M9 chỉ yêu cầu *không tự chạy lại* (đúng với cả hai cách).
8. **R1 (về giữa làn bằng nhịp ngắn) và R2 (mất làn).** Pi V2 (`demo_policy.py`) **không có** logic trả lái về giữa làn nhiều nhịp sau né; nó chỉ chạy `LEFT/RIGHT` tối đa 1 s rồi `STOP` nếu nguy cơ chưa hết. R1 dự kiến FAIL/INCONCLUSIVE; đây là kết quả đúng, không phải lỗi mô phỏng. R2: Pi dùng mặt nạ *vùng đường*, nên xóa vạch kẻ có thể không làm Pi dừng; nếu không dừng, báo cáo ghi đúng như vậy.
9. **Làn mục tiêu** được định nghĩa theo từng ca (`target_lane`): A2/A3/M3 = giữ làn mới; R1 = quay về làn ban đầu.
10. **Heuristic phía Pi không đo mét.** Ngưỡng 58/72/82/92% chiều cao khung là hình ảnh; vì vậy cảnh phải đặt khoảng cách theo cảm nhận ảnh, và A1/M2 có thể đi tới STOP sau chuỗi giảm tốc (tiêu chí chỉ yêu cầu thứ tự 100→93→80).

## 4. Ánh xạ trạng thái ESP32 → xe ảo (`vehicle.py`)

- Tốc độ = `drive` × bảng(PWM). `drive=0` ⇒ 0 tức thì (không nội suy che STOP). PWM lấy `pwmPct` nếu có, nếu không dùng `speed` (giao diện hiển thị "suy ra").
- Góc bánh = `±max_wheel_deg × (servo−90)/(130−90 hoặc 90−50)`, dấu theo `servo_high_turns`. Hoặc `steer_source="wheel"` dùng trường `wheel`.
- Mô hình xe đạp: `ψ' = v/L·tan δ`. Không có thành phần phản hồi nào.
- Đèn xe ảo: `ledL/ledR` tức thời nếu có; nếu firmware cũ, suy từ cờ và giao diện ghi "suy ra từ cờ".
