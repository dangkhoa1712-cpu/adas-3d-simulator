# ADAS 3D — mô phỏng vòng kín (Panda3D) cho Raspberry Pi + ESP32-S3

Laptop dựng cảnh đường 3 làn từ camera hành trình ảo → camera OV5647 quay màn hình → Pi (TriLiteNet Tiny 320) → UART → ESP32-S3 → xe thật (kê bánh) → USB (JSON, chỉ nhận) → laptop cập nhật xe ảo → cảnh mới.

> **Trạng thái thật của gói này (xem `docs/STATUS.md`):** mã chạy được và đã kiểm thử bằng 72 bài thử đơn vị
> + chạy thử vòng lặp với telemetry **giả** + dựng hình thật. **Chưa** chạy với ESP32/Pi/camera thật,
> **chưa** nạp firmware, **chưa** thử TriLiteNet trên cảnh này. Không có ca nào được báo PASS bằng phần cứng.

![camera](docs/images/camera_view_A2.png)

## 1. Nguyên tắc đã cài đặt

| Yêu cầu | Cài đặt |
|---|---|
| Mô phỏng không tự quyết định | `vehicle.py` chỉ tích phân động học từ trạng thái ESP32; không giữ làn, không né, không kéo về tâm (có test `test_no_self_centering`) |
| Đầu vào xe ảo = trạng thái ESP32 đã áp dụng | `drive`, `pwmPct` (hoặc `speed` nếu firmware cũ), `servo` đang áp dụng. `drive=0` ⇒ truyền động = 0 dù `speed` còn giá trị |
| Không gửi đáp án cho Pi | Pi chỉ thấy ảnh. `world.py` (tọa độ, khoảng cách) chỉ dùng chấm điểm |
| USB chỉ nhận | `usb_reader.py` không có lệnh ghi; test kiểm tra `written == b""` |
| Lệnh tay qua WebSocket tách khỏi xe ảo | `ws_commander.py` không import xe/cảnh; danh sách lệnh cho phép cố định (không có `ASSIST`, `CTRL`, `CAL`, `LIGHT`) |
| KEEP tách luồng dựng hình, chỉ khi giữ tiến | KEEP do vòng asyncio riêng của `ws_commander`, chỉ phát khi `DRIVE,F` đang hiệu lực; dừng khi `DRIVE,S`/`STOP`/ngắt |
| Mất USB ⇒ đóng băng + ca không hợp lệ | `loss_timeout_ms` (500 ms); `runner.py` kết thúc ca `INVALID`, gửi STOP nếu WebSocket còn |
| Không PASS khi thiếu bằng chứng | Trường thiếu ⇒ `INCONCLUSIVE`; telemetry giả ⇒ `SIM_ONLY`; lỗi dựng hình/vòng lặp ⇒ `INVALID` |
| Không tự nạp firmware / không tự chạy motor | Khởi động không gửi lệnh nào; ca chỉ bắt đầu sau Reset cảnh + hộp thoại xác nhận |
| Cửa sổ camera sạch | Không chữ/khung/overlay/rung; chỉ F11 (toàn màn hình) |
| Xe ảo chỉ theo trạng thái ESP **đã áp dụng** | `pwmApplied`/`drive`/`servo` ESP báo; PWM Pi *yêu cầu* không được dùng. PWM→m/s qua bảng hiệu chỉnh (PWM 100 ≠ 100 km/h); quán tính gần 0 (dừng ≤ 0,1 s; hằng số `MAX_SPEED_MS`, `ACCEL_TIME`, `SLOW_TIME`, `BRAKE_TIME`, `STOP_SNAP_SPEED` đầu `vehicle.py`), quay lái hữu hạn (`[dynamics]`). Mất/cũ dữ liệu ESP ⇒ cảnh báo, rồi đóng băng + hủy ca |
| Đo kết quả mỗi ca | Bảng chỉ số tự động (va chạm, khoảng cách nhỏ nhất, lệch tâm/hướng so với làn, thời gian chuyển làn, số lần dừng, chuyển trạng thái ESP) trong `result.json`, giám sát và báo cáo. Xem `docs/TEST_PLAN_SAME_DIRECTION.md` |
| Giám sát không che camera | `monitor.layout=auto` đặt cạnh/dưới cửa sổ camera; cảnh báo nếu màn hình quá nhỏ |

## 2. Cài đặt (Windows, Python 3.11/3.12 64-bit)

```bat
cd /d D:\DO_AN_MH\da2\Test_adas_3D
setup.cmd
```
`setup.cmd` tạo `.venv`, cài `panda3d`, `pyserial`, `websockets`, `numpy` và chạy bài thử đơn vị.
Cần card đồ họa có OpenGL (Panda3D). Pillow chỉ cần cho `tools/selftest.py` chụp màn hình (tùy chọn).

## 3. Chạy thử không phần cứng (bắt buộc làm trước)

```bat
run_fake.cmd
```
Thanh trên cùng màu cam "TELEMETRY GIẢ" luôn hiển thị. Tab "Camera / Fake" có nút điều khiển ESP32 giả để xem xe ảo chạy/rẽ.
Mọi ca chạy ở chế độ này cho kết quả `SIM_ONLY`, log có hậu tố `_FAKE`.

![monitor](docs/images/monitor_fake_mode.png)

## 4. Cấu hình (`config/config.toml`)

- `[usb]` `port` (`auto` = tự dò cổng ESP32-S3, mặc định; hoặc cố định như `COM5`), `baud`, `loss_timeout_ms`. Tìm cổng: `python tools\list_ports.py`.
- `[websocket]` `url` (`ws://192.168.4.1:81`). Laptop phải nối Wi-Fi `ADAS_Car` **và** USB cùng lúc.
- `[servo]` `left/center/right = 50/90/130`, `servo_high_turns`, `steer_direction_verified`.
- `[vehicle]` chiều dài cơ sở, `max_wheel_deg`. `[speed_table]` PWM→m/s ảo. **Toàn bộ là giả định chưa hiệu chỉnh.**
- `[timeouts]` giữ đúng firmware (300/400/600/200 ms). Đổi ⇒ cảnh báo trên giao diện. Không tăng để ca đạt.
- `[dynamics]` tốc độ quay bánh lái; `[latency] danger_gap_m` ngưỡng mốc T0. Các tham số tốc độ nằm đầu `adas3d/vehicle.py` (giả định, chưa hiệu chỉnh). `usb.stale_warn_ms` ngưỡng cảnh báo dữ liệu ESP cũ.
- `[markings]` bề rộng, độ sáng, kiểu vạch (đứt/liền) của vạch làn và vạch mép đường trong cảnh 3D.
- `[camera]` kích thước 1280×720, vị trí/độ cao/góc nhìn/FOV (chỉnh sống trong tab Camera), `fullscreen`, `origin`.
- `[monitor]` `layout = auto|right|below|manual`.

**Luồng REAL (rev54, 06/12/2026):** Pi chỉ xử lý hình OV5647 và gửi `ASSIST,phase,angle` xuống ESP32 qua UART. Laptop luôn đọc telemetry ESP32 qua USB (mặc định tự dò COM, ví dụ COM7). Hai cách lái, chọn trong ô "REAL: cách lái" (mặc định **điện thoại**):
- **Lái bằng điện thoại** — `run_real.cmd COM7`. App chỉ đọc USB và dựng cảnh: **không mở WebSocket, không gửi KEEP/STOP/lệnh lái** khi mở, mất focus, đóng app hay bấm Bắt đầu/Reset (rev54 có thể dừng xe khi một WebSocket ngắt). Muốn dừng xe: nút STOP trên điện thoại.
- **Lái bằng laptop** — `run_real.cmd COM7 laptop` (hoặc chọn trong giao diện), rồi bấm **Kết nối ESP32** (`ws://192.168.4.1:81/`, đổi bằng `[websocket] url` hoặc đối số thứ 3 / `--ws`). Lệnh đúng như trang điện thoại: giữ ga = `SPEED,n` + `DRIVE,F` + `KEEP` mỗi 200 ms; nhả = `DRIVE,S` ngay; bật/tắt Hỗ trợ bám làn = `MODE,AUTO` / `MODE,MANUAL` (không bao giờ kèm Tiến); mũi tên = `STEER,<góc>` tăng dần 90°/s, thả = `STEER,0`; STOP = `STOP`. Mất focus/mất kết nối/đóng app/rời chế độ: nhả ga và (nếu còn kết nối) `DRIVE,S`+`STOP` trước khi đóng; kết nối lại bắt đầu ga 0, phải nhả rồi nhấn lại. Phím: W/↑, A/←, D/→, Space/Esc.
- Chọn ca / Reset cảnh / Bắt đầu chỉ dựng cảnh, **không** tự cấp ga. Bước tự động của ca bị chặn trong REAL (log `cmd_blocked`).
- `run_fake.cmd`: FAKE, mọi thao tác chỉ tác động xe ảo, không mở kết nối phần cứng. Kịch bản tự động của ca mặc định TẮT (`--fake-scripted` để bật, chỉ FAKE).
- `run_mock.cmd`: đường REAL với ESP32 giả (WebSocket localhost + telemetry mô phỏng, không phần cứng, kết quả SIM_ONLY) để thử giao diện trên Windows.

## 5. Firmware: dùng V4 (đã có sẵn USB JSON)

Mục tiêu là **ADAS_DEMO_V4** (`demoFirmware=4`): xuất JSON sạch ~10 Hz qua USB CDC, tự đánh hết lái khi né, không còn đảo chiều lái.
Bản sao tài liệu V4: `firmware/v4_reference/`. Đã biên dịch lại tại đây cho `esp32s3:USBMode=default,CDCOnBoot=cdc`
(1 079 536 byte, khớp `VALIDATION.json` của V4). **Chưa nạp, chưa thử trên mạch.**
Ứng dụng chuẩn hóa tên trường V4 (`bootId→boot`, `pwmApplied` 0..255 → `pwmPct`, `leftOutput/rightOutput→ledL/ledR`); V4 **không có** `assistCount`, nên mốc "ASSIST cuối" lấy từ sự giảm của `assistAgeMs`.
Dùng cổng USB **native** (CDC) và đóng Serial Monitor khi chạy ứng dụng. Kiểm tra: `python tools\usb_dump.py COM7`.
`firmware/apply_usb_telemetry_patch.py` chỉ còn dùng cho firmware V2 cũ (tên trường khác). Xem `docs/PROTOCOL_AND_FINDINGS.md`.

## 6. Quy trình kiểm thử theo thứ tự (mục 15 yêu cầu)

Xe luôn **kê bánh khỏi mặt đất**, dây USB nối laptop, laptop nối Wi-Fi `ADAS_Car`. Chi tiết từng bước: `docs/TEST_PROCEDURE.md`.

1. `run_fake.cmd`: xem cảnh, camera, bố cục.
2. Nạp bản vá USB → `tools\usb_dump.py` → mở `run_real.cmd`, đối chiếu motor/servo/đèn với bảng ESP32 trên giám sát.
3. Ca **T_LR** (chiều rẽ) → xác nhận bằng mắt → đặt `steer_direction_verified = true`.
4. Ghép camera: đặt OV5647 trước màn hình, chỉnh camera ảo cho khớp; chạy Pi V2 (`demo_runner.py` với camera thật).
5. Kiểm tra nhận diện: thử chương trình Pi ở chế độ chỉ quan sát, xem Tiny 320 có thấy xe/vùng đường trong cảnh 3D không (nếu không, chỉnh cảnh, xem mục 8).
6. Chạy trước: **M0, M1, M2, M6, A1, A5, A8, A9, A6, M8, M8B, M9, M7, A7**.
7. Sau đó: **A2, A3, A4, M3, M4, M5, R1, R2**.
7a. Giữ làn: **L1, L2R, L2L, L3R, L3L, L4** (lệch tâm/hướng so với làn, hội tụ, lệch lái hệ thống).
7b. Kế hoạch đường cùng chiều có đo lường (đường trống → giảm tốc/dừng → né một bên → giữ làn mới → xe cắt vào; mất hình ảnh): **E1, D1, A2/A3, A4, X1, V1, V2**; vật cản tùy chỉnh `--front-ahead/--front-speed/--block` (ca D_USER). Chi tiết, giới hạn bài thử và định nghĩa chỉ số: `docs/TEST_PLAN_SAME_DIRECTION.md`.
8. Xuất báo cáo (tab Kết quả hoặc `python tools\make_report.py`).

**Giữa hai ca có khóa STOP:** tắt/bật demo (Start đã gửi `DEMO,ON` ở đầu ca, nó mở khóa STOP phía ESP32) **và khởi động lại chương trình Pi** (Pi V2 tự khóa `stopped` tới khi khởi động lại).

## 7. Cấu trúc

```
config/config.toml        cấu hình
adas3d/protocol.py        parser JSON USB (chỉ nhận JSON đúng định dạng)
adas3d/usb_reader.py      luồng USB độc lập, chỉ đọc
adas3d/drive_control.py   Logic nhập lái (giữ ga, lái dốc dần, bám làn, STOP, mất tiêu điểm)
adas3d/esp_driver.py      Dịch thao tác lái → lệnh y như trang điện thoại (DRIVE/KEEP/STEER/MODE/STOP)
adas3d/ws_commander.py    WebSocket tới ESP32 (chỉ chế độ lái laptop): KEEP, danh sách lệnh cho phép, phiên/seq
adas3d/control_log.py     Log jsonl mọi lệnh gửi (thời gian, session id, seq)
adas3d/mock_esp.py        ESP32 GIẢ theo ngữ nghĩa sketch rev54 (chỉ để thử, không phải firmware)
adas3d/fake_telemetry.py  ESP32 giả (cờ FAKE)
adas3d/vehicle.py         ánh xạ ESP→chuyển động xe ảo (không tự lái)
adas3d/world.py           đường, vật cản, sự thật nền, va chạm (chỉ để chấm điểm)
adas3d/models3d.py        mô hình xe/đường procedural
adas3d/camera_view.py     cửa sổ Panda3D cho camera quay
adas3d/monitor.py         cửa sổ giám sát (Tk)
adas3d/scenario.py        T_LR, M0–M9, A1–A9, R1–R2, E1, D1, X1, V1–V2, D_USER
adas3d/metrics.py         bảng chỉ số mỗi lượt (chỉ dùng chấm điểm)
adas3d/runner.py          điều phối ca, an toàn, ghi log
adas3d/scoring.py         chấm điểm, PASS/FAIL/INCONCLUSIVE/INVALID/SIM_ONLY
adas3d/report.py          báo cáo Markdown/JSON
firmware/                 bản vá ESP32 (tách riêng)
pi_notes/                 ghi chú phía Pi (không cần sửa Pi để chạy vòng kín)
tests/ tools/ assets/ docs/
```
Log mỗi ca trong `logs\<giờ>_<ca>\`: `meta.json` (cấu hình, seed, cảnh), `telemetry.jsonl` (JSON ESP32 + thời gian nhận USB), `events.jsonl` (lệnh đã gửi, mốc), `trajectory.csv` (quỹ đạo, lệch tâm làn, gap, va chạm), `result.json`.

## 8. Giới hạn cần biết

- Phạm vi bài thử: đường 3 làn cùng chiều, chỉ vùng phía trước camera; không có xe từ phía sau, không có xe ngược chiều, không người đi bộ/vật thể tùy ý (bộ nhận diện chưa được kiểm chứng cho các đối tượng đó).
- Mô hình 3D là **procedural** (thân loft, kính, đèn, biển số, bánh), không phải ảnh quét. Không khẳng định tương thích TriLiteNet cho tới khi thử qua camera thật; nếu cần, thay mô hình có giấy phép rõ (`assets/LICENSES.md`).
- Khoảng cách trong cảnh là dữ liệu chấm điểm, không phải khoảng cách Pi đo. PWM→m/s, wheelbase, góc lái tối đa là giả định.
- Độ trễ đo trên đồng hồ laptop, lượng tử hóa USB ~100 ms; không trừ chéo thời gian ESP32 và Pi.
- Phân biệt lỗi *nhận diện* với lỗi *quyết định* cần log Pi (chưa đồng bộ đồng hồ); báo cáo chỉ gợi ý "nhận diện hoặc quyết định".
- V4 chưa được nạp/thử; hành vi V4 trong tài liệu lấy từ mã nguồn và README của V4, không phải từ mạch thật.
