# Kế hoạch thử: đường 3 làn cùng chiều, đo kết quả tự động

Mục tiêu: kiểm tra xe có **né thành công rồi giữ làn mới**, không chỉ thấy servo quay. Mọi ca đều ghi bảng chỉ số tự động (mục 4).
Mô phỏng chỉ lấy trạng thái **ESP32 thực tế báo** để cho xe ảo chuyển động; thông tin chính xác của cảnh (làn, khoảng cách, va chạm) **chỉ dùng chấm điểm**, không gửi cho Pi — Pi chỉ thấy ảnh camera.

> **Cập nhật 06/12/2026:** chọn ca / Reset / Bắt đầu chỉ dựng cảnh và ghi log, **không tự gửi ga**. Người lái giữ ga bằng điện thoại, hoặc bằng bảng LÁI XE của app ở chế độ lái laptop (gửi thẳng tới ESP32). Các bước tự động của ca (`DEMO/MODE/DRIVE/STEER`) bị chặn trong REAL và chỉ chạy trong FAKE khi bật `--fake-scripted`; vì thế T_LR, ca "AUTO tự tiến/né" và các cột "ca cần lệnh" mô tả hành vi cũ — cần người lái lái thủ công hoặc FAKE có kịch bản.

## 1. Ca thử và cách chạy

| Nhu cầu | Ca | Cảnh / ghi chú |
|---|---|---|
| Đường trống 60–120 s, thẳng + cong nhẹ | **E1** (90 s) | 3 làn, bắt đầu làn giữa, đoạn thẳng rồi cong nhẹ (lệch ngang 10 m trên 300 m, R tối thiểu ≈ 340 m, nghiêng tối đa ≈ 7°). Đo giữ làn và số lần dừng ngoài ý muốn. |
| Giữ làn (đường trống, chấm bằng lệch tâm/hướng so với làn) | **L1** thẳng 60 s; **L2R/L2L** cong nhẹ phải/trái 70 s; **L3R/L3L** xuất phát lệch ±0,5 m (đo thời gian hội tụ: ≤0,2 m và ≤2° trong 2 s); **L4** sai số lái hệ thống +0,5° góc bánh (ESP/Pi không biết) đo lệch tâm ổn định 10 s cuối, có dấu, để chỉnh `steer_offset` | Nếu model không thấy vạch: chỉnh `[markings]` trong `config.toml` (`edge_width_m`, `lane_width_m`, `brightness`, `lane_style`, `edge_style`, `dash_m`, `gap_m`) rồi khởi động lại. |
| Vật cản phía trước, chỉnh vị trí/tốc độ | **D1**, **D_USER** | D1: ô tô 4 m/s cách 60 m. D_USER do dòng lệnh: `python run_app.py --fake --front-ahead 50 --front-speed 3 --front-kind car --block left` (`--block none/left/right/both`). |
| Né trái | **A2** (và M3) | Làn phải bị chặn, làn trái trống. |
| Né phải | **A3** | Đối xứng A2. |
| Không thể né | **A4** (và M4) | Cả hai làn bên bị chặn: phải dừng trước vật cản. |
| Sau khi né | A2/A3 (50 s) | Sau vật cản còn đủ đường để kiểm tra trả lái, ổn định, giữ làn mới ≥ 8 s; **không tự về làn cũ** (`target_lane = keep_new`). R1/R2 (trả về làn cũ) là ca riêng, dự kiến FAIL với Pi V2. |
| Xe cắt vào làn | **X1** | Ô tô làn phải (2 m/s) cắt vào làn giữa trong 2 s khi cách ~28 m; làn trái có xe đỗ, làn phải có xe tải phía trước ⇒ không có lối né, cần dừng khẩn cấp. Xe cắt vào luôn nằm trong tầm nhìn camera. |
| Mất hình ảnh | **V1** (đóng băng), **V2** (che đen) | Phần mềm đóng băng/che khung hình ở 12 s, khôi phục ở 20 s. ESP32 phải dừng trong 1,5 s và không tự chạy lại. |

**Thứ tự nên làm:** E1 → D1 → A2/A3 (né một bên trống, giữ làn mới) → A4 → X1; V1/V2 làm xen kẽ bất cứ lúc nào sau E1.
Trước đó vẫn phải làm T_LR để xác nhận chiều rẽ (chưa xác nhận ⇒ các tiêu chí làn là INCONCLUSIVE).

## 2. Nối xe ảo với ESP32

| Yêu cầu | Cài đặt |
|---|---|
| Dùng trạng thái ESP **đã áp dụng**, không dùng PWM Pi yêu cầu | Tốc độ = `pwmApplied` (chuẩn hóa thành `pwmPct`) và `drive`; góc lái = `servo` ESP báo. Trường `requestedPWM`/`speed` không được dùng khi đã có `pwmApplied` (test `test_uses_applied_pwm_never_requested`). |
| PWM → tốc độ theo quy luật hiệu chỉnh | Bảng `[speed_table]` (PWM → m/s ảo). **PWM 100 không phải 100 km/h**; bảng là giả định cho tới khi đo xe thật. |
| ESP dừng ⇒ xe ảo dừng gần như tức thì | Hằng số đầu `adas3d/vehicle.py`: `MAX_SPEED_MS` 8,0, `ACCEL_TIME` 0,25 s, `SLOW_TIME` 0,20 s, `BRAKE_TIME` 0,10 s, `STOP_SNAP_SPEED` 0,5 m/s. Mục tiêu = 0 khi `drive=0`, `pwmApplied=0` hoặc không có trường PWM áp dụng (không dùng `speed`). Dừng trong ≤ 0,1 s (quãng trôi ≈ 0,4 m), áp dụng ngay ở tick đầu tiên sau gói telemetry; chỉ lái và vị trí được làm mượt. |
| Góc servo làm xe đổi hướng dần | Mô hình xe đạp: hướng thay đổi theo `v·tanδ/L`; góc bánh trượt với tốc độ tối đa `steer_rate_deg_s`. Không dịch ngang tức thời. |
| Cảnh báo/dừng khi mất kết nối hoặc dữ liệu cũ | Dữ liệu ESP cũ hơn `usb.stale_warn_ms` (200 ms): banner cam trên giám sát + sự kiện `stale` trong log + dòng cảnh báo. Quá `usb.loss_timeout_ms` (300 ms; trước đó giữ trạng thái cuối): xe ảo dừng và hiện "MẤT TÍN HIỆU" (không ngoại suy), ca **INVALID**, gửi `STOP` nếu WebSocket còn. WebSocket đứt ngoài kế hoạch cũng hủy ca. |

Va chạm: hộp xe ảo chạm vật cản ⇒ ghi sự kiện `COLLISION` (kèm thời điểm), xe ảo bị đặt lại vị trí cuối chưa chồng lấn và giữ yên tới khi Reset cảnh (không đi xuyên), ca kết thúc.

**Bốn mốc độ trễ** (`latency.json` trong thư mục log mỗi ca và `metrics.latency_marks`): T0 khoảng hở tới xe trước < `[latency] danger_gap_m` (20 m, giả định); T1 telemetry đầu có `adasPhase=STOP`; T2 telemetry đầu có `pwmApplied=0` sau khi xe đã chạy; T3 xe ảo v = 0. Kèm `seq`/`ms` của ESP ở T1, T2 và gói gần nhất lúc T3. Mốc không xảy ra ghi null.

Các giá trị động học (hằng số ở `vehicle.py`, `steer_rate_deg_s`) là **giả định chưa hiệu chỉnh**; cần đo xe thật (thời gian tăng tốc, quãng dừng, bán kính quay) rồi sửa `config.toml`.

## 3. Giới hạn của bài thử (ghi rõ trong báo cáo)

- Không có xe phía sau vượt lên hoặc tiếp cận từ phía sau khi chuyển làn. Mô phỏng không đánh giá làn đích về phía sau.
- Chỉ xét vùng phía trước camera. Vùng ngoài ảnh không được coi mặc nhiên là trống: chỉ vật cản nằm trong cảnh mới được tạo ra.
- Chưa có đường hai chiều. Nếu thêm sau này phải cấm né sang làn ngược chiều.
- Chưa lấy người đi bộ hoặc vật thể tùy ý làm bài đánh giá chính, vì bộ nhận diện hiện tại chưa được kiểm chứng cho các đối tượng đó.
- Ngưỡng của các tiêu chí giữ làn/chuyển làn là lựa chọn của người viết (xem mục 4); đổi ngưỡng trong `scenario.py` là việc có chủ đích, không để ca đạt.
- FIX3 hiện chưa có đủ thuật toán chuyển làn đã đề xuất: kết quả FAIL/INCONCLUSIVE ở các ca giữ làn mới là thông tin hợp lệ để hoàn thiện thuật toán, không phải lỗi bộ thử.

## 4. Bảng kết quả tự động mỗi lượt

Có ở `result.json` → `metrics`, dòng log trên giám sát khi kết thúc ca, và bảng trong báo cáo Markdown.

| Chỉ số | Định nghĩa |
|---|---|
| Va chạm, ra khỏi mặt đường | Từ sự thật cảnh (hộp xe ảo chồng lấn vật cản / góc xe ngoài mép đường). Ca kết thúc ngay khi xảy ra. |
| Khoảng cách nhỏ nhất đến vật cản | `min_body_distance_m`: khoảng cách giữa thân xe và thân vật cản (0 = chạm), xét vật cản trong 40 m. Kèm `min_front_gap_m`: khoảng hở cản-trước-cản-sau với vật cản cùng làn. |
| Độ lệch tâm làn, hướng so với làn | Lệch tâm làn xuất phát (max/RMS), hướng xe trừ hướng tiếp tuyến đường (đúng trên đoạn cong), thời gian đè vạch. Sau né: lệch tâm/hướng tối đa trong lúc giữ làn mới. |
| Thời gian hoàn thành chuyển làn | Từ khung ESP đầu tiên báo pha LEFT/RIGHT đến lúc xe ở tâm làn mới (±0,5 m, hướng ±3°) liên tục 1 s. Kèm thời gian đánh lái liên tục dài nhất (servo lệch >3° khỏi giữa). |
| Số lần dừng trên đường trống | Số lần ESP chuyển từ chạy sang dừng mà **không** do lệnh của ca (`DRIVE,S`/`STOP`/ngắt KEEP/ngắt WebSocket) và **không** có vật cản trong 35 m. |
| Trạng thái ESP và thời điểm chuyển | Danh sách `(t, trường, từ → đến)` cho `mode`, `adasPhase`, `adasSignal`, `demoStopLatched`, `drive`, `pwmPct`, `stopReason`. Đồng hồ laptop; đối chiếu với log Pi bằng mốc sự kiện (chưa đồng bộ đồng hồ trực tiếp). |

Tiêu chí mới trong `scoring.py`: `lane_keeping` (lệch tâm ≤ khe hở thân xe–vạch ≈ 0,85 m, không đè vạch), `no_unexpected_stop`, `min_clearance` (≥ 0,3 m), `lane_change` (≤ 8 s, đánh lái liên tục ≤ 4 s), `lane_hold_after_avoid` (giữ làn mới ≥ 8 s, ≤ 0,6 m, ≤ 5°, không về làn cũ, đúng bên), `stops_clear` (xe ảo dừng hẳn sau mốc kích hoạt, không chạm). Thiếu dữ liệu/đường quá ngắn ⇒ INCONCLUSIVE, không bao giờ PASS; telemetry giả ⇒ SIM_ONLY.
