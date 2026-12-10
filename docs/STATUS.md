# Trạng thái xác minh (ghi trung thực)

| Hạng mục | Trạng thái | Bằng chứng |
|---|---|---|
| Parser USB, bỏ dòng debug/rác | Đã kiểm thử | `tests/test_core.py` |
| Bộ đọc USB độc lập, không ghi | Đã kiểm thử bằng cổng giả | `test_interleaved_debug_and_gaps` |
| KEEP chỉ khi giữ tiến, tách luồng | Đã kiểm thử với máy chủ WebSocket cục bộ | `test_keep_only_while_held` |
| Xe ảo: drive=0, không tự về tâm, chiều rẽ theo cấu hình | Đã kiểm thử | `VehicleTest` |
| Va chạm / ra ngoài đường | Đã kiểm thử | `WorldTest` |
| Chấm điểm (stop, giữ dừng, PWM, nháy đèn, né, làn, trigger `last_assist`, INCONCLUSIVE khi thiếu trường) | Đã kiểm thử với vết tổng hợp | `ScoringTest` |
| Runner: mất USB / ESP reset ⇒ INVALID + STOP; giả ⇒ SIM_ONLY; collision | Đã kiểm thử | `tests/test_runner.py` |
| Dựng hình 3D + bố cục hai cửa sổ không che nhau | Đã chạy và chụp ảnh trên máy này (1920×1080) | `docs/images/` |
| Vòng lặp ứng dụng + log + báo cáo với telemetry giả | Đã chạy (`run_app.py --selftest 12`) | `logs/` |
| Firmware V4 (đích) | Biên dịch lại được (`esp32s3`, CDC, core 3.3.12); ứng dụng đọc đúng tên trường V4 (test với dòng mẫu theo mã V4) | arduino-cli; **chưa nạp, chưa thử trên mạch** |
| Bản vá V2 | Chỉ cho V2, biên dịch được | không còn là đường chính |
| Động học xe ảo (tăng/giảm tốc, phanh khi ESP dừng, quay lái hữu hạn); dùng `pwmApplied` không dùng PWM yêu cầu | Đã kiểm thử | `tests/test_extended.py` `DynamicsTest` |
| Đường cong nhẹ (lệch tâm/hướng so với làn đúng trên cong), xe cắt vào làn, khoảng cách thân xe nhỏ nhất | Đã kiểm thử + dựng hình offscreen | `CurveTest`, `CutInTest`, ảnh dựng |
| Mất hình ảnh do phần mềm (đóng băng/che đen), cảnh báo dữ liệu ESP cũ | Đã kiểm thử + chụp khung hình | `RunnerExtTest`, `CameraScene.set_vision` |
| Bảng chỉ số mỗi lượt + tiêu chí E1/D1/X1/V1/V2/A2/A3 mới | Đã kiểm thử với vết tổng hợp; chạy vòng lặp với telemetry giả | `MetricsTest`; **chưa** có số liệu từ phần cứng |
| Quán tính gần 0, dừng ≤ 0,2 s, chặn xuyên xe + sự kiện COLLISION, 4 mốc T0–T3 (`latency.json`) | Đã kiểm thử bằng bài thử đơn vị + chạy vòng lặp với telemetry giả | `DynamicsTest`, `LatencyMarksTest`; **chưa** so với xe thật |
| Hằng số tốc độ (`MAX_SPEED_MS`…), ngưỡng giữ làn/chuyển làn | **Chưa hiệu chuẩn** | giả định |
| REAL tương thích ESP32 rev54: chế độ điện thoại (0 lệnh mạng suốt vòng đời), chế độ laptop (DRIVE,F+KEEP / DRIVE,S / STEER / MODE,AUTO|MANUAL / STOP như trang điện thoại), bám làn ở ga 0 không phát DRIVE,F, mất focus/mất kết nối/đóng app/rời chế độ, reconnect không phát lại, Start/Reset không cấp ga, mất USB đóng băng xe ảo, FAKE không mở kết nối | Đã kiểm thử qua App thật với ESP32 giả (WebSocket localhost + telemetry giả) | `tests/test_control_flow.py` (29 test). **Chưa thử với ESP32/xe thật và chưa bấm thử GUI Windows bằng tay** |
| USB COM7 thật, WebSocket tới ESP32 thật | **Chưa thử** | |
| Chiều rẽ thực, hiệu chỉnh PWM→m/s, wheelbase | **Chưa hiệu chuẩn** | giá trị giả định |
| Camera OV5647 quay màn hình, Tiny 320 nhận diện cảnh 3D | **Chưa thử** | không khẳng định tương thích |
| Bất kỳ ca nào PASS bằng phần cứng | **Không có** | |

Lưu ý: với V4 né đã đánh hết lái nên A2/A3/M3 có thể đạt về lái, nhưng quỹ đạo còn phụ thuộc giả định xe ảo; R1/R2 dự kiến FAIL hoặc INCONCLUSIVE vì Pi V2 không có logic đó. Xem `PROTOCOL_AND_FINDINGS.md` mục 3.
