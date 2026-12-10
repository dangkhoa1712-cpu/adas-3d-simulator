# Phía Pi

**Không cần sửa chương trình Pi để chạy vòng kín**: Pi chỉ cần thấy cảnh qua camera và chạy `demo_runner.py --source picamera --uart ... --bench-motors`
như hiện nay. JSON `GET_STATE` trên UART không đổi (bản vá chỉ thêm trường vào dòng USB), nên kiểm tra `demoProtocol == 2`
của `demo_runner.py` vẫn đúng.

## Log nhận diện (tùy chọn, để tách lỗi nhận diện và lỗi quyết định)
`demo_runner.py` đã in mỗi 0,5 s `phase=... reason=... age=...`. Để so sánh với log laptop, chạy:

    python demo_runner.py ... 2>&1 | python -c "import sys,time,json; [print(json.dumps({'pi_mono':time.monotonic(),'line':l.rstrip()}),flush=True) for l in sys.stdin]" > pi_log.jsonl

Đồng hồ Pi và laptop **chưa đồng bộ**; không trừ chéo. Chỉ dùng log này để xem trình tự (Pi thấy gì, ra lệnh gì) khi một ca FAIL.
Đây là gợi ý, chưa chạy thử trên Pi.

## Việc phải nhớ giữa các ca
- `Planner.stopped` khóa tới khi khởi động lại chương trình Pi.
- Pi gửi `ASSIST,WAIT` khi ảnh quá hạn (>0,3 s) hoặc không có trạng thái ESP32 trong 0,5 s.
- Không chạy `pi_uart_adas.py` cũ cùng lúc.
