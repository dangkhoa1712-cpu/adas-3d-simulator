"""List serial ports to find the ESP32-S3 COM port."""
from serial.tools import list_ports

for p in list_ports.comports():
    print(f"{p.device:8} {p.description}  [{p.hwid}]")
