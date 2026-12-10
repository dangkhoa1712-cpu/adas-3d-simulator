"""USB telemetry reader. Runs in its own thread, independent of the render loop.

RECEIVE ONLY: this module never writes to the serial port.
"""
from __future__ import annotations

import collections
import threading
from typing import Callable

from . import clock
from .protocol import LinkStats, Telemetry, parse_usb_line


ESP32S3_VID = 0x303A       # Espressif native USB (CDC)
AUTO = ("", "auto", "AUTO")


def pick_port(ports=None) -> str | None:
    """Choose a serial port automatically: Espressif native USB first, else any USB serial adapter,
    else the first port. `ports` = iterable of objects with .device/.vid/.description (default: pyserial scan)."""
    if ports is None:
        from serial.tools import list_ports
        ports = list_ports.comports()
    ports = [p for p in ports if "bluetooth" not in (p.description or "").lower()]
    if not ports:
        return None
    for p in ports:
        if getattr(p, "vid", None) == ESP32S3_VID:
            return p.device
    for p in ports:
        if getattr(p, "vid", None) is not None:
            return p.device
    return sorted(p.device for p in ports)[0]


class UsbReader:
    def __init__(self, port: str, baud: int, opener: Callable | None = None,
                 on_frame: Callable[[Telemetry], None] | None = None):
        self.port, self.baud = port, baud
        self.resolved_port = None if port in AUTO else port
        self._opener = opener
        self._on_frame = on_frame
        self._lock = threading.Lock()
        self._latest: Telemetry | None = None
        self._history: collections.deque = collections.deque(maxlen=2000)
        self.stats = LinkStats()
        self.status = "closed"          # closed | open | error: <msg>
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._n = 0
        self.fake = False

    # ---- lifecycle -------------------------------------------------
    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="usb-reader", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.5)
        self.status = "closed"

    # ---- access ----------------------------------------------------
    def latest(self) -> Telemetry | None:
        with self._lock:
            return self._latest

    def age_ms(self) -> float | None:
        t = self.latest()
        return None if t is None else (clock.now() - t.t_rx) * 1000.0

    # ---- internals -------------------------------------------------
    def _open(self):
        if self._opener:
            return self._opener()
        import serial  # local import so tests run without hardware
        if self.port in AUTO:                       # re-scan on every attempt: the COM number may change
            found = pick_port()
            if found is None:
                raise OSError("không thấy cổng COM nào (cắm cáp USB native của ESP32-S3)")
            self.resolved_port = found
        else:
            self.resolved_port = self.port
        # Read timeout only; nothing is ever written to this port.
        return serial.Serial(self.resolved_port, self.baud, timeout=0.05)

    def _run(self):
        buf = b""
        ser = None
        while not self._stop.is_set():
            if ser is None:
                try:
                    ser = self._open()
                    self.status = "open"       # resolved_port tells which COM was used
                except Exception as exc:  # noqa: BLE001 - report, retry
                    self.status = f"error: {exc}"
                    self._stop.wait(1.0)
                    continue
            try:
                chunk = ser.read(512)
            except Exception as exc:  # noqa: BLE001
                self.status = f"error: {exc}"
                try:
                    ser.close()
                except Exception:  # noqa: BLE001
                    pass
                ser = None
                buf = b""
                self._stop.wait(0.5)
                continue
            if not chunk:
                if getattr(ser, "eof", False):
                    break
                continue
            buf += chunk
            if len(buf) > 8192:          # garbage without newline
                buf = buf[-1024:]
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                self._handle(line)
        try:
            if ser:
                ser.close()
        except Exception:  # noqa: BLE001
            pass

    def _handle(self, line: bytes):
        self.stats.lines += 1
        d = parse_usb_line(line)
        if d is None:
            self.stats.rejected += 1
            return
        t = Telemetry(d=d, t_rx=clock.now(), fake=self.fake)
        self._n += 1
        t.n = self._n
        seq, boot = d.get("seq"), d.get("boot")
        if boot is not None:
            if self.stats.boot is not None and boot != self.stats.boot:
                self.stats.boot_changes += 1
                self.stats.last_seq = None
            self.stats.boot = boot
        if isinstance(seq, int):
            ls = self.stats.last_seq
            if ls is not None and seq > ls + 1:
                self.stats.seq_gaps += seq - ls - 1
            self.stats.last_seq = seq
        self.stats.accepted += 1
        with self._lock:
            self._latest = t
            self._history.append(t)
        if self._on_frame:
            self._on_frame(t)
