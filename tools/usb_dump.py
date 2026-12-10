"""RECEIVE-ONLY check of the ESP32 USB output (no command is ever written).

  python tools/usb_dump.py COM5 [seconds]

Prints a summary: how many lines were valid telemetry, which fields exist, whether the
firmware has the USB patch (usbProto), packet rate and sequence gaps.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import serial  # noqa: E402

from adas3d.protocol import CORE_FIELDS, EXT_FIELDS, parse_usb_line  # noqa: E402


def main():
    port = sys.argv[1]
    secs = float(sys.argv[2]) if len(sys.argv) > 2 else 8.0
    ser = serial.Serial(port, 115200, timeout=0.1)
    buf, t0 = b"", time.monotonic()
    ok = bad = 0
    keys, last, gaps, shown = set(), None, 0, 0
    debug = []
    while time.monotonic() - t0 < secs:
        buf += ser.read(512)
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            d = parse_usb_line(line)
            if d is None:
                bad += 1
                if line.strip() and len(debug) < 5:
                    debug.append(line.strip()[:80])
                continue
            ok += 1
            keys |= set(d)
            s = d.get("seq")
            if isinstance(s, int):
                if last is not None and s > last + 1:
                    gaps += s - last - 1
                last = s
            if shown < 2:
                print(json.dumps(d)[:400])
                shown += 1
    ser.close()
    print(f"\nvalid telemetry lines: {ok}  ({ok / secs:.1f}/s)   other lines: {bad}   seq gaps: {gaps}")
    print("missing core fields :", [k for k in CORE_FIELDS if k not in keys] or "none")
    print("missing USB-patch fields:", [k for k in EXT_FIELDS if k not in keys] or "none")
    if debug:
        print("sample non-telemetry lines:", debug)
    if ok == 0:
        print("NO telemetry. Original firmware prints only debug text on USB: apply firmware/apply_usb_telemetry_patch.py")


if __name__ == "__main__":
    main()
