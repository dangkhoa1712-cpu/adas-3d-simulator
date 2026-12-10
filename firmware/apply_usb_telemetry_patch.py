"""Create a PATCHED COPY of adas_car_demo.ino that emits one-line JSON telemetry on USB Serial.

Never overwrites the input and never flashes anything. Output goes to firmware/out/.

Compatible base: ADAS_DEMO_V2 firmware (demoProtocol=2), file adas_car_demo.ino as read
2026-11-15 (SHA-256 is printed). Every anchor must match EXACTLY ONCE, otherwise the script
aborts: that means your firmware differs from the one this patch was written against.

Adds (usbProto=1) JSON fields ONLY on the USB line (WebSocket/UART replies are unchanged, so the
115200-baud Pi link does not get ~270 bytes longer and the main loop is not blocked longer):
  seq, ms, boot            packet counter, ESP32 millis(), random id per boot (detects reset)
  piAgeMs                  ms since ANY line from the Pi (heartbeat/GET_STATE count): "Pi connected"
  assistAgeMs, assistCount ms since / number of accepted ASSIST lines: "Pi sends commands".
                           NOT detection freshness: the Pi sends ASSIST,WAIT when its image is stale.
  manualAgeMs              ms since the last valid phone command (manual control path alive)
  pwmPct, pwmDuty          PWM percent / 0..255 duty actually applied (0 when drive==0)
  ledL, ledR               instantaneous GPIO21 / GPIO47 output levels
  stopReason               last reason motion was stopped (see STOP_REASONS)
  fw, usbProto             firmware tag and telemetry protocol version
Optional (--avoid-full-lock): ASSIST LEFT/RIGHT steer to the calibrated limit (wheel +-90) instead
of +-20 (spec section 7). Changes vehicle behaviour: off by default.

Usage:  python apply_usb_telemetry_patch.py path/to/adas_car_demo.ino [--avoid-full-lock]
"""
import argparse
import difflib
import hashlib
import sys
from pathlib import Path

STOP_REASONS = ["BOOT", "RELEASE", "MANUAL_TIMEOUT", "NO_ASSIST_YET", "ASSIST_TIMEOUT", "ADAS_STOP", "ADAS_WAIT",
                "STOP_CMD_WS", "STOP_CMD_PI", "WS_DISCONNECT", "MANUAL_FAILSAFE", "AUTO_FAILSAFE"]

# (name, anchor, replacement)  -- anchor must occur exactly once in the LF-normalised text
EDITS = [
    ("globals",
     "int brakePulses = 0;\n",
     """int brakePulses = 0;

// ---- USB telemetry (usbProto 1) : added by apply_usb_telemetry_patch.py ----
const char* FW_TAG = "V2-usbtele1";
uint32_t bootId = 0;
uint32_t usbSeq = 0;
unsigned long lastUsbTelemetry = 0;
const unsigned long USB_TELEMETRY_INTERVAL = 100;
unsigned long assistCount = 0;
bool ledLeftOut = false, ledRightOut = false;
String stopReason = "BOOT";
"""),
    ("led-outputs",
     "  digitalWrite(LED_LEFT_PIN, leftOutput ? HIGH : LOW);\n",
     "  ledLeftOut = leftOutput; ledRightOut = rightOutput;\n  digitalWrite(LED_LEFT_PIN, leftOutput ? HIGH : LOW);\n"),
    ("release-reason",
     "  brakePulses = 0; // releasing the button must not flash the rear lamps\n",
     "  brakePulses = 0; // releasing the button must not flash the rear lamps\n  stopReason = \"RELEASE\";\n"),
    ("manual-timeout-reason",
     "    releaseDrive();\n    return;\n  }\n  bool requested",
     "    releaseDrive();\n    stopReason = \"MANUAL_TIMEOUT\";\n    return;\n  }\n  bool requested"),
    ("no-assist-reason",
     "  if (!demoFresh) { stopCar();",
     "  if (!demoFresh) { if (driveDirection != 0) stopReason = \"NO_ASSIST_YET\"; stopCar();"),
    ("assist-timeout-reason",
     "    if (driveDirection != 0 || demoFresh) demoStopLatched = true;\n    demoStop(true);",
     "    if (driveDirection != 0 || demoFresh) demoStopLatched = true;\n    stopReason = \"ASSIST_TIMEOUT\";\n    demoStop(true);"),
    ("adas-stop-reason",
     "    if (demoPhase == \"STOP\" || driveDirection != 0) demoStopLatched = true;\n",
     "    if (demoPhase == \"STOP\" || driveDirection != 0) demoStopLatched = true;\n    stopReason = demoPhase == \"STOP\" ? \"ADAS_STOP\" : \"ADAS_WAIT\";\n"),
    ("assist-count",
     "demoPhase=phase; demoAngle=angle; demoLastFrame=millis(); demoFresh=true;",
     "demoPhase=phase; demoAngle=angle; demoLastFrame=millis(); demoFresh=true; assistCount++;"),
    ("stop-cmd-reason",
     "    brakeStop();\n    if (demoEnabled) demoStopLatched = true;\n",
     "    brakeStop();\n    stopReason = source == SOURCE_WEBSOCKET ? \"STOP_CMD_WS\" : \"STOP_CMD_PI\";\n    if (demoEnabled) demoStopLatched = true;\n"),
    ("ws-disconnect-reason",
     "      Serial.printf(\"WS DISCONNECT: %u\\n\", clientNumber);\n      if (controlMode == MODE_MANUAL) {\n",
     "      Serial.printf(\"WS DISCONNECT: %u\\n\", clientNumber);\n      if (controlMode == MODE_MANUAL) {\n        stopReason = \"WS_DISCONNECT\";\n"),
    ("manual-failsafe-reason",
     "    Serial.println(\"MANUAL FAILSAFE\");",
     "    stopReason = \"MANUAL_FAILSAFE\";\n    Serial.println(\"MANUAL FAILSAFE\");"),
    ("auto-failsafe-reason",
     "    Serial.println(\"AUTO FAILSAFE\");",
     "    stopReason = \"AUTO_FAILSAFE\";\n    Serial.println(\"AUTO FAILSAFE\");"),
    ("json-fields",
     "  json += \",\\\"adasSignal\\\":\" + String(adasSignal);\n",
     """  json += ",\\"adasSignal\\":" + String(adasSignal);
  if (usbExtras) {
  json += ",\\"usbProto\\":1,\\"fw\\":\\"" + String(FW_TAG) + "\\"";
  json += ",\\"seq\\":" + String(usbSeq) + ",\\"ms\\":" + String(millis()) + ",\\"boot\\":" + String(bootId);
  json += ",\\"piAgeMs\\":" + String(lastPiSeen == 0 ? -1L : (long)(millis() - lastPiSeen));
  json += ",\\"assistAgeMs\\":" + String(demoFresh ? (long)(millis() - demoLastFrame) : -1L);
  json += ",\\"assistCount\\":" + String(assistCount);
  json += ",\\"manualAgeMs\\":" + String((long)(millis() - lastManualCommand));
  json += ",\\"pwmPct\\":" + String(driveDirection == 0 ? 0 : speedPercent);
  json += ",\\"pwmDuty\\":" + String(driveDirection == 0 ? 0 : constrain(map(speedPercent, 0, 100, 0, 255), 0, 255));
  json += ",\\"ledL\\":" + String(ledLeftOut ? "true" : "false");
  json += ",\\"ledR\\":" + String(ledRightOut ? "true" : "false");
  json += ",\\"stopReason\\":\\"" + stopReason + "\\"";
  }
"""),
    ("json-signature",
     "String buildStateJson() {\n  String json = \"{\";",
     "String buildStateJsonEx(bool usbExtras) {\n  String json = \"{\";"),
    ("json-wrapper",
     "void sendStateToClient(uint8_t clientNumber) {",
     "// Original signature kept: WebSocket/UART replies stay as short as before (UART is 115200 baud).\nString buildStateJson() { return buildStateJsonEx(false); }\n\nvoid sendStateToClient(uint8_t clientNumber) {"),
    ("usb-emitter",
     "void handleRoot() {",
     """// One JSON line on USB Serial every USB_TELEMETRY_INTERVAL ms. Never blocks: if the TX buffer
// lacks room the line is skipped (the laptop sees a seq gap). Debug lines may interleave.
void updateUsbTelemetry() {
  unsigned long now = millis();
  if (now - lastUsbTelemetry < USB_TELEMETRY_INTERVAL) return;
  lastUsbTelemetry = now;
  usbSeq++;
  String payload = buildStateJsonEx(true);
  if (Serial.availableForWrite() >= (int)payload.length() + 2) Serial.println(payload);
}

void handleRoot() {"""),
    ("boot-id",
     "  Serial.begin(115200);\n  delay(300);\n",
     "  Serial.setTxBufferSize(1024);   // before begin(): USB lines must not block the control loop\n  Serial.begin(115200);\n  delay(300);\n  bootId = (uint32_t)esp_random() & 0x7FFFFFFF;\n"),
    ("loop-call",
     "  updateStateBroadcast();\n}",
     "  updateStateBroadcast();\n  updateUsbTelemetry();\n}"),
]

OPTIONAL = {
    "avoid-full-lock": (
        "  if (avoid) targetAngle = demoPhase == \"LEFT\" ? -20 : 20;",
        "  if (avoid) targetAngle = demoPhase == \"LEFT\" ? -90 : 90;   // full calibrated lock (spec 7); was +-20"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ino")
    ap.add_argument("--avoid-full-lock", action="store_true")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "out"))
    a = ap.parse_args()
    src = Path(a.ino)
    raw = src.read_bytes()
    crlf = b"\r\n" in raw
    text = raw.decode("utf-8").replace("\r\n", "\n")
    print("input sha256:", hashlib.sha256(raw).hexdigest(), "CRLF" if crlf else "LF")
    edits = list(EDITS)
    if a.avoid_full_lock:
        edits.append(("avoid-full-lock", *OPTIONAL["avoid-full-lock"]))
    out = text
    for name, anchor, repl in edits:
        n = out.count(anchor)
        if n != 1:
            sys.exit(f"ABORT: anchor '{name}' matched {n} times (expected 1). Firmware differs from the base this patch targets.")
        out = out.replace(anchor, repl)
    if out.count("{") != out.count("}") or out.count("(") != out.count(")"):
        sys.exit("ABORT: unbalanced braces/parentheses after patch (this is a sanity check only, not a compile).")
    od = Path(a.out) / ("adas_car_demo_usbtele" + ("_fulllock" if a.avoid_full_lock else ""))
    od.mkdir(parents=True, exist_ok=True)
    dst = od / (od.name + ".ino")        # Arduino requires folder name == sketch name
    data = out.replace("\n", "\r\n") if crlf else out
    dst.write_bytes(data.encode("utf-8"))
    diff = "".join(difflib.unified_diff(text.splitlines(True), out.splitlines(True), "adas_car_demo.ino", dst.name))
    (od / "changes.diff").write_text(diff, encoding="utf-8")
    print("wrote", dst, "sha256:", hashlib.sha256(data.encode('utf-8')).hexdigest())
    print("wrote", od / "changes.diff", f"({diff.count(chr(10))} lines)")
    print("NOT compiled and NOT flashed. Compile in Arduino IDE (ESP32 core 3.x, ESP32Servo, WebSockets), "
          "wheels off the ground / motor supply disconnected while flashing.")


if __name__ == "__main__":
    main()
