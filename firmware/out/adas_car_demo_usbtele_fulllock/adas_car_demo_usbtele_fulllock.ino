// =====================================================
// ADAS CAR - ESP32-S3 (bản đầy đủ)
// =====================================================

#include <WiFi.h>
#include <WebServer.h>
#include <WebSocketsServer.h>
#include <ESP32Servo.h>
#include <Preferences.h>
#include <ESP_I2S.h>
#include <math.h>

// =====================================================
// PINS
// =====================================================

// L298N - motor trái (RL) và phải (RR)
const int ENA_PIN = 14;
const int IN1_PIN = 8;
const int IN2_PIN = 9;

const int ENB_PIN = 15;
const int IN3_PIN = 10;
const int IN4_PIN = 11;

// Motor phải gắn ngược cơ khí -> đảo cực tính trong phần mềm
const bool LEFT_MOTOR_REVERSED  = false;
const bool RIGHT_MOTOR_REVERSED = true;

const int SERVO_PIN = 16;
// Cơ cấu lái đang đảo chiều: true = vô lăng phải -> bánh phải
const bool STEERING_REVERSED = true;

const int LED_LEFT_PIN  = 21;
const int LED_RIGHT_PIN = 47;

const int PI_RX_PIN = 17;
const int PI_TX_PIN = 18;

const int AUDIO_BCLK_PIN = 4;
const int AUDIO_LRC_PIN  = 5;
const int AUDIO_DIN_PIN  = 6;

// =====================================================
// NETWORK
// =====================================================

const char* AP_SSID     = "ADAS_Car";
const char* AP_PASSWORD = "12345678";

WebServer        httpServer(80);
WebSocketsServer webSocket(81);
Preferences      prefs;

// =====================================================
// TIMING
// =====================================================

const unsigned long MANUAL_TIMEOUT    = 600;   // ms không có lệnh tay -> dừng
const unsigned long AUTO_TIMEOUT      = 800;   // ms không có lệnh Pi -> dừng
const unsigned long PI_ONLINE_TIMEOUT = 1500;
const unsigned long SERVO_STEP_MS     = 10;
const unsigned long BLINK_INTERVAL    = 400;
const unsigned long STATE_INTERVAL    = 100;
const unsigned long VOLUME_SAVE_DELAY = 1000;  // lưu flash sau khi kéo xong

// =====================================================
// TYPES
// =====================================================

enum ControlMode   { MODE_MANUAL, MODE_AUTO };
enum CommandSource { SOURCE_WEBSOCKET, SOURCE_RASPBERRY };

struct Wheel {
  int pwmPin;
  int inA;
  int inB;
  int polarity;   // +1 bình thường, -1 đảo cơ khí
};

Wheel leftWheel  = {ENA_PIN, IN1_PIN, IN2_PIN, LEFT_MOTOR_REVERSED  ? -1 : 1};
Wheel rightWheel = {ENB_PIN, IN3_PIN, IN4_PIN, RIGHT_MOTOR_REVERSED ? -1 : 1};

// =====================================================
// STATE
// =====================================================

ControlMode controlMode = MODE_MANUAL;

int speedPercent         = 100;
int driveDirection       = 0;    // -1 lùi, 0 dừng, +1 tiến
int lastAppliedDirection = 0;

int wheelAngle   = 0;           // -90 trái .. +90 phải (UI)
Servo steeringServo;
int servoLeft    = 60;
int servoCenter  = 90;
int servoRight   = 120;
int servoCurrent = 90;
int servoTarget  = 90;
unsigned long lastServoStep = 0;

bool rearLightOn   = false;
bool leftSignalOn  = false;
bool rightSignalOn = false;
bool hazardOn      = false;
bool blinkState    = false;
unsigned long lastBlink = 0;

bool seatbeltWarningOn = false;
int  audioVolume       = 70;
bool volumeDirty       = false;
unsigned long lastVolumeChange = 0;

unsigned long lastManualCommand = 0;
unsigned long lastAutoCommand   = 0;
unsigned long lastPiSeen        = 0;

bool stateDirty          = true;
unsigned long lastStateBroadcast = 0;
bool previousPiOnline    = false;

I2SClass audioI2S;
bool audioReady = false;

// Audio: chu kỳ 2 tiếng bíp (900 Hz, 1100 Hz) rồi nghỉ
const uint32_t AUDIO_SAMPLE_RATE = 16000;
const int AUDIO_CHUNK_SAMPLES    = 64;
int16_t audioBuffer[AUDIO_CHUNK_SAMPLES];
const uint32_t BEEP1_SAMPLES = AUDIO_SAMPLE_RATE * 180UL / 1000UL;
const uint32_t GAP1_SAMPLES  = AUDIO_SAMPLE_RATE * 120UL / 1000UL;
const uint32_t BEEP2_SAMPLES = AUDIO_SAMPLE_RATE * 180UL / 1000UL;
const uint32_t GAP2_SAMPLES  = AUDIO_SAMPLE_RATE * 850UL / 1000UL;
const uint32_t AUDIO_CYCLE_SAMPLES = BEEP1_SAMPLES + GAP1_SAMPLES + BEEP2_SAMPLES + GAP2_SAMPLES;
uint32_t audioCyclePosition = 0;
const float TWO_PI_F = 6.28318530718f;

String raspberryBuffer = "";
// Demo ADAS is opt-in on the phone; never persisted across reboot.
bool demoEnabled = false, demoStopLatched = false, demoFresh = false;
unsigned long demoLastFrame = 0;
const unsigned long DEMO_TIMEOUT = 400;
String demoPhase = "WAIT";
int demoAngle = 0, manualIntent = 0, manualAngle = 0, manualSpeed = 100;
int adasSignal = 0;
bool adasHazard = false;
bool stopLampSeen = false;
bool brakeSolid = false;
unsigned long brakeStarted = 0, brakePulseStarted = 0;
int brakePulses = 0;

// ---- USB telemetry (usbProto 1) : added by apply_usb_telemetry_patch.py ----
const char* FW_TAG = "V2-usbtele1";
uint32_t bootId = 0;
uint32_t usbSeq = 0;
unsigned long lastUsbTelemetry = 0;
const unsigned long USB_TELEMETRY_INTERVAL = 100;
unsigned long assistCount = 0;
bool ledLeftOut = false, ledRightOut = false;
String stopReason = "BOOT";


// =====================================================
// HELPERS
// =====================================================

// Lấy token thứ wantedIndex trong chuỗi phân tách bởi dấu phẩy
String tokenAt(const String& text, int wantedIndex) {
  int start = 0;
  for (int index = 0; index <= wantedIndex; index++) {
    int comma = text.indexOf(',', start);
    if (index == wantedIndex) {
      return (comma == -1) ? text.substring(start) : text.substring(start, comma);
    }
    if (comma == -1) return "";
    start = comma + 1;
  }
  return "";
}

void markStateDirty() {
  stateDirty = true;
}

// =====================================================
// MOTOR
// =====================================================

// dir > 0: tiến (inA HIGH, inB LOW)
// dir < 0: lùi  (inA LOW,  inB HIGH)
// dir = 0: dừng (cả hai LOW)
void setWheelDirection(const Wheel& w, int dir) {
  int d = dir * w.polarity;
  digitalWrite(w.inA, d > 0 ? HIGH : LOW);
  digitalWrite(w.inB, d < 0 ? HIGH : LOW);
}

// Tắt PWM và đưa tất cả chân L298N về mức LOW
void stopMotorOutputs() {
  ledcWrite(ENA_PIN, 0);
  ledcWrite(ENB_PIN, 0);
  digitalWrite(IN1_PIN, LOW);
  digitalWrite(IN2_PIN, LOW);
  digitalWrite(IN3_PIN, LOW);
  digitalWrite(IN4_PIN, LOW);
  lastAppliedDirection = 0;
}

// Áp trạng thái hiện tại (driveDirection, speedPercent) ra phần cứng.
// Cả hai bánh luôn cùng chiều và cùng PWM.
void applyMotor() {
  if (driveDirection == 0) {
    stopMotorOutputs();
    return;
  }

  if (speedPercent > 0) stopLampSeen = false;
  int pwm = constrain(map(speedPercent, 0, 100, 0, 255), 0, 255);

  // Đổi chiều: dừng hẳn một nhịp trước khi đảo
  if (lastAppliedDirection != driveDirection) {
    stopMotorOutputs();
    delay(50);
  }

  setWheelDirection(leftWheel,  driveDirection);
  setWheelDirection(rightWheel, driveDirection);
  delayMicroseconds(300);

  ledcWrite(leftWheel.pwmPin,  pwm);
  ledcWrite(rightWheel.pwmPin, pwm);

  lastAppliedDirection = driveDirection;

  Serial.printf("%s PWM=%d\n", driveDirection > 0 ? "FWD" : "REV", pwm);
}

void setSpeed(int value) {
  speedPercent = constrain(value, 0, 100);
  applyMotor();
  markStateDirty();
}

void driveTo(int dir) {
  driveDirection = dir;
  applyMotor();
  markStateDirty();
}

void stopCar() {
  driveTo(0);
}

// =====================================================
// STEERING
// =====================================================

int wheelToServo(int angle) {
  angle = constrain(angle, -90, 90);
  if (STEERING_REVERSED) angle = -angle;

  if (angle <= 0) {
    return map(angle, -90, 0, servoLeft, servoCenter);
  }
  return map(angle, 0, 90, servoCenter, servoRight);
}

void setSteering(int angle) {
  wheelAngle  = constrain(angle, -90, 90);
  servoTarget = wheelToServo(wheelAngle);
  markStateDirty();
}

void centerSteering() {
  setSteering(0);
}

// Di chuyển servo từng bước nhỏ để tránh giật
void updateServo() {
  unsigned long now = millis();
  if (now - lastServoStep < SERVO_STEP_MS) return;
  lastServoStep = now;

  if (servoCurrent < servoTarget)      servoCurrent++;
  else if (servoCurrent > servoTarget) servoCurrent--;

  steeringServo.write(servoCurrent);
}

// =====================================================
// LIGHTS
// =====================================================

void applyLights() {
  unsigned long now = millis();
  if (brakeSolid && now - brakeStarted >= 2000) brakeSolid = false;
  while (brakePulses > 0 && now - brakePulseStarted >= 400) {
    brakePulseStarted += 400;
    brakePulses--;
  }
  bool effect = brakeSolid || brakePulses > 0;
  bool rearOutput = effect ? (brakeSolid || now - brakePulseStarted < 200) : rearLightOn;
  bool hazard = adasHazard || hazardOn;
  bool left = adasSignal < 0 || (adasSignal == 0 && leftSignalOn);
  bool right = adasSignal > 0 || (adasSignal == 0 && rightSignalOn);
  bool leftOutput = hazard ? blinkState : (left ? blinkState : rearOutput);
  bool rightOutput = hazard ? blinkState : (right ? blinkState : rearOutput);
  if (brakeSolid) { leftOutput=true; rightOutput=true; }
  ledLeftOut = leftOutput; ledRightOut = rightOutput;
  digitalWrite(LED_LEFT_PIN, leftOutput ? HIGH : LOW);
  digitalWrite(LED_RIGHT_PIN, rightOutput ? HIGH : LOW);
}

void brakeStep() {
  if (brakePulses == 0) brakePulseStarted = millis();
  brakeSolid = false;
  brakePulses = min(brakePulses + 2, 8); // two 200ms ON/200ms OFF cycles per reduction
}

void brakeStop() {
  if (!stopLampSeen) {
    brakeSolid = true;
    brakePulses = 0;
    brakeStarted = millis();
    stopLampSeen = true;
  }
}

void clearDemoIntent() {
  manualIntent = 0;
  manualAngle = 0;
  demoFresh = false;
  adasSignal = 0;
  adasHazard = false;
}

void releaseDrive() {
  manualIntent = 0;
  adasSignal = 0;
  adasHazard = false;
  brakeSolid = false;
  brakePulses = 0; // releasing the button must not flash the rear lamps
  stopReason = "RELEASE";
  stopCar();
  centerSteering();
  applyLights();
}

void demoStop(bool hazard) {
  if (driveDirection != 0 || hazard) brakeStop();
  stopCar();
  centerSteering();
  adasSignal = 0;
  adasHazard = hazard;
  applyLights();
}

void updateDemo() {
  if (!demoEnabled) return;
  unsigned long now = millis();
  if (controlMode == MODE_MANUAL && manualIntent != 0 && now - lastManualCommand > MANUAL_TIMEOUT) {
    releaseDrive();
    stopReason = "MANUAL_TIMEOUT";
    return;
  }
  bool requested = controlMode == MODE_AUTO || manualIntent == 1;
  if (!requested) return;
  if (demoStopLatched) { demoStop(true); return; }
  if (!demoFresh) { if (driveDirection != 0) stopReason = "NO_ASSIST_YET"; stopCar(); centerSteering(); adasSignal=0; adasHazard=false; return; }
  if (now - demoLastFrame > DEMO_TIMEOUT) {
    if (driveDirection != 0 || demoFresh) demoStopLatched = true;
    stopReason = "ASSIST_TIMEOUT";
    demoStop(true);
    return;
  }
  if (demoPhase == "STOP" || demoPhase == "WAIT") {
    if (demoPhase == "STOP" || driveDirection != 0) demoStopLatched = true;
    stopReason = demoPhase == "STOP" ? "ADAS_STOP" : "ADAS_WAIT";
    demoStop(demoPhase == "STOP");
    return;
  }
  int cap = demoPhase == "CLEAR" ? 100 : (demoPhase == "SLOW93" ? 93 : 80);
  int targetSpeed = controlMode == MODE_AUTO ? cap : min(manualSpeed, cap);
  int targetAngle = controlMode == MODE_AUTO ? demoAngle : manualAngle;
  bool avoid = demoPhase == "LEFT" || demoPhase == "RIGHT";
  if (avoid) targetAngle = demoPhase == "LEFT" ? -90 : 90;   // full calibrated lock (spec 7); was +-20
  int newSignal = avoid ? (demoPhase == "LEFT" ? -1 : 1) : 0;
  if (newSignal != adasSignal) { blinkState = true; lastBlink = now; }
  adasSignal = newSignal;
  adasHazard = false;
  if (driveDirection != 0 && targetSpeed > 0 && targetSpeed < speedPercent) brakeStep();
  if (targetSpeed > 0) stopLampSeen = false;
  bool motorChanged = speedPercent != targetSpeed || driveDirection != 1;
  speedPercent = targetSpeed;
  driveDirection = targetSpeed ? 1 : 0;
  if (motorChanged) applyMotor();
  if (wheelAngle != targetAngle) setSteering(targetAngle);
  lastAutoCommand = now;
  markStateDirty();
  applyLights();
}

void updateBlink() {
  unsigned long now = millis();
  if (now - lastBlink >= BLINK_INTERVAL) {
    lastBlink  = now;
    blinkState = !blinkState;
    applyLights();
  }
}

// Bật xi-nhan trái/phải hoặc hazard thì tắt phần còn lại
void setLight(String name, bool value) {
  name.toUpperCase();

  if (name == "REAR") {
    rearLightOn = value;
  } else if (name == "LEFT") {
    leftSignalOn = value;
    if (value) { rightSignalOn = false; hazardOn = false; }
  } else if (name == "RIGHT") {
    rightSignalOn = value;
    if (value) { leftSignalOn = false; hazardOn = false; }
  } else if (name == "HAZARD") {
    hazardOn = value;
    if (value) { leftSignalOn = false; rightSignalOn = false; }
  }

  applyLights();
  markStateDirty();
}

// =====================================================
// AUDIO
// =====================================================

int16_t generateToneSample(float frequency, uint32_t sampleIndex, uint32_t toneLength) {
  const uint32_t fadeSamples = AUDIO_SAMPLE_RATE * 10UL / 1000UL;

  float envelope = 1.0f;
  if (sampleIndex < fadeSamples) {
    envelope = (float)sampleIndex / (float)fadeSamples;
  }

  uint32_t remaining = toneLength - sampleIndex;
  if (remaining < fadeSamples) {
    float endEnvelope = (float)remaining / (float)fadeSamples;
    if (endEnvelope < envelope) envelope = endEnvelope;
  }

  float amplitude = 13500.0f * ((float)audioVolume / 100.0f) * envelope;
  float phase = TWO_PI_F * frequency * ((float)sampleIndex / (float)AUDIO_SAMPLE_RATE);

  return (int16_t)(sinf(phase) * amplitude);
}

void updateAudio() {
  if (!audioReady || !seatbeltWarningOn) return;

  for (int i = 0; i < AUDIO_CHUNK_SAMPLES; i++) {
    uint32_t pos = audioCyclePosition;
    int16_t sample = 0;

    if (pos < BEEP1_SAMPLES) {
      sample = generateToneSample(900.0f, pos, BEEP1_SAMPLES);
    } else if (pos < BEEP1_SAMPLES + GAP1_SAMPLES) {
      sample = 0;
    } else if (pos < BEEP1_SAMPLES + GAP1_SAMPLES + BEEP2_SAMPLES) {
      uint32_t local = pos - BEEP1_SAMPLES - GAP1_SAMPLES;
      sample = generateToneSample(1100.0f, local, BEEP2_SAMPLES);
    }

    audioBuffer[i] = sample;

    audioCyclePosition++;
    if (audioCyclePosition >= AUDIO_CYCLE_SAMPLES) audioCyclePosition = 0;
  }

  audioI2S.write((uint8_t*)audioBuffer, sizeof(audioBuffer));
}

// Gửi vài khối im lặng để loa không kêu tạp khi tắt cảnh báo
void sendAudioSilence() {
  if (!audioReady) return;

  for (int i = 0; i < AUDIO_CHUNK_SAMPLES; i++) audioBuffer[i] = 0;
  for (int i = 0; i < 3; i++) audioI2S.write((uint8_t*)audioBuffer, sizeof(audioBuffer));
}

bool setSeatbeltWarning(bool enabled) {
  if (enabled && !audioReady) {
    seatbeltWarningOn = false;
    markStateDirty();
    return false;
  }

  seatbeltWarningOn = enabled;
  if (enabled) {
    audioCyclePosition = 0;
  } else {
    sendAudioSilence();
  }

  markStateDirty();
  return true;
}

// Âm lượng chỉ ghi flash sau khi người dùng ngừng kéo thanh trượt
void setAudioVolume(int value) {
  audioVolume       = constrain(value, 0, 100);
  volumeDirty       = true;
  lastVolumeChange  = millis();
  markStateDirty();
}

void updateVolumeSave() {
  if (volumeDirty && millis() - lastVolumeChange > VOLUME_SAVE_DELAY) {
    prefs.putInt("volume", audioVolume);
    volumeDirty = false;
  }
}

// =====================================================
// MODE & FAILSAFE
// =====================================================

void setControlMode(ControlMode newMode) {
  if (controlMode == newMode) return;

  clearDemoIntent();
  stopCar();
  centerSteering();
  controlMode = newMode;

  if (controlMode == MODE_AUTO) {
    lastAutoCommand = millis();
    Serial.println("MODE -> AUTO");
  } else {
    lastManualCommand = millis();
    Serial.println("MODE -> MANUAL");
  }

  markStateDirty();
}

// Lệnh từ điện thoại luôn ưu tiên: nếu đang AUTO thì chuyển về MANUAL
void manualOverride() {
  if (controlMode == MODE_AUTO) {
    setControlMode(MODE_MANUAL);
    Serial.println("MANUAL OVERRIDE");
  }
  lastManualCommand = millis();
}

void updateFailsafe() {
  unsigned long now = millis();
  if (demoEnabled) { updateDemo(); return; }

  if (controlMode == MODE_MANUAL &&
      driveDirection != 0 &&
      now - lastManualCommand > MANUAL_TIMEOUT) {
    stopCar();
    centerSteering();
    stopReason = "MANUAL_FAILSAFE";
    Serial.println("MANUAL FAILSAFE");
  }

  if (controlMode == MODE_AUTO &&
      now - lastAutoCommand > AUTO_TIMEOUT &&
      (driveDirection != 0 || wheelAngle != 0)) {
    stopCar();
    centerSteering();
    brakeStop();
    stopReason = "AUTO_FAILSAFE";
    Serial.println("AUTO FAILSAFE");
  }
}

bool isPiOnline() {
  if (lastPiSeen == 0) return false;
  return millis() - lastPiSeen < PI_ONLINE_TIMEOUT;
}

// =====================================================
// STATE JSON & BROADCAST
// =====================================================

String buildStateJsonEx(bool usbExtras) {
  String json = "{";

  json += "\"mode\":\"";
  json += (controlMode == MODE_AUTO) ? "AUTO" : "MANUAL";
  json += "\",";

  json += "\"speed\":"       + String(speedPercent)   + ",";
  json += "\"drive\":"       + String(driveDirection) + ",";
  json += "\"wheel\":"       + String(wheelAngle)     + ",";
  json += "\"servo\":"       + String(servoCurrent)   + ",";
  json += "\"servoTarget\":" + String(servoTarget)    + ",";
  json += "\"servoLeft\":"   + String(servoLeft)      + ",";
  json += "\"servoCenter\":" + String(servoCenter)    + ",";
  json += "\"servoRight\":"  + String(servoRight)     + ",";

  json += "\"rear\":"    + String(rearLightOn   ? "true" : "false") + ",";
  json += "\"left\":"    + String(leftSignalOn  ? "true" : "false") + ",";
  json += "\"right\":"   + String(rightSignalOn ? "true" : "false") + ",";
  json += "\"hazard\":"  + String(hazardOn      ? "true" : "false") + ",";
  json += "\"piOnline\":" + String(isPiOnline() ? "true" : "false") + ",";
  json += "\"seatbelt\":" + String(seatbeltWarningOn ? "true" : "false") + ",";
  json += "\"volume\":"  + String(audioVolume) + ",";
  json += "\"audioReady\":" + String(audioReady ? "true" : "false");

  json += ",\"demoProtocol\":2";
  json += ",\"demoEnabled\":" + String(demoEnabled ? "true" : "false");
  json += ",\"demoStopLatched\":" + String(demoStopLatched ? "true" : "false");
  json += ",\"manualIntent\":" + String(manualIntent);
  json += ",\"adasPhase\":\"" + demoPhase + "\"";
  json += ",\"adasSignal\":" + String(adasSignal);
  if (usbExtras) {
  json += ",\"usbProto\":1,\"fw\":\"" + String(FW_TAG) + "\"";
  json += ",\"seq\":" + String(usbSeq) + ",\"ms\":" + String(millis()) + ",\"boot\":" + String(bootId);
  json += ",\"piAgeMs\":" + String(lastPiSeen == 0 ? -1L : (long)(millis() - lastPiSeen));
  json += ",\"assistAgeMs\":" + String(demoFresh ? (long)(millis() - demoLastFrame) : -1L);
  json += ",\"assistCount\":" + String(assistCount);
  json += ",\"manualAgeMs\":" + String((long)(millis() - lastManualCommand));
  json += ",\"pwmPct\":" + String(driveDirection == 0 ? 0 : speedPercent);
  json += ",\"pwmDuty\":" + String(driveDirection == 0 ? 0 : constrain(map(speedPercent, 0, 100, 0, 255), 0, 255));
  json += ",\"ledL\":" + String(ledLeftOut ? "true" : "false");
  json += ",\"ledR\":" + String(ledRightOut ? "true" : "false");
  json += ",\"stopReason\":\"" + stopReason + "\"";
  }
  json += "}";
  return json;
}

// Original signature kept: WebSocket/UART replies stay as short as before (UART is 115200 baud).
String buildStateJson() { return buildStateJsonEx(false); }

void sendStateToClient(uint8_t clientNumber) {
  String payload = buildStateJson();
  webSocket.sendTXT(clientNumber, payload);
}

void updateStateBroadcast() {
  bool piNow = isPiOnline();
  if (piNow != previousPiOnline) {
    previousPiOnline = piNow;
    markStateDirty();
  }

  if (!stateDirty) return;

  unsigned long now = millis();
  if (now - lastStateBroadcast < STATE_INTERVAL) return;

  lastStateBroadcast = now;
  stateDirty = false;
  String payload = buildStateJson();
  webSocket.broadcastTXT(payload);
}

// =====================================================
// REPLY
// =====================================================

void replyCommand(CommandSource source, int webSocketClient, String message) {
  if (source == SOURCE_WEBSOCKET) {
    if (webSocketClient >= 0) webSocket.sendTXT(webSocketClient, message);
  } else {
    Serial2.println(message);
  }
}

// =====================================================
// AUTHORIZE
// =====================================================

bool authorizeMotion(CommandSource source, int wsClient) {
  if (source == SOURCE_WEBSOCKET) {
    manualOverride();
    return true;
  }

  // Raspberry chỉ được điều khiển khi xe ở AUTO
  if (controlMode != MODE_AUTO) {
    replyCommand(source, wsClient, "ERR,NOT_AUTO");
    return false;
  }

  lastAutoCommand = millis();
  return true;
}

// =====================================================
// PROCESS COMMAND
// =====================================================

void processCommand(String command, CommandSource source, int wsClient) {
  command.trim();
  if (command.length() == 0) return;

  if (source == SOURCE_RASPBERRY) lastPiSeen = millis();

  Serial.printf("%s >> %s\n", source == SOURCE_WEBSOCKET ? "WEB" : "PI", command.c_str());

  String name = tokenAt(command, 0);
  name.toUpperCase();

  // Demo enable is only allowed from the phone. Pi cannot arm motors.
  if (name == "DEMO") {
    if (source != SOURCE_WEBSOCKET) { replyCommand(source, wsClient, "ERR,PHONE_ONLY"); return; }
    String value = tokenAt(command, 1);
    if (value != "ON" && value != "OFF") { replyCommand(source, wsClient, "ERR,DEMO"); return; }
    clearDemoIntent();
    stopCar(); centerSteering();
    if (!demoEnabled) manualSpeed = speedPercent;
    demoEnabled = value == "ON";
    demoStopLatched = false;
    demoPhase = "WAIT";
    markStateDirty();
    replyCommand(source, wsClient, "OK,DEMO");
    return;
  }
  if (name == "ASSIST") {
    if (source != SOURCE_RASPBERRY || !demoEnabled) { replyCommand(source, wsClient, "ERR,DEMO_DISABLED"); return; }
    String phase = tokenAt(command, 1);
    String angleText = tokenAt(command, 2);
    if (phase != "CLEAR" && phase != "SLOW93" && phase != "SLOW80" && phase != "LEFT" && phase != "RIGHT" && phase != "STOP" && phase != "WAIT") {
      replyCommand(source, wsClient, "ERR,PHASE"); return;
    }
    if (angleText.length() == 0 || tokenAt(command, 3).length() != 0) { replyCommand(source, wsClient, "ERR,ANGLE"); return; }
    for (unsigned i=0; i<angleText.length(); i++) {
      char c=angleText[i];
      if (!((c>='0' && c<='9') || (i==0 && c=='-' && angleText.length()>1))) {
        replyCommand(source, wsClient, "ERR,ANGLE"); return;
      }
    }
    int angle=angleText.toInt();
    if (angle < -20 || angle > 20) { replyCommand(source, wsClient, "ERR,ANGLE"); return; }
    demoPhase=phase; demoAngle=angle; demoLastFrame=millis(); demoFresh=true; assistCount++;
    updateDemo(); markStateDirty();
    replyCommand(source, wsClient, "OK,ASSIST");
    return;
  }
  // In demo, old Pi motion/lighting messages must not bypass arbitration.
  if (demoEnabled && source == SOURCE_RASPBERRY && (name == "CTRL" || name == "DRIVE" || name == "SPEED" || name == "STEER" || name == "MODE" || name == "LIGHT")) {
    replyCommand(source, wsClient, "ERR,USE_ASSIST"); return;
  }
  if (demoEnabled && source == SOURCE_WEBSOCKET && (name == "DRIVE" || name == "SPEED" || name == "STEER" || name == "CTRL" || name == "CAL")) {
    if (name == "CTRL" || name == "CAL") { replyCommand(source, wsClient, "ERR,DEMO_ACTIVE"); return; }
    manualOverride();
    if (name == "DRIVE") {
      String dir=tokenAt(command,1);
      if (dir == "F") { manualIntent=1; }
      else { releaseDrive(); } // reverse disabled during this forward-only demo
    } else if (name == "SPEED") {
      manualSpeed=constrain(tokenAt(command,1).toInt(),0,100);
      if (manualSpeed == 0) releaseDrive();
    } else {
      manualAngle=constrain(tokenAt(command,1).toInt(),-90,90);
    }
    updateDemo(); markStateDirty();
    replyCommand(source,wsClient,"OK,DEMO_INPUT"); return;
  }
  // ---- GET_STATE ----
  if (name == "GET_STATE") {
    if (source == SOURCE_WEBSOCKET) sendStateToClient(wsClient);
    else Serial2.println(buildStateJson());
    return;
  }

  // ---- PING ----
  if (name == "PING") {
    replyCommand(source, wsClient, "PONG");
    return;
  }

  // ---- KEEP (giữ nút lùi/tiến còn nhấn) ----
  if (name == "KEEP") {
    if (source == SOURCE_WEBSOCKET && controlMode == MODE_MANUAL) lastManualCommand = millis();
    return;
  }

  // ---- MODE,AUTO | MODE,MANUAL ----
  if (name == "MODE") {
    String value = tokenAt(command, 1);
    value.toUpperCase();

    if (value == "AUTO") {
      setControlMode(MODE_AUTO);
      replyCommand(source, wsClient, "OK,AUTO");
    } else if (value == "MANUAL") {
      setControlMode(MODE_MANUAL);
      replyCommand(source, wsClient, "OK,MANUAL");
    }
    return;
  }

  // ---- STOP ----
  if (name == "STOP") {
    brakeStop();
    stopReason = source == SOURCE_WEBSOCKET ? "STOP_CMD_WS" : "STOP_CMD_PI";
    if (demoEnabled) demoStopLatched = true;
    clearDemoIntent();
    if (source == SOURCE_WEBSOCKET && controlMode == MODE_AUTO) setControlMode(MODE_MANUAL);

    stopCar();
    centerSteering();

    if (source == SOURCE_RASPBERRY && controlMode == MODE_AUTO) lastAutoCommand = millis();

    replyCommand(source, wsClient, "OK,STOP");
    return;
  }

  // ---- CAL,left,center,right (chỉ từ web) ----
  if (name == "CAL") {
    if (source != SOURCE_WEBSOCKET) return;

    servoLeft   = constrain(tokenAt(command, 1).toInt(), 0, 180);
    servoCenter = constrain(tokenAt(command, 2).toInt(), 0, 180);
    servoRight  = constrain(tokenAt(command, 3).toInt(), 0, 180);

    prefs.putInt("left",   servoLeft);
    prefs.putInt("center", servoCenter);
    prefs.putInt("right",  servoRight);

    setSteering(wheelAngle);
    replyCommand(source, wsClient, "OK,CAL");
    return;
  }

  // ---- DRIVE,F | DRIVE,R | DRIVE,S ----
  if (name == "DRIVE") {
    if (!authorizeMotion(source, wsClient)) return;

    String dir = tokenAt(command, 1);
    dir.toUpperCase();

    if (dir == "F")      driveTo(1);
    else if (dir == "R") driveTo(-1);
    else                 releaseDrive();

    replyCommand(source, wsClient, "OK,DRIVE");
    return;
  }

  // ---- SPEED,value ----
  if (name == "SPEED") {
    if (!authorizeMotion(source, wsClient)) return;

    setSpeed(tokenAt(command, 1).toInt());
    replyCommand(source, wsClient, "OK,SPEED");
    return;
  }

  // ---- STEER,angle ----
  if (name == "STEER") {
    if (!authorizeMotion(source, wsClient)) return;

    setSteering(tokenAt(command, 1).toInt());
    replyCommand(source, wsClient, "OK,STEER");
    return;
  }

  // ---- CTRL,F|R|S,speed,steer ----
  if (name == "CTRL") {
    if (!authorizeMotion(source, wsClient)) return;

    String dir = tokenAt(command, 1);
    dir.toUpperCase();

    setSpeed(tokenAt(command, 2).toInt());
    setSteering(tokenAt(command, 3).toInt());

    if (dir == "F")      driveTo(1);
    else if (dir == "R") driveTo(-1);
    else                 stopCar();

    replyCommand(source, wsClient, "OK,CTRL");
    return;
  }

  // ---- LIGHT,name,0|1 ----
  if (name == "LIGHT") {
    if (source == SOURCE_RASPBERRY) {
      if (controlMode != MODE_AUTO) {
        replyCommand(source, wsClient, "ERR,NOT_AUTO");
        return;
      }
    }

    bool value = tokenAt(command, 2).toInt() == 1;
    setLight(tokenAt(command, 1), value);
    replyCommand(source, wsClient, "OK,LIGHT");
    return;
  }

  // ---- AUDIO,SEATBELT,0|1 ----
  if (name == "AUDIO") {
    if (source == SOURCE_RASPBERRY && controlMode != MODE_AUTO) {
      replyCommand(source, wsClient, "ERR,NOT_AUTO");
      return;
    }

    String sound = tokenAt(command, 1);
    sound.toUpperCase();
    bool enabled = tokenAt(command, 2).toInt() == 1;

    if (sound == "SEATBELT") {
      bool ok = setSeatbeltWarning(enabled);
      replyCommand(source, wsClient, ok ? "OK,AUDIO" : "ERR,AUDIO");
    }
    return;
  }

  // ---- VOLUME,value ----
  if (name == "VOLUME") {
    setAudioVolume(tokenAt(command, 1).toInt());
    replyCommand(source, wsClient, "OK,VOLUME");
    return;
  }

  replyCommand(source, wsClient, "ERR,UNKNOWN");
}

// =====================================================
// UART RASPBERRY PI
// =====================================================

void updateRaspberryUART() {
  while (Serial2.available()) {
    char c = Serial2.read();

    if (c == '\n') {
      processCommand(raspberryBuffer, SOURCE_RASPBERRY, -1);
      raspberryBuffer = "";
    } else if (c != '\r') {
      if (raspberryBuffer.length() < 120) raspberryBuffer += c;
      else raspberryBuffer = "";
    }
  }
}

// =====================================================
// WEBSOCKET
// =====================================================

void webSocketEvent(uint8_t clientNumber, WStype_t type, uint8_t* payload, size_t length) {
  switch (type) {

    case WStype_CONNECTED:
      Serial.printf("WS CONNECT: %u\n", clientNumber);
      sendStateToClient(clientNumber);
      break;

    case WStype_DISCONNECTED:
      Serial.printf("WS DISCONNECT: %u\n", clientNumber);
      if (controlMode == MODE_MANUAL) {
        stopReason = "WS_DISCONNECT";
        stopCar();
        centerSteering();
      }
      break;

    case WStype_TEXT: {
      String message((const char*)payload, length);
      processCommand(message, SOURCE_WEBSOCKET, clientNumber);
      break;
    }

    default:
      break;
  }
}

// =====================================================
// WEB PAGE (giao diện cũ, giữ nguyên)
// =====================================================

const char MAIN_PAGE[] PROGMEM = R"HTML(
<!DOCTYPE html>
<html lang="vi">

<head>

<meta charset="UTF-8">

<meta
name="viewport"
content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no">

<title>ADAS Car</title>

<style>

* {
  box-sizing: border-box;
  user-select: none;
  -webkit-user-select: none;
  -webkit-tap-highlight-color: transparent;
}

html,
body {
  margin: 0;
  width: 100%;
  height: 100%;
  overflow: hidden;
  background: #0a0c0e;
  color: #eeeeee;
  font-family: Arial, Helvetica, sans-serif;
}

#topbar {
  overflow-x: auto;
  white-space: nowrap;
  height: 52px;
  display: flex;
  align-items: center;
  padding: 0 14px;
  gap: 9px;
  background: #121518;
  border-bottom: 1px solid #3f4449;
}

#topbar button { flex-shrink: 0; }
@media (max-width: 750px) { #demoStatus { display: none; } }

.logo {
  font-size: 19px;
  font-weight: 700;
}

.status {
  flex: 1;
  font-size: 11px;
  color: #aeb4ba;
}

.topBtn {
  height: 34px;
  padding: 0 12px;
  border: 1px solid #555b61;
  border-radius: 8px;
  background: #1c2024;
  color: #eeeeee;
}

.topBtn.active {
  background: #eeeeee;
  color: #111111;
}

#canvas {
  position: relative;
  width: 100%;
  height: calc(100vh - 52px);
  overflow: hidden;
  background:
    radial-gradient(
      circle,
      #171b1f,
      #0b0e10 70%
    );
}

.editable {
  position: absolute;
  touch-action: none;
}

body.editMode .editable {
  outline: 2px dashed #cccccc;
}

.controlBtn {
  width: 100%;
  height: 100%;
  border: 1px solid #666666;
  border-radius: 20px;
  background:
    linear-gradient(
      145deg,
      #252a2f,
      #121518
    );
  color: white;
  display: flex;
  align-items: center;
  justify-content: center;
  flex-direction: column;
  touch-action: none;
}

.controlBtn.active {
  background: #eeeeee;
  color: #111111;
}

.arrow {
  font-size:
    clamp(
      38px,
      7vh,
      70px
    );
}

.driveText {
  font-size: 13px;
}

.panel {
  background: #181c20;
  border: 1px solid #51575d;
  border-radius: 15px;
  padding: 12px 18px;
}

#speedBox {
  display: flex;
  align-items: center;
  gap: 20px;
}

#speedValue {
  min-width: 70px;
  font-size: 28px;
  font-weight: bold;
}

#speedSlider {
  flex: 1;
}

.auxIcon {
  font-size: 27px;
}

.auxText {
  font-size: 11px;
  text-align: center;
}

#audioBox {
  display: flex;
  align-items: center;
  gap: 15px;
}

#audioToggle {
  width: 30%;
}

#audioControl {
  flex: 1;
}

#audioVolume {
  width: 100%;
}

#wheelBox {
  display: flex;
  align-items: center;
  justify-content: center;
  flex-direction: column;
}

#wheelPad {
  position: relative;
  width: min(100%, 34vh);
  aspect-ratio: 1;
  touch-action: none;
}

#wheel {
  position: absolute;
  left: 5%;
  top: 5%;
  width: 90%;
  height: 90%;
  border-radius: 50%;
  border: 15px solid #bbbbbb;
  background: #171b1f;
  transition: transform .12s ease-out;
}

.spoke {
  position: absolute;
  width: 42%;
  height: 8%;
  left: 29%;
  top: 46%;
  background: #92989e;
}

.s1 {
  transform: rotate(0deg);
}

.s2 {
  transform: rotate(120deg);
}

.s3 {
  transform: rotate(240deg);
}

.hub {
  position: absolute;
  width: 32%;
  height: 32%;
  left: 34%;
  top: 34%;
  border-radius: 50%;
  background: #252a2f;
  border: 3px solid #aaaaaa;
}

#angleDisplay {
  margin-top: 5px;
  padding: 6px 10px;
  font-size: 12px;
}

#centerWheel {
  margin-top: 5px;
}

#editToolbar {
  display: none;
  position: absolute;
  bottom: 5px;
  left: 50%;
  transform: translateX(-50%);
  z-index: 100;
  gap: 5px;
}

body.editMode #editToolbar {
  display: flex;
}

#settings {
  display: none;
  position: fixed;
  left: 50%;
  top: 50%;
  transform:
    translate(
      -50%,
      -50%
    );
  z-index: 200;
  width: min(460px, 88vw);
  background: #15191d;
  border: 1px solid #666666;
  border-radius: 15px;
  padding: 18px;
}

#settings.show {
  display: block;
}

.settingRow {
  display: flex;
  justify-content: space-between;
  margin: 12px 0;
}

.settingRow input {
  width: 90px;
}

@media(orientation: portrait) {

  #canvas::before {
    content: "Xoay điện thoại sang ngang";
    position: fixed;
    inset: 0;
    z-index: 999;
    display: flex;
    align-items: center;
    justify-content: center;
    background: #0a0c0e;
  }
}

</style>

</head>

<body>

<div id="topbar">

  <div class="logo">
    ADAS Car
  </div>

  <div class="status">

    <div id="wsStatus">
      WebSocket: đang kết nối
    </div>

    <div id="piStatus">
      Raspberry Pi: offline
    </div>

    <div id="audioStatus">
      Audio: kiểm tra...
    </div>

  </div>

  <button id="demoBtn" type="button">ADAS demo: TẮT</button>
  <span id="demoStatus" style="font-size:12px">Kê bánh khỏi đất</span>
  <button
  id="manualBtn"
  class="topBtn active">
    MANUAL
  </button>

  <button
  id="autoBtn"
  class="topBtn">
    AUTO
  </button>

  <button
  id="layoutBtn"
  class="topBtn">
    Bố cục
  </button>

  <button
  id="settingsBtn"
  class="topBtn">
    Cài đặt
  </button>

</div>


<div id="canvas">

<!-- FORWARD -->

<div
id="forwardBox"
class="editable"
style="left:2%;top:7%;width:14%;height:35%;">

  <button
  id="forwardBtn"
  class="controlBtn">

    <div class="arrow">
      ▲
    </div>

    <div class="driveText">
      TIẾN
    </div>

  </button>

</div>

<!-- REVERSE -->

<div
id="reverseBox"
class="editable"
style="left:2%;top:55%;width:14%;height:35%;">

  <button
  id="reverseBtn"
  class="controlBtn">

    <div class="arrow">
      ▼
    </div>

    <div class="driveText">
      LÙI
    </div>

  </button>

</div>

<!-- SPEED -->

<div
id="speedBox"
class="editable panel"
style="left:20%;top:6%;width:49%;height:20%;">

  <div>

    <div>
      Tốc độ
    </div>

    <div id="speedValue">
      100%
    </div>

  </div>

  <input
  id="speedSlider"
  type="range"
  min="0"
  max="100"
  value="100">

</div>

<!-- LEFT SIGNAL -->

<div
id="leftSignalBox"
class="editable"
style="left:20%;top:31%;width:9%;height:25%;">

  <button
  id="leftSignalBtn"
  class="controlBtn">

    <div class="auxIcon">
      ⇦
    </div>

    <div class="auxText">
      Xi nhan trái
    </div>

  </button>

</div>

<!-- RIGHT SIGNAL -->

<div
id="rightSignalBox"
class="editable"
style="left:30%;top:31%;width:9%;height:25%;">

  <button
  id="rightSignalBtn"
  class="controlBtn">

    <div class="auxIcon">
      ⇨
    </div>

    <div class="auxText">
      Xi nhan phải
    </div>

  </button>

</div>

<!-- HAZARD -->

<div
id="hazardBox"
class="editable"
style="left:40%;top:31%;width:9%;height:25%;">

  <button
  id="hazardBtn"
  class="controlBtn">

    <div class="auxIcon">
      △
    </div>

    <div class="auxText">
      Khẩn cấp
    </div>

  </button>

</div>

<!-- REAR LIGHT -->

<div
id="rearBox"
class="editable"
style="left:50%;top:31%;width:9%;height:25%;">

  <button
  id="rearBtn"
  class="controlBtn">

    <div class="auxIcon">
      ◉
    </div>

    <div class="auxText">
      Đèn hậu
    </div>

  </button>

</div>

<!-- STOP -->

<div
id="stopBox"
class="editable"
style="left:60%;top:31%;width:9%;height:25%;">

  <button
  id="stopBtn"
  class="controlBtn">

    <div class="auxIcon">
      ■
    </div>

    <div class="auxText">
      DỪNG
    </div>

  </button>

</div>

<!-- AUDIO -->

<div
id="audioBox"
class="editable panel"
style="left:20%;top:64%;width:49%;height:22%;">

  <button
  id="audioToggle"
  class="controlBtn">

    <div class="auxIcon">
      ♫
    </div>

    <div class="auxText">
      Cảnh báo dây an toàn
    </div>

  </button>

  <div id="audioControl">

    <div>

      Âm lượng:

      <strong id="volumeValue">
        70%
      </strong>

    </div>

    <input
    id="audioVolume"
    type="range"
    min="0"
    max="100"
    value="70">

  </div>

</div>

<!-- STEERING -->

<div
id="wheelBox"
class="editable"
style="left:76%;top:4%;width:22%;height:89%;">

  <div id="wheelPad">

    <div id="wheel">

      <div class="spoke s1"></div>
      <div class="spoke s2"></div>
      <div class="spoke s3"></div>

      <div class="hub"></div>

    </div>

  </div>

  <div id="angleDisplay">
    Vô lăng 0° · Servo 90°
  </div>

  <button id="centerWheel">
    Về giữa
  </button>

</div>

<!-- EDIT -->

<div id="editToolbar">

  <button id="resetLayout">
    Đặt lại
  </button>

  <button id="saveLayout">
    Lưu
  </button>

  <button id="finishLayout">
    Xong
  </button>

</div>

</div>

<!-- SETTINGS -->

<div id="settings">

  <h3>
    Hiệu chỉnh servo
  </h3>

  <div class="settingRow">

    <span>
      Biên 1
    </span>

    <input
    id="servoLeft"
    type="number"
    min="0"
    max="180">

  </div>

  <div class="settingRow">

    <span>
      Chính giữa
    </span>

    <input
    id="servoCenter"
    type="number"
    min="0"
    max="180">

  </div>

  <div class="settingRow">

    <span>
      Biên 2
    </span>

    <input
    id="servoRight"
    type="number"
    min="0"
    max="180">

  </div>

  <button id="closeSettings">
    Đóng
  </button>

  <button id="saveSettings">
    Lưu
  </button>

</div>

<script>

// =====================================================
// GLOBAL
// =====================================================

const $ =
  id =>
  document.getElementById(id);

let socket = null;
let reconnectTimer = null;

let editing = false;

let wheelAngle = 0;

let steeringPointer = null;

let steeringStartPointerAngle = 0;
let steeringStartWheelAngle = 0;

let lastSteeringSend = 0;

let driveKeepTimer = null;

let servoCfg = {
  left: 60,
  center: 90,
  right: 120
};

// PHẢI KHỚP VỚI ESP32
const steeringReversed = true;

let rearOn = false;
let leftOn = false;
let rightOn = false;
let hazardOn = false;
let seatbeltOn = false;

// =====================================================
// WEBSOCKET
// =====================================================

function connectWebSocket() {

  clearTimeout(
    reconnectTimer
  );

  socket =
    new WebSocket(
      "ws://" +
      location.hostname +
      ":81/"
    );

  socket.onopen = () => {

    $("wsStatus").textContent =
      "WebSocket: đã kết nối";

    sendCommand(
      "GET_STATE"
    );
  };

  socket.onclose = () => {

    $("wsStatus").textContent =
      "WebSocket: mất kết nối";

    stopDriveTimer();

    reconnectTimer =
      setTimeout(
        connectWebSocket,
        1000
      );
  };

  socket.onerror = () => {

    $("wsStatus").textContent =
      "WebSocket: lỗi";
  };

  socket.onmessage =
    event => {

      try {

        const state =
          JSON.parse(
            event.data
          );

        applyState(
          state
        );
      }

      catch (e) {}
    };
}

function sendCommand(
  command
) {

  if (
    socket &&
    socket.readyState ===
    WebSocket.OPEN
  ) {

    socket.send(
      command
    );
  }
}

// =====================================================
// STATE
// =====================================================

function applyState(
  state
) {

  $("manualBtn")
    .classList
    .toggle(
      "active",
      state.mode ===
      "MANUAL"
    );

  $("autoBtn")
    .classList
    .toggle(
      "active",
      state.mode ===
      "AUTO"
    );

  $("speedSlider").value =
    state.speed;

  $("speedValue").textContent =
    state.speed +
    "%";

  servoCfg.left =
    state.servoLeft;

  servoCfg.center =
    state.servoCenter;

  servoCfg.right =
    state.servoRight;

  $("servoLeft").value =
    state.servoLeft;

  $("servoCenter").value =
    state.servoCenter;

  $("servoRight").value =
    state.servoRight;

  rearOn =
    state.rear;

  leftOn =
    state.left;

  rightOn =
    state.right;

  hazardOn =
    state.hazard;

  seatbeltOn =
    state.seatbelt;

  $("rearBtn")
    .classList
    .toggle(
      "active",
      rearOn
    );

  $("leftSignalBtn")
    .classList
    .toggle(
      "active",
      leftOn
    );

  $("rightSignalBtn")
    .classList
    .toggle(
      "active",
      rightOn
    );

  $("hazardBtn")
    .classList
    .toggle(
      "active",
      hazardOn
    );

  $("audioToggle")
    .classList
    .toggle(
      "active",
      seatbeltOn
    );

  $("audioVolume").value =
    state.volume;

  $("volumeValue").textContent =
    state.volume +
    "%";

  demoEnabledUI = !!state.demoEnabled;
  $("demoBtn").textContent = "ADAS demo: " + (demoEnabledUI ? "BẬT" : "TẮT");
  $("demoStatus").textContent = state.demoStopLatched ? "Đã khóa dừng: TẮT/BẬT demo để thử lại" : (state.adasPhase || "WAIT");
  $("piStatus").textContent =
    state.piOnline
    ? "Raspberry Pi: online"
    : "Raspberry Pi: offline";

  $("audioStatus").textContent =
    state.audioReady
    ? "Audio: MAX98357A sẵn sàng"
    : "Audio: I2S lỗi";

  if (
    state.mode ===
    "AUTO" &&
    steeringPointer ===
    null
  ) {

    wheelAngle =
      state.wheel;

    renderWheel(
      false
    );
  }
}

// =====================================================
// MODE
// =====================================================

let demoEnabledUI = false;
$("demoBtn").onclick = () => sendCommand("DEMO," + (demoEnabledUI ? "OFF" : "ON"));
$("manualBtn").onclick =
  () =>
  sendCommand(
    "MODE,MANUAL"
  );

$("autoBtn").onclick =
  () =>
  sendCommand(
    "MODE,AUTO"
  );

// =====================================================
// DRIVE
// =====================================================

function stopDriveTimer() {

  if (
    driveKeepTimer
  ) {

    clearInterval(
      driveKeepTimer
    );

    driveKeepTimer =
      null;
  }
}

function startDrive(
  direction
) {

  if (
    editing
  ) {

    return;
  }

  stopDriveTimer();

  sendCommand(
    "DRIVE," +
    direction
  );

  driveKeepTimer =
    setInterval(
      () =>
      sendCommand(
        "KEEP"
      ),
      200
    );
}

function stopDrive() {

  if (!driveKeepTimer) return;
  stopDriveTimer();

  sendCommand(
    "DRIVE,S"
  );
}

function bindDrive(
  id,
  direction
) {

  const button =
    $(id);

  button.addEventListener(
    "pointerdown",
    event => {

      if (
        editing
      ) {

        return;
      }

      event.preventDefault();

      button.setPointerCapture(
        event.pointerId
      );

      startDrive(
        direction
      );
    }
  );

  button.addEventListener(
    "pointerup",
    stopDrive
  );

  button.addEventListener(
    "pointercancel",
    stopDrive
  );
}

bindDrive(
  "forwardBtn",
  "F"
);

bindDrive(
  "reverseBtn",
  "R"
);

window.addEventListener(
  "blur",
  stopDrive
);

document.addEventListener(
  "visibilitychange",
  () => {

    if (
      document.hidden
    ) {

      stopDrive();
    }
  }
);

// =====================================================
// STOP
// =====================================================

$("stopBtn").onclick =
  () => {

    stopDriveTimer();

    sendCommand(
      "STOP"
    );

    wheelAngle =
      0;

    renderWheel(
      false
    );
  };

// =====================================================
// SPEED
// =====================================================

$("speedSlider").oninput =
  () => {

    const value =
      $("speedSlider").value;

    $("speedValue").textContent =
      value +
      "%";

    sendCommand(
      "SPEED," +
      value
    );
  };

// =====================================================
// AUDIO
// =====================================================

$("audioToggle").onclick =
  () => {

    seatbeltOn =
      !seatbeltOn;

    sendCommand(
      "AUDIO,SEATBELT," +
      (
        seatbeltOn
        ? "1"
        : "0"
      )
    );
  };

$("audioVolume").oninput =
  () => {

    const value =
      $("audioVolume").value;

    $("volumeValue").textContent =
      value +
      "%";

    sendCommand(
      "VOLUME," +
      value
    );
  };

// =====================================================
// STEERING
// =====================================================

function clamp(
  value,
  min,
  max
) {

  return Math.max(
    min,
    Math.min(
      max,
      value
    )
  );
}

function normalizeAngle(
  angle
) {

  while (
    angle >
    180
  ) {

    angle -=
      360;
  }

  while (
    angle <
    -180
  ) {

    angle +=
      360;
  }

  return angle;
}

function pointerAngle(
  event
) {

  const rect =
    $("wheelPad")
    .getBoundingClientRect();

  const centerX =
    rect.left +
    rect.width /
    2;

  const centerY =
    rect.top +
    rect.height /
    2;

  return (
    Math.atan2(
      event.clientY -
      centerY,
      event.clientX -
      centerX
    )
    *
    180 /
    Math.PI
  );
}

// =====================================================
// TÍNH SERVO HIỂN THỊ
// KHỚP VỚI STEERING_REVERSED TRÊN ESP32
// =====================================================

function calculateServo(
  wheel
) {

  let correctedWheel =
    wheel;

  if (
    steeringReversed
  ) {

    correctedWheel =
      -correctedWheel;
  }

  if (
    correctedWheel <= 0
  ) {

    return Math.round(
      servoCfg.left +
      (
        (
          correctedWheel +
          90
        ) /
        90
      )
      *
      (
        servoCfg.center -
        servoCfg.left
      )
    );
  }

  return Math.round(
    servoCfg.center +
    (
      correctedWheel /
      90
    )
    *
    (
      servoCfg.right -
      servoCfg.center
    )
  );
}

function renderWheel(
  sendToCar
) {

  $("wheel")
    .style
    .transform =
    "rotate(" +
    wheelAngle +
    "deg)";

  const servo =
    calculateServo(
      wheelAngle
    );

  $("angleDisplay").textContent =
    "Vô lăng " +
    Math.round(
      wheelAngle
    ) +
    "° · Servo " +
    servo +
    "°";

  if (
    sendToCar
  ) {

    const now =
      Date.now();

    if (
      now -
      lastSteeringSend >=
      30
    ) {

      lastSteeringSend =
        now;

      sendCommand(
        "STEER," +
        Math.round(
          wheelAngle
        )
      );
    }
  }
}

$("wheelPad")
.addEventListener(
  "pointerdown",
  event => {

    if (
      editing
    ) {

      return;
    }

    event.preventDefault();

    steeringPointer =
      event.pointerId;

    $("wheelPad")
      .setPointerCapture(
        event.pointerId
      );

    steeringStartPointerAngle =
      pointerAngle(
        event
      );

    steeringStartWheelAngle =
      wheelAngle;
  }
);

$("wheelPad")
.addEventListener(
  "pointermove",
  event => {

    if (
      editing ||
      steeringPointer !==
      event.pointerId
    ) {

      return;
    }

    const current =
      pointerAngle(
        event
      );

    const delta =
      normalizeAngle(
        current -
        steeringStartPointerAngle
      );

    wheelAngle =
      clamp(
        steeringStartWheelAngle +
        delta,
        -90,
        90
      );

    renderWheel(
      true
    );
  }
);

// =====================================================
// THẢ VÔ LĂNG -> TỰ VỀ GIỮA
// =====================================================

function finishSteering(
  event
) {

  if (
    steeringPointer !==
    event.pointerId
  ) {

    return;
  }

  steeringPointer =
    null;

  wheelAngle =
    0;

  sendCommand(
    "STEER,0"
  );

  renderWheel(
    false
  );
}

$("wheelPad")
.addEventListener(
  "pointerup",
  finishSteering
);

$("wheelPad")
.addEventListener(
  "pointercancel",
  finishSteering
);

$("centerWheel").onclick =
  () => {

    wheelAngle =
      0;

    sendCommand(
      "STEER,0"
    );

    renderWheel(
      false
    );
  };

// =====================================================
// LIGHTS
// =====================================================

$("rearBtn").onclick =
  () => {

    rearOn =
      !rearOn;

    sendCommand(
      "LIGHT,REAR," +
      (
        rearOn
        ? "1"
        : "0"
      )
    );
  };

$("leftSignalBtn").onclick =
  () => {

    leftOn =
      !leftOn;

    sendCommand(
      "LIGHT,LEFT," +
      (
        leftOn
        ? "1"
        : "0"
      )
    );
  };

$("rightSignalBtn").onclick =
  () => {

    rightOn =
      !rightOn;

    sendCommand(
      "LIGHT,RIGHT," +
      (
        rightOn
        ? "1"
        : "0"
      )
    );
  };

$("hazardBtn").onclick =
  () => {

    hazardOn =
      !hazardOn;

    sendCommand(
      "LIGHT,HAZARD," +
      (
        hazardOn
        ? "1"
        : "0"
      )
    );
  };

// =====================================================
// SETTINGS
// =====================================================

$("settingsBtn").onclick =
  () =>
  $("settings")
    .classList
    .add(
      "show"
    );

$("closeSettings").onclick =
  () =>
  $("settings")
    .classList
    .remove(
      "show"
    );

$("saveSettings").onclick =
  () => {

    sendCommand(
      "CAL," +
      $("servoLeft").value +
      "," +
      $("servoCenter").value +
      "," +
      $("servoRight").value
    );

    $("settings")
      .classList
      .remove(
        "show"
      );
  };

// =====================================================
// LAYOUT
// =====================================================

const editableElements =
  document.querySelectorAll(
    ".editable"
  );

function setEditMode(
  value
) {

  editing =
    value;

  document.body
    .classList
    .toggle(
      "editMode",
      value
    );

  $("layoutBtn")
    .classList
    .toggle(
      "active",
      value
    );

  if (
    value
  ) {

    stopDrive();
  }
}

$("layoutBtn").onclick =
  () =>
  setEditMode(
    !editing
  );

$("finishLayout").onclick =
  () =>
  setEditMode(
    false
  );

$("saveLayout").onclick =
  () => {

    const layout =
      {};

    editableElements
      .forEach(
        element => {

          layout[element.id] = {
            left:
              element.style.left,
            top:
              element.style.top,
            width:
              element.style.width,
            height:
              element.style.height
          };
        }
      );

    localStorage.setItem(
      "adas-layout",
      JSON.stringify(
        layout
      )
    );

    setEditMode(
      false
    );
  };

$("resetLayout").onclick =
  () => {

    localStorage.removeItem(
      "adas-layout"
    );

    location.reload();
  };

function loadLayout() {

  const saved =
    localStorage.getItem(
      "adas-layout"
    );

  if (
    !saved
  ) {

    return;
  }

  try {

    const layout =
      JSON.parse(
        saved
      );

    editableElements
      .forEach(
        element => {

          if (
            layout[element.id]
          ) {

            Object.assign(
              element.style,
              layout[element.id]
            );
          }
        }
      );
  }

  catch (e) {}
}

// =====================================================
// DRAG + PINCH RESIZE
// =====================================================

editableElements
.forEach(
  element => {

    const pointers =
      new Map();

    let dragStartX = 0;
    let dragStartY = 0;

    let startLeft = 0;
    let startTop = 0;

    let pinchStartDistance = 0;

    let startWidth = 0;
    let startHeight = 0;

    element.addEventListener(
      "pointerdown",
      event => {

        if (
          !editing
        ) {

          return;
        }

        event.preventDefault();
        event.stopPropagation();

        element.setPointerCapture(
          event.pointerId
        );

        pointers.set(
          event.pointerId,
          {
            x:
              event.clientX,
            y:
              event.clientY
          }
        );

        const rect =
          element
          .getBoundingClientRect();

        const canvasRect =
          $("canvas")
          .getBoundingClientRect();

        if (
          pointers.size ===
          1
        ) {

          dragStartX =
            event.clientX;

          dragStartY =
            event.clientY;

          startLeft =
            rect.left -
            canvasRect.left;

          startTop =
            rect.top -
            canvasRect.top;
        }

        if (
          pointers.size ===
          2
        ) {

          const list =
            Array.from(
              pointers.values()
            );

          pinchStartDistance =
            Math.hypot(
              list[0].x -
              list[1].x,
              list[0].y -
              list[1].y
            );

          startWidth =
            rect.width;

          startHeight =
            rect.height;
        }
      },
      true
    );

    element.addEventListener(
      "pointermove",
      event => {

        if (
          !editing ||
          !pointers.has(
            event.pointerId
          )
        ) {

          return;
        }

        pointers.set(
          event.pointerId,
          {
            x:
              event.clientX,
            y:
              event.clientY
          }
        );

        const canvasRect =
          $("canvas")
          .getBoundingClientRect();

        if (
          pointers.size ===
          1
        ) {

          const dx =
            event.clientX -
            dragStartX;

          const dy =
            event.clientY -
            dragStartY;

          let left =
            startLeft +
            dx;

          let top =
            startTop +
            dy;

          left =
            clamp(
              left,
              0,
              canvasRect.width -
              element.offsetWidth
            );

          top =
            clamp(
              top,
              0,
              canvasRect.height -
              element.offsetHeight
            );

          element.style.left =
            (
              left /
              canvasRect.width *
              100
            ) +
            "%";

          element.style.top =
            (
              top /
              canvasRect.height *
              100
            ) +
            "%";
        }

        if (
          pointers.size ===
          2
        ) {

          const list =
            Array.from(
              pointers.values()
            );

          const distance =
            Math.hypot(
              list[0].x -
              list[1].x,
              list[0].y -
              list[1].y
            );

          if (
            pinchStartDistance <=
            0
          ) {

            return;
          }

          const scale =
            distance /
            pinchStartDistance;

          let width =
            startWidth *
            scale;

          let height =
            startHeight *
            scale;

          width =
            clamp(
              width,
              canvasRect.width *
              0.06,
              canvasRect.width *
              0.50
            );

          height =
            clamp(
              height,
              canvasRect.height *
              0.10,
              canvasRect.height *
              0.90
            );

          element.style.width =
            (
              width /
              canvasRect.width *
              100
            ) +
            "%";

          element.style.height =
            (
              height /
              canvasRect.height *
              100
            ) +
            "%";
        }
      },
      true
    );

    function releasePointer(
      event
    ) {

      pointers.delete(
        event.pointerId
      );

      if (
        pointers.size ===
        1
      ) {

        const point =
          Array.from(
            pointers.values()
          )[0];

        const rect =
          element
          .getBoundingClientRect();

        const canvasRect =
          $("canvas")
          .getBoundingClientRect();

        dragStartX =
          point.x;

        dragStartY =
          point.y;

        startLeft =
          rect.left -
          canvasRect.left;

        startTop =
          rect.top -
          canvasRect.top;
      }
    }

    element.addEventListener(
      "pointerup",
      releasePointer,
      true
    );

    element.addEventListener(
      "pointercancel",
      releasePointer,
      true
    );
  }
);

// =====================================================
// START WEB
// =====================================================

loadLayout();

renderWheel(
  false
);

connectWebSocket();

</script>

</body>
</html>
)HTML";

// One JSON line on USB Serial every USB_TELEMETRY_INTERVAL ms. Never blocks: if the TX buffer
// lacks room the line is skipped (the laptop sees a seq gap). Debug lines may interleave.
void updateUsbTelemetry() {
  unsigned long now = millis();
  if (now - lastUsbTelemetry < USB_TELEMETRY_INTERVAL) return;
  lastUsbTelemetry = now;
  usbSeq++;
  String payload = buildStateJsonEx(true);
  if (Serial.availableForWrite() >= (int)payload.length() + 2) Serial.println(payload);
}

void handleRoot() {
  httpServer.send_P(200, "text/html; charset=utf-8", MAIN_PAGE);
}

// =====================================================
// SETUP
// =====================================================

void setup() {
  Serial.setTxBufferSize(1024);   // before begin(): USB lines must not block the control loop
  Serial.begin(115200);
  delay(300);
  bootId = (uint32_t)esp_random() & 0x7FFFFFFF;

  // ---- Motor GPIO ----
  pinMode(IN1_PIN, OUTPUT);
  pinMode(IN2_PIN, OUTPUT);
  pinMode(IN3_PIN, OUTPUT);
  pinMode(IN4_PIN, OUTPUT);

  // ---- LED ----
  pinMode(LED_LEFT_PIN,  OUTPUT);
  pinMode(LED_RIGHT_PIN, OUTPUT);
  digitalWrite(LED_LEFT_PIN,  LOW);
  digitalWrite(LED_RIGHT_PIN, LOW);

  // ---- Preferences ----
  prefs.begin("adas", false);
  servoLeft   = prefs.getInt("left",   60);
  servoCenter = prefs.getInt("center", 90);
  servoRight  = prefs.getInt("right",  120);
  audioVolume = prefs.getInt("volume", 70);

  // ---- Servo ----
  servoCurrent = servoCenter;
  servoTarget  = servoCenter;
  steeringServo.setPeriodHertz(50);
  steeringServo.attach(SERVO_PIN, 500, 2400);
  steeringServo.write(servoCenter);

  // ---- Motor PWM ----
  bool enaOK = ledcAttach(ENA_PIN, 15000, 8);
  bool enbOK = ledcAttach(ENB_PIN, 15000, 8);
  stopMotorOutputs();

  // ---- Audio I2S ----
  audioI2S.setPins(AUDIO_BCLK_PIN, AUDIO_LRC_PIN, AUDIO_DIN_PIN);
  audioReady = audioI2S.begin(I2S_MODE_STD, AUDIO_SAMPLE_RATE,
                              I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_MONO);

  // ---- UART Raspberry Pi ----
  Serial2.begin(115200, SERIAL_8N1, PI_RX_PIN, PI_TX_PIN);

  // ---- WiFi AP ----
  WiFi.mode(WIFI_AP);
  bool wifiOK = WiFi.softAP(AP_SSID, AP_PASSWORD);

  // ---- HTTP ----
  httpServer.on("/", handleRoot);
  httpServer.begin();

  // ---- WebSocket ----
  webSocket.begin();
  webSocket.onEvent(webSocketEvent);
  webSocket.enableHeartbeat(15000, 3000, 2);

  lastManualCommand = millis();
  previousPiOnline  = false;

  // ---- Debug ----
  Serial.println("================================");
  Serial.println("ADAS CAR READY");
  Serial.printf("WiFi AP: %s\n", wifiOK ? "OK" : "ERROR");
  Serial.printf("IP: %s\n", WiFi.softAPIP().toString().c_str());
  Serial.printf("ENA: %s  ENB: %s\n", enaOK ? "OK" : "ERROR", enbOK ? "OK" : "ERROR");
  Serial.printf("AUDIO I2S: %s\n", audioReady ? "OK" : "ERROR");
  Serial.printf("Servo center: %d\n", servoCenter);
  Serial.println("================================");
}

// =====================================================
// LOOP
// =====================================================

void loop() {
  httpServer.handleClient();
  webSocket.loop();
  updateRaspberryUART();
  updateServo();
  updateBlink();
  applyLights();
  updateAudio();
  updateFailsafe();
  updateVolumeSave();
  updateStateBroadcast();
  updateUsbTelemetry();
}
