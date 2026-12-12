/*
 * ============================================================================
 *  Autonomous Marine Surface Skimmer (differential-drive boogie-board USV)
 *  MCU : Seeed Studio XIAO ESP32S3 Sense (OV2640 + PSRAM)
 *  IMU : Adafruit BNO085 (I2C 0x4A)
 *  ESC : 2x EMAX SimonK 30A (50 Hz servo PWM, 1000..2000 us)
 *
 *  ARDUINO IDE SETUP
 *  -----------------
 *  Board manager : "esp32" by Espressif Systems (3.x recommended)
 *  Tools menu    : Board              = XIAO_ESP32S3
 *                  USB CDC On Boot    = Enabled
 *                  CPU Frequency      = 240MHz (WiFi)
 *                  Flash Size         = 8MB (64Mb)
 *                  PSRAM              = OPI PSRAM        <-- REQUIRED
 *                  Partition Scheme   = 8M with spiffs (3MB APP/1.5MB SPIFFS)
 *                                       (or "Huge APP (3MB No OTA/1MB SPIFFS)")
 *                  Upload Speed       = 921600
 *  Files         : this sketch + vision.h/cpp + ble_protocol.h +
 *                  policy_weights.h (keep in the same sketch folder)
 *  Libraries     : "Adafruit BNO08x"  (accept Adafruit BusIO + Unified Sensor)
 *                  "ESP32Servo"       (by Kevin Harrington, John K. Bennett)
 *                  "NimBLE-Arduino"   (by h2zero)
 *                  esp_camera.h ships with the ESP32 core (no install).
 *
 *  YAW CONVENTION
 *  --------------
 *  Yaw is reported clockwise-positive (compass-like, seen from above).
 *  yaw_error = wrap180(setpoint - yaw):  positive -> need a RIGHT (clockwise)
 *  turn -> Port thruster drives. Same sign convention as vision err_x
 *  (+ = target on the right).
 *
 *  Serial telemetry is retained for bring-up:
 *    TLM|STATE|YAW|PITCH|ROLL|TARGET_X|CONF|PWM_L|PWM_R
 *  BLE uses the binary protocol in ble_protocol.h.
 * ============================================================================
 */

#include <Arduino.h>
#include <Wire.h>
#include <math.h>
#include <esp_heap_caps.h>
#include <Adafruit_BNO08x.h>
#include <ESP32Servo.h>
#include <NimBLEDevice.h>
#include "vision.h"   // camera lives in vision.cpp (sensor_t clash with Adafruit_Sensor)
#include "ble_protocol.h"
#include "policy_weights.h"

// ============================================================================
//  TUNABLE CONSTANTS
// ============================================================================

// ---- Actuation / safety ----------------------------------------------------
#define ESC_MIN_US            1000   // idle / arm pulse
#define SWEEP_THROTTLE_US     1150   // low-power outbound/return sweep
#define WAVE_COAST_US         1120   // let an incoming swell carry the board
#define MAX_SAFE_PWM          1500   // HARD ceiling on every output (50% thrust)
#define KP_YAW                1.5f   // us per degree beyond the deadband (station keep)
#define ARMING_TIME_MS        3000
#define SWEEP_OUTBOUND_MS     45000  // time-only estimate; replace with GPS range
#define SWEEP_RETURN_MS       45000
#define TILT_CUTOFF_DEG       45.0f  // |pitch| or |roll| above this -> idle
#define TILT_RELEASE_DEG      40.0f  // latch release (hysteresis)

static_assert(MAX_SAFE_PWM <= 1500, "MAX_SAFE_PWM must never exceed 1500us");

// ---- Debug / bring-up switches (set to 1 to bisect a boot hang) ----------------
#define DEBUG_SKIP_IMU        0      // 1 -> never touch I2C / BNO085
#define DEBUG_SKIP_CAMERA     0      // 1 -> never start the camera task

// ---- Timing ----------------------------------------------------------------
#define CONTROL_PERIOD_MS     50     // 20 Hz FSM
#define TELEMETRY_PERIOD_MS   100    // 10 Hz
#define IMU_REPORT_US         20000  // 50 Hz
#define IMU_STALE_MS          500    // no sample for this long -> attitude invalid
#define IMU_REINIT_MS         5000   // retry period if IMU missing / dead
#define WAVE_COAST_MIN_STRENGTH 0.12f
#define CAMERA_TASK_STACK     12288

// ============================================================================
//  PINS
// ============================================================================
#define PIN_I2C_SDA     5   // D4
#define PIN_I2C_SCL     6   // D5
#define PIN_ESC_PORT    3   // D2  (left thruster)
#define PIN_ESC_STBD    4   // D3  (right thruster)
#define BNO_ADDR        0x4A

// ============================================================================
//  TYPES & GLOBALS
// ============================================================================
enum SystemState {
  STATE_ARMING,
  STATE_MANUAL,
  STATE_VISUAL_INTERCEPT,
  STATE_WAVE_COAST,
  STATE_SWEEP_OUTBOUND,
  STATE_SWEEP_RETURN,
  STATE_WAVE_DRIFT_IDLE,
  STATE_SAFETY_CUTOFF,
  STATE_STOPPED
};

static const char* stateName(SystemState s) {
  switch (s) {
    case STATE_ARMING:           return "ARMING";
    case STATE_MANUAL:           return "MANUAL";
    case STATE_VISUAL_INTERCEPT: return "INTERCEPT";
    case STATE_WAVE_COAST:       return "WAVE_COAST";
    case STATE_SWEEP_OUTBOUND:   return "SWEEP_OUT";
    case STATE_SWEEP_RETURN:     return "SWEEP_BACK";
    case STATE_WAVE_DRIFT_IDLE:  return "DRIFT_IDLE";
    case STATE_SAFETY_CUTOFF:    return "SAFETY_CUTOFF";
    case STATE_STOPPED:          return "STOPPED";
  }
  return "?";
}

struct Attitude {
  bool  valid;           // fresh, trustworthy sample
  float yaw, pitch, roll;  // degrees (yaw clockwise-positive)
};

struct WaveReading {
  float phase;       // positive while measured tilt is increasing
  float strength;    // normalized filtered wave-like tilt
  bool incoming;
};

static Servo escPort, escStbd;
static bool escReady = false;
static Adafruit_BNO08x bno08x;          // no reset pin
static sh2_SensorValue_t imuEvent;

static Attitude att = {false, 0, 0, 0};
static bool     imuOk = false;          // driver initialised
static uint32_t lastImuSampleMs = 0;
static uint32_t lastImuInitMs = 0;
static float lastYaw = 0.0f;
static float yawRateNorm = 0.0f;
static float filteredWaveTilt = 0.0f;
static float lastFilteredWaveTilt = 0.0f;
static uint32_t lastWaveSampleMs = 0;
static WaveReading wave = {0.0f, 0.0f, false};

static SystemState state = STATE_ARMING;
static float    initialHeading = 0.0f;
static bool     tiltLatched = false;
static uint32_t lastTargetMs = 0;
static uint32_t sweepStartMs = 0;
static bool     sweepInitialized = false;
static int pwmL = ESC_MIN_US, pwmR = ESC_MIN_US;
static uint32_t armStartMs = 0;
static portMUX_TYPE bleMux = portMUX_INITIALIZER_UNLOCKED;
static volatile bool bleConnected = false;
static volatile uint8_t controlMode = BLE_CONTROL_AUTONOMOUS;
static volatile uint8_t manualLeft = 0, manualRight = 0;
static volatile uint32_t manualLeaseMs = 0, lastManualCommandMs = 0;
static volatile bool sweepResetRequested = false;
static NimBLEServer* bleServer = nullptr;
static NimBLECharacteristic* telemetryCharacteristic = nullptr;
static NimBLECharacteristic* cameraCharacteristic = nullptr;
static uint8_t bleSequence = 0;
static uint8_t cameraSequence = 0;
static bool bleReady = false;
static bool statusLedTaskStarted = false;
enum StatusLedMode : uint8_t {
  STATUS_LED_BOOT,
  STATUS_LED_ADVERTISING,
  STATUS_LED_CONNECTED,
  STATUS_LED_ERROR
};
static volatile StatusLedMode statusLedMode = STATUS_LED_BOOT;

// ============================================================================
//  HELPERS
// ============================================================================
static float wrap180(float a) {
  while (a > 180.0f)  a -= 360.0f;
  while (a <= -180.0f) a += 360.0f;
  return a;
}

static uint8_t pwmPercent(int value) {
  return (uint8_t)constrain(
      ((value - ESC_MIN_US) * 100) / (MAX_SAFE_PWM - ESC_MIN_US), 0, 100);
}

static void updateWaveReading(uint32_t now) {
  if (lastWaveSampleMs == 0) {
    lastWaveSampleMs = now;
    return;
  }
  const float dt = fmaxf(0.001f, (now - lastWaveSampleMs) / 1000.0f);
  lastWaveSampleMs = now;

  const float tilt = sqrtf(att.pitch * att.pitch + att.roll * att.roll);
  static float tiltBaseline = 0.0f;
  tiltBaseline += 0.02f * (tilt - tiltBaseline);
  const float transientTilt = fabsf(tilt - tiltBaseline);
  filteredWaveTilt += 0.25f * (transientTilt - filteredWaveTilt);

  wave.phase = constrain(
      (filteredWaveTilt - lastFilteredWaveTilt) / (dt * 30.0f), -1.0f, 1.0f);
  wave.strength = constrain(filteredWaveTilt / 12.0f, 0.0f, 1.0f);
  wave.incoming = wave.strength >= WAVE_COAST_MIN_STRENGTH && wave.phase > 0.12f;
  lastFilteredWaveTilt = filteredWaveTilt;
}

/* Final actuator stage: ONLY place where the ESCs are written.
 * Clamps to [ESC_MIN_US, MAX_SAFE_PWM] so no bug upstream can command
 * full throttle. */
static void writeMotors(int l, int r) {
  if (!escReady) return;
  l = constrain(l, ESC_MIN_US, MAX_SAFE_PWM);
  r = constrain(r, ESC_MIN_US, MAX_SAFE_PWM);
  escPort.writeMicroseconds(l);
  escStbd.writeMicroseconds(r);
  pwmL = l;
  pwmR = r;
}

static bool armEscs() {
  // ESP32Servo defaults to 50 Hz, so avoid reconfiguring both timers here.
  escPort.attach(PIN_ESC_PORT, ESC_MIN_US, 2000);
  if (!escPort.attached()) {
    Serial.println("# ERR ESC: port thruster PWM attach failed");
    return false;
  }
  escPort.writeMicroseconds(ESC_MIN_US);

  escStbd.attach(PIN_ESC_STBD, ESC_MIN_US, 2000);
  if (!escStbd.attached()) {
    Serial.println("# ERR ESC: starboard thruster PWM attach failed");
    return false;
  }
  escStbd.writeMicroseconds(ESC_MIN_US);

  escReady = true;
  writeMotors(ESC_MIN_US, ESC_MIN_US);
  return true;
}

static uint16_t readLe16(const std::string& value, size_t offset) {
  return (uint8_t)value[offset] | ((uint16_t)(uint8_t)value[offset + 1] << 8);
}

class BoatServerCallbacks : public NimBLEServerCallbacks {
  void onConnect(NimBLEServer*, NimBLEConnInfo&) override {
    portENTER_CRITICAL(&bleMux);
    bleConnected = true;
    portEXIT_CRITICAL(&bleMux);
  }

  void onDisconnect(NimBLEServer*, NimBLEConnInfo&, int) override {
    portENTER_CRITICAL(&bleMux);
    bleConnected = false;
    if (controlMode == BLE_CONTROL_MANUAL) {
      controlMode = BLE_CONTROL_STOP;
      manualLeft = 0;
      manualRight = 0;
    }
    portEXIT_CRITICAL(&bleMux);
  }
};

class BoatControlCallbacks : public NimBLECharacteristicCallbacks {
  void onWrite(NimBLECharacteristic* characteristic, NimBLEConnInfo&) override {
    const std::string packet = characteristic->getValue();
    if (packet.size() != BLE_PACKET_HEADER_BYTES + BLE_CONTROL_PAYLOAD_BYTES ||
        (uint8_t)packet[0] != BLE_PACKET_MAGIC ||
        (uint8_t)packet[1] != BLE_PACKET_VERSION ||
        (uint8_t)packet[2] != BLE_PACKET_CONTROL ||
        (uint8_t)packet[4] != BLE_CONTROL_PAYLOAD_BYTES) return;

    const uint8_t requestedMode = (uint8_t)packet[5];
    if (requestedMode > BLE_CONTROL_AUTONOMOUS) return;
    const uint16_t requestedLease = readLe16(packet, 8);
    if (requestedMode == BLE_CONTROL_MANUAL &&
        (requestedLease == 0 || requestedLease > BLE_MANUAL_LEASE_MAX_MS)) return;

    portENTER_CRITICAL(&bleMux);
    if (requestedMode == BLE_CONTROL_AUTONOMOUS && controlMode != BLE_CONTROL_AUTONOMOUS) {
      sweepResetRequested = true;
    }
    controlMode = requestedMode;
    manualLeft = requestedMode == BLE_CONTROL_MANUAL ? (uint8_t)packet[6] : 0;
    manualRight = requestedMode == BLE_CONTROL_MANUAL ? (uint8_t)packet[7] : 0;
    manualLeaseMs = requestedLease;
    lastManualCommandMs = millis();
    portEXIT_CRITICAL(&bleMux);
  }
};

static BoatServerCallbacks serverCallbacks;
static BoatControlCallbacks controlCallbacks;

static bool bleIsConnected() {
  portENTER_CRITICAL(&bleMux);
  const bool connected = bleConnected;
  portEXIT_CRITICAL(&bleMux);
  return connected;
}

static void setStatusLed(bool on) {
  digitalWrite(LED_BUILTIN, on ? LOW : HIGH);
}

static void statusLedTask(void*) {
  bool ledOn = false;
  for (;;) {
    const uint32_t phase = millis() % 1000;
    bool desiredOn = false;
    switch (statusLedMode) {
      case STATUS_LED_BOOT:
        desiredOn = phase < 120;
        break;
      case STATUS_LED_ADVERTISING:
        desiredOn = phase < 250;
        break;
      case STATUS_LED_CONNECTED:
        desiredOn = true;
        break;
      case STATUS_LED_ERROR:
        desiredOn = phase < 100 || (phase >= 200 && phase < 300);
        break;
    }
    if (desiredOn != ledOn) {
      setStatusLed(desiredOn);
      ledOn = desiredOn;
    }
    vTaskDelay(pdMS_TO_TICKS(20));
  }
}

static void updateStatusLed() {
  if (!bleReady) {
    statusLedMode = STATUS_LED_ERROR;
  } else if (bleIsConnected()) {
    statusLedMode = STATUS_LED_CONNECTED;
  } else {
    statusLedMode = STATUS_LED_ADVERTISING;
  }

  if (!statusLedTaskStarted) {
    static uint32_t lastToggleMs = 0;
    static bool ledOn = false;
    const uint32_t now = millis();
    if ((uint32_t)(now - lastToggleMs) >= 400) {
      lastToggleMs = now;
      ledOn = !ledOn;
      setStatusLed(ledOn);
    }
  }
}

static bool beginBle() {
  if (!NimBLEDevice::init("LakeMichSkimmer")) {
    Serial.println("# ERR BLE: NimBLE initialization failed");
    return false;
  }
  NimBLEDevice::setMTU(185);
  bleServer = NimBLEDevice::createServer();
  if (!bleServer) {
    Serial.println("# ERR BLE: could not create GATT server");
    return false;
  }
  bleServer->setCallbacks(&serverCallbacks, false);
  bleServer->advertiseOnDisconnect(true);

  NimBLEService* service = bleServer->createService(BLE_SERVICE_UUID);
  if (!service) {
    Serial.println("# ERR BLE: could not create GATT service");
    return false;
  }
  telemetryCharacteristic = service->createCharacteristic(
      BLE_TELEMETRY_UUID, NIMBLE_PROPERTY::READ | NIMBLE_PROPERTY::NOTIFY);
  cameraCharacteristic = service->createCharacteristic(
      BLE_CAMERA_UUID, NIMBLE_PROPERTY::NOTIFY);
  NimBLECharacteristic* controlCharacteristic = service->createCharacteristic(
      BLE_CONTROL_UUID, NIMBLE_PROPERTY::WRITE | NIMBLE_PROPERTY::WRITE_NR);
  if (!telemetryCharacteristic || !cameraCharacteristic || !controlCharacteristic) {
    Serial.println("# ERR BLE: could not create GATT characteristics");
    return false;
  }
  controlCharacteristic->setCallbacks(&controlCallbacks);
  if (!bleServer->start()) {
    Serial.println("# ERR BLE: could not start GATT server");
    return false;
  }

  NimBLEAdvertising* advertising = NimBLEDevice::getAdvertising();
  if (!advertising) {
    Serial.println("# ERR BLE: advertising is unavailable");
    return false;
  }
  if (!advertising->addServiceUUID(BLE_SERVICE_UUID)) {
    Serial.println("# ERR BLE: could not add boat service to advertising");
    return false;
  }
  advertising->enableScanResponse(true);
  if (!advertising->setName("LakeMichSkimmer")) {
    Serial.println("# ERR BLE: could not set advertised device name");
    return false;
  }
  if (!advertising->start()) {
    Serial.println("# ERR BLE: could not start advertising");
    return false;
  }
  Serial.println("# OK BLE: LakeMichSkimmer binary service ready");
  return true;
}

static uint8_t bleStateValue() {
  switch (state) {
    case STATE_ARMING:           return BLE_STATE_ARMING;
    case STATE_MANUAL:           return BLE_STATE_MANUAL;
    case STATE_VISUAL_INTERCEPT: return BLE_STATE_INTERCEPT;
    case STATE_WAVE_COAST:       return BLE_STATE_WAVE_COAST;
    case STATE_SWEEP_OUTBOUND:   return BLE_STATE_SWEEP_OUTBOUND;
    case STATE_SWEEP_RETURN:     return BLE_STATE_SWEEP_RETURN;
    case STATE_WAVE_DRIFT_IDLE:  return BLE_STATE_DRIFT_IDLE;
    case STATE_SAFETY_CUTOFF:   return BLE_STATE_SAFETY_CUTOFF;
    case STATE_STOPPED:          return BLE_STATE_STOPPED;
  }
  return BLE_STATE_STOPPED;
}

static void writeLe16(uint8_t* out, int16_t value) {
  const uint16_t bits = (uint16_t)value;
  out[0] = (uint8_t)(bits & 0xFF);
  out[1] = (uint8_t)(bits >> 8);
}

static void sendBleTelemetry(uint32_t now) {
  if (!telemetryCharacteristic || !bleIsConnected()) return;

  const VisionResult v = visionRead();
  const bool visFresh = v.valid && ((now - v.stamp_ms) <= VISION_STALE_MS);
  uint8_t packet[BLE_PACKET_HEADER_BYTES + BLE_TELEMETRY_PAYLOAD_BYTES] = {};
  packet[0] = BLE_PACKET_MAGIC;
  packet[1] = BLE_PACKET_VERSION;
  packet[2] = BLE_PACKET_TELEMETRY;
  packet[3] = bleSequence++;
  packet[4] = BLE_TELEMETRY_PAYLOAD_BYTES;

  uint8_t* payload = packet + BLE_PACKET_HEADER_BYTES;
  payload[0] = bleStateValue();
  payload[1] = (visFresh ? 1 : 0) | (att.valid ? 2 : 0) |
               (wave.incoming ? 4 : 0) | (visionCameraOk() ? 8 : 0);
  writeLe16(payload + 2, att.valid ? (int16_t)(att.yaw * 10.0f) : 0);
  payload[4] = att.valid ? (int8_t)constrain((int)att.pitch, -127, 127) : 0;
  payload[5] = att.valid ? (int8_t)constrain((int)att.roll, -127, 127) : 0;
  payload[6] = visFresh
      ? (uint8_t)(int8_t)constrain((int)(v.err_x * 100.0f), -100, 100)
      : 0;
  payload[7] = visFresh
      ? (uint8_t)constrain((int)(v.proximity * 100.0f), 0, 100) : 0;
  payload[8] = visFresh ? (uint8_t)constrain((int)v.confidence, 0, 255) : 0;
  payload[9] = pwmPercent(pwmL);
  payload[10] = pwmPercent(pwmR);
  payload[11] = (uint8_t)constrain((int)(wave.strength * 100.0f), 0, 100);
  payload[12] = 0xFF;  // No battery-voltage sensor is wired in this sketch.

  telemetryCharacteristic->notify(packet, sizeof(packet));
}

static void cameraNotifyTask(void*) {
  uint8_t* jpeg = (uint8_t*)heap_caps_malloc(
      CAMERA_JPEG_MAX_BYTES, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  if (!jpeg) {
    Serial.println("# ERR BLE: could not allocate camera transfer buffer");
    vTaskDelete(nullptr);
    return;
  }

  uint16_t lastFrameId = 0;
  for (;;) {
    if (!cameraCharacteristic || !bleIsConnected()) {
      vTaskDelay(pdMS_TO_TICKS(100));
      continue;
    }

    size_t jpegLength = 0;
    uint16_t frameId = 0;
    if (!visionCopyJpeg(jpeg, CAMERA_JPEG_MAX_BYTES, &jpegLength, &frameId) ||
        frameId == lastFrameId) {
      vTaskDelay(pdMS_TO_TICKS(100));
      continue;
    }

    const uint8_t chunkCount = (uint8_t)(
        (jpegLength + BLE_CAMERA_CHUNK_BYTES - 1) / BLE_CAMERA_CHUNK_BYTES);
    bool sent = true;
    for (uint8_t index = 0; index < chunkCount; index++) {
      if (!bleIsConnected()) {
        sent = false;
        break;
      }
      const size_t offset = (size_t)index * BLE_CAMERA_CHUNK_BYTES;
      const size_t remaining = jpegLength - offset;
      const size_t chunkLength = remaining < BLE_CAMERA_CHUNK_BYTES
          ? remaining : BLE_CAMERA_CHUNK_BYTES;
      uint8_t packet[BLE_PACKET_HEADER_BYTES + 4 + BLE_CAMERA_CHUNK_BYTES];
      packet[0] = BLE_PACKET_MAGIC;
      packet[1] = BLE_PACKET_VERSION;
      packet[2] = BLE_PACKET_CAMERA;
      packet[3] = cameraSequence++;
      packet[4] = (uint8_t)(chunkLength + 4);
      packet[5] = (uint8_t)(frameId & 0xFF);
      packet[6] = (uint8_t)(frameId >> 8);
      packet[7] = index;
      packet[8] = chunkCount;
      memcpy(packet + 9, jpeg + offset, chunkLength);
      cameraCharacteristic->notify(packet, chunkLength + 9);
      vTaskDelay(pdMS_TO_TICKS(3));
    }
    if (sent) lastFrameId = frameId;
  }
}

// ============================================================================
//  IMU (BNO085)
// ============================================================================
static bool enableImuReports() {
  return bno08x.enableReport(SH2_ROTATION_VECTOR, IMU_REPORT_US);
}

static bool initIMU() {
  lastImuInitMs = millis();
  if (!bno08x.begin_I2C(BNO_ADDR, &Wire)) {
    Serial.println("# ERR IMU: BNO085 not found on I2C (0x4A) - continuing without IMU");
    return false;
  }
  if (!enableImuReports()) {
    Serial.println("# ERR IMU: could not enable rotation vector report");
    return false;
  }
  lastImuSampleMs = millis();
  Serial.println("# OK IMU: BNO085 rotation vector @ 50 Hz");
  return true;
}

static void quatToEuler(float w, float x, float y, float z,
                        float &yawCW, float &pitch, float &roll) {
  float sinr = 2.0f * (w * x + y * z);
  float cosr = 1.0f - 2.0f * (x * x + y * y);
  roll = atan2f(sinr, cosr) * RAD_TO_DEG;

  float sinp = 2.0f * (w * y - z * x);
  sinp = constrain(sinp, -1.0f, 1.0f);
  pitch = asinf(sinp) * RAD_TO_DEG;

  float siny = 2.0f * (w * z + x * y);
  float cosy = 1.0f - 2.0f * (y * y + z * z);
  float yawCCW = atan2f(siny, cosy) * RAD_TO_DEG;
  yawCW = wrap180(-yawCCW);              // compass-like: clockwise positive
}

// Poll every loop pass; non-blocking when no report is pending.
static void pollIMU(uint32_t now) {
  if (imuOk) {
    if (bno08x.wasReset()) enableImuReports();
    while (bno08x.getSensorEvent(&imuEvent)) {
      if (imuEvent.sensorId == SH2_ROTATION_VECTOR) {
        quatToEuler(imuEvent.un.rotationVector.real, imuEvent.un.rotationVector.i,
                    imuEvent.un.rotationVector.j,    imuEvent.un.rotationVector.k,
                    att.yaw, att.pitch, att.roll);
        const uint32_t sampleAgeMs = now - lastImuSampleMs;
        if (sampleAgeMs > 0) {
          const float yawRate = wrap180(att.yaw - lastYaw) /
                                (sampleAgeMs / 1000.0f);
          yawRateNorm = constrain(yawRate / 180.0f, -1.0f, 1.0f);
        }
        lastYaw = att.yaw;
        lastImuSampleMs = now;
        updateWaveReading(now);
      }
    }
    uint32_t age = now - lastImuSampleMs;
    att.valid = (age <= IMU_STALE_MS);
    if (!att.valid) {
      yawRateNorm = 0.0f;
      wave.phase = 0.0f;
      wave.strength = 0.0f;
      wave.incoming = false;
    }
    if (age > 2000) {                    // dead sensor -> schedule re-init
      imuOk = false;
      att.valid = false;
      Serial.println("# ERR IMU: data timeout, will retry init");
    }
  } else {
    att.valid = false;
    // Retry only when not actively intercepting (init blocks for a short time)
    if (!DEBUG_SKIP_IMU && state != STATE_VISUAL_INTERCEPT && (now - lastImuInitMs) >= IMU_REINIT_MS) {
      imuOk = initIMU();
    }
  }
}

// ============================================================================
//  GUIDANCE STATE MACHINE  (20 Hz)
// ============================================================================
static void controlTick(uint32_t now) {
  if (!escReady) {
    state = STATE_STOPPED;
    return;
  }

  VisionResult v = visionRead();
  const bool visFresh   = v.valid && ((now - v.stamp_ms) <= VISION_STALE_MS);
  const bool targetSeen = visFresh && (v.confidence > VISION_CONF_THRESHOLD);

  // ---- Pitch/roll cutoff (capsized or lifted out of water) -----------------
  if (att.valid) {
    float ap = fabsf(att.pitch), ar = fabsf(att.roll);
    if (ap > TILT_CUTOFF_DEG || ar > TILT_CUTOFF_DEG) tiltLatched = true;
    else if (ap < TILT_RELEASE_DEG && ar < TILT_RELEASE_DEG) tiltLatched = false;
  }
  if (tiltLatched) {
    state = STATE_SAFETY_CUTOFF;
    writeMotors(ESC_MIN_US, ESC_MIN_US);
    return;
  }

  // ---- 1. ARMING -----------------------------------------------------------
  if ((now - armStartMs) < ARMING_TIME_MS) {
    state = STATE_ARMING;
    if (att.valid) {
      initialHeading = att.yaw;
    }
    writeMotors(ESC_MIN_US, ESC_MIN_US);
    return;
  }

  uint8_t mode, leftPercent, rightPercent;
  uint32_t leaseMs, lastCommandMs;
  bool resetSweep;
  portENTER_CRITICAL(&bleMux);
  mode = controlMode;
  leftPercent = manualLeft;
  rightPercent = manualRight;
  leaseMs = manualLeaseMs;
  lastCommandMs = lastManualCommandMs;
  resetSweep = sweepResetRequested;
  sweepResetRequested = false;
  if (mode == BLE_CONTROL_MANUAL &&
      (!bleConnected || leaseMs == 0 || (now - lastCommandMs) > leaseMs)) {
    controlMode = BLE_CONTROL_STOP;
    manualLeft = 0;
    manualRight = 0;
    mode = BLE_CONTROL_STOP;
  }
  portEXIT_CRITICAL(&bleMux);
  if (resetSweep) {
    sweepInitialized = false;
    sweepStartMs = 0;
  }

  if (mode == BLE_CONTROL_STOP) {
    state = STATE_STOPPED;
    writeMotors(ESC_MIN_US, ESC_MIN_US);
    return;
  }
  if (mode == BLE_CONTROL_MANUAL) {
    state = STATE_MANUAL;
    const int left = ESC_MIN_US +
        ((MAX_SAFE_PWM - ESC_MIN_US) * leftPercent) / 100;
    const int right = ESC_MIN_US +
        ((MAX_SAFE_PWM - ESC_MIN_US) * rightPercent) / 100;
    writeMotors(left, right);
    return;
  }

  if (!sweepInitialized && att.valid) {
    sweepStartMs = now;
    initialHeading = att.yaw;
    sweepInitialized = true;
  }

  static float heldErrX = 0.0f;
  static float heldProximity = 0.0f;
  if (targetSeen) {
    lastTargetMs = now;
    heldErrX = v.err_x;
    heldProximity = v.proximity;
  }
  const bool holding = !targetSeen && lastTargetMs != 0 &&
                       (now - lastTargetMs) <= LOST_TARGET_HOLD_MS;

  if (targetSeen || holding) {
    const uint32_t sweepElapsed = sweepInitialized ? now - sweepStartMs : 0;
    const bool returnMode = sweepElapsed >= SWEEP_OUTBOUND_MS;
    const float homeError = (returnMode && att.valid)
        ? wrap180(wrap180(initialHeading + 180.0f) - att.yaw) / 180.0f
        : 0.0f;
    const float observation[10] = {
        targetSeen ? v.err_x : heldErrX,
        targetSeen ? v.proximity : heldProximity,
        targetSeen ? 1.0f : 0.0f,
        att.valid ? yawRateNorm : 0.0f,
        homeError,
        (float)pwmPercent(pwmL) / 100.0f,
        (float)pwmPercent(pwmR) / 100.0f,
        att.valid ? wave.phase : 0.0f,
        att.valid ? wave.strength : 0.0f,
        returnMode ? 1.0f : 0.0f
    };
    float throttle[2] = {0.0f, 0.0f};
    run_rl_policy(observation, throttle);

    int left = ESC_MIN_US + (int)(constrain(throttle[0], 0.0f, 1.0f) *
                                  (MAX_SAFE_PWM - ESC_MIN_US));
    int right = ESC_MIN_US + (int)(constrain(throttle[1], 0.0f, 1.0f) *
                                   (MAX_SAFE_PWM - ESC_MIN_US));
    if (returnMode && att.valid) {
      const int base = (left + right) / 2;
      const float desiredHeading = wrap180(initialHeading + 180.0f);
      const float yawError = wrap180(desiredHeading - att.yaw);
      const int differential = (int)constrain(
          KP_YAW * yawError, -120.0f, 120.0f);
      left = base + differential;
      right = base - differential;
    }
    if (att.valid && wave.incoming) {
      const int differential = (left - right) / 2;
      left = WAVE_COAST_US + differential;
      right = WAVE_COAST_US - differential;
      state = STATE_WAVE_COAST;
    } else {
      state = STATE_VISUAL_INTERCEPT;
    }
    writeMotors(left, right);
    return;
  }

  if (!sweepInitialized || !att.valid) {
    state = STATE_WAVE_DRIFT_IDLE;
    writeMotors(ESC_MIN_US, ESC_MIN_US);
    return;
  }

  const uint32_t sweepElapsed = now - sweepStartMs;
  if (sweepElapsed < SWEEP_OUTBOUND_MS + SWEEP_RETURN_MS) {
    const bool returnMode = sweepElapsed >= SWEEP_OUTBOUND_MS;
    const float desiredHeading = returnMode
        ? wrap180(initialHeading + 180.0f)
        : initialHeading;
    const float yawError = wrap180(desiredHeading - att.yaw);
    const int differential = (int)constrain(
        KP_YAW * yawError, -120.0f, 120.0f);
    int base = wave.incoming ? WAVE_COAST_US : SWEEP_THROTTLE_US;
    if (returnMode) {
      state = STATE_SWEEP_RETURN;
    } else {
      state = STATE_SWEEP_OUTBOUND;
    }
    writeMotors(base + differential, base - differential);
    return;
  }

  state = STATE_WAVE_DRIFT_IDLE;
  writeMotors(ESC_MIN_US, ESC_MIN_US);
}

// ============================================================================
//  TELEMETRY (10 Hz)
//  TLM|STATE|YAW|PITCH|ROLL|TARGET_X|CONF|PWM_L|PWM_R
// ============================================================================
static void fmtAngle(char* out, size_t n, float v, bool ok) {
  if (ok) snprintf(out, n, "%.1f", v);
  else    snprintf(out, n, "NA");
}

static void printTelemetry(uint32_t now) {
  VisionResult v = visionRead();
  bool visFresh = v.valid && ((now - v.stamp_ms) <= VISION_STALE_MS);
  int tx = visFresh ? v.target_x : -1;
  unsigned conf = visFresh ? (unsigned)v.confidence : 0;

  char y[12], p[12], r[12];
  fmtAngle(y, sizeof(y), att.yaw,   att.valid);
  fmtAngle(p, sizeof(p), att.pitch, att.valid);
  fmtAngle(r, sizeof(r), att.roll,  att.valid);

  Serial.printf("TLM|%s|%s|%s|%s|%d|%u|%d|%d\n",
                stateName(state), y, p, r, tx, conf, pwmL, pwmR);
}

// ============================================================================
//  SETUP / LOOP
// ============================================================================
void setup() {
  Serial.begin(115200);

  pinMode(LED_BUILTIN, OUTPUT);
  setStatusLed(false);
  statusLedTaskStarted = xTaskCreatePinnedToCore(
      statusLedTask, "status-led", 2048, nullptr, 1, nullptr, 0) == pdPASS;
  if (!statusLedTaskStarted) {
    setStatusLed(true);
    Serial.println("# ERR BOOT: could not start status LED task");
  }
  Serial.println("# BOOT: serial ready; status LED should blink during startup");

  // Arm each ESC as soon as its PWM channel is attached.
  const uint32_t escAttachStartedUs = micros();
  escReady = armEscs();
  Serial.printf("# BOOT: ESC attach/setup took %lu us\n",
                (unsigned long)(micros() - escAttachStartedUs));

  Serial.printf("# BOOT 1/5: ESCs %s at 1000us\n",
                escReady ? "armed" : "not ready; outputs held safe");
  Serial.println("# TLM|STATE|YAW|PITCH|ROLL|TARGET_X|CONF|PWM_L|PWM_R");

  // Start BLE before optional sensors so the controller can connect even if
  // the IMU or camera is absent or slow to initialize.
  Serial.println("# BOOT 2/5: starting BLE...");
  bleReady = beginBle();
  statusLedMode = bleReady ? STATUS_LED_ADVERTISING : STATUS_LED_ERROR;

  // 2) IMU (failure is non-fatal)
#if DEBUG_SKIP_IMU
  Serial.println("# BOOT 3/5: IMU SKIPPED (DEBUG_SKIP_IMU)");
  imuOk = false;
  lastImuInitMs = millis();
#else
  Serial.println("# BOOT 3/5: starting IMU...");
  Wire.begin(PIN_I2C_SDA, PIN_I2C_SCL);
  Wire.setClock(400000);
  Wire.setTimeOut(50);
  imuOk = initIMU();
#endif

  // 3) Vision on core 0 (camera init happens inside the task, non-fatal)
#if DEBUG_SKIP_CAMERA
  Serial.println("# BOOT 4/5: CAMERA SKIPPED (DEBUG_SKIP_CAMERA)");
#else
  Serial.println("# BOOT 4/5: starting vision task...");
  visionBegin();
#endif

  if (bleReady && xTaskCreatePinnedToCore(
          cameraNotifyTask, "ble-camera", CAMERA_TASK_STACK,
          nullptr, 1, nullptr, 0) != pdPASS) {
    Serial.println("# ERR BLE: could not start camera notify task");
  }

  armStartMs = millis();
  Serial.println("# BOOT 5/5: setup complete, entering loop");
}

void loop() {
  static uint32_t nextControl = 0;
  static uint32_t nextTelemetry = 0;
  const uint32_t now = millis();

  updateStatusLed();
  pollIMU(now);

  if (nextControl == 0) {               // first pass: schedule from now
    nextControl = now;
    nextTelemetry = now;
  }

  if ((int32_t)(now - nextControl) >= 0) {
    nextControl += CONTROL_PERIOD_MS;
    if ((int32_t)(now - nextControl) > 0) nextControl = now + CONTROL_PERIOD_MS;  // resync
    controlTick(now);
  }

  if ((int32_t)(now - nextTelemetry) >= 0) {
    nextTelemetry += TELEMETRY_PERIOD_MS;
    if ((int32_t)(now - nextTelemetry) > 0) nextTelemetry = now + TELEMETRY_PERIOD_MS;
    printTelemetry(now);
    sendBleTelemetry(now);
  }

  delay(1);
}