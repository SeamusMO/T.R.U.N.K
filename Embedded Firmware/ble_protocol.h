#pragma once

#include <Arduino.h>

static const uint8_t BLE_PACKET_MAGIC = 0xB7;
static const uint8_t BLE_PACKET_VERSION = 1;
static const size_t BLE_PACKET_HEADER_BYTES = 5;

enum BlePacketType : uint8_t {
  BLE_PACKET_TELEMETRY = 1,
  BLE_PACKET_CONTROL = 2,
  BLE_PACKET_CAMERA = 3
};

enum BleControlMode : uint8_t {
  BLE_CONTROL_STOP = 0,
  BLE_CONTROL_MANUAL = 1,
  BLE_CONTROL_AUTONOMOUS = 2
};

enum BleSystemState : uint8_t {
  BLE_STATE_ARMING = 0,
  BLE_STATE_MANUAL = 1,
  BLE_STATE_INTERCEPT = 2,
  BLE_STATE_WAVE_COAST = 3,
  BLE_STATE_SWEEP_OUTBOUND = 4,
  BLE_STATE_SWEEP_RETURN = 5,
  BLE_STATE_DRIFT_IDLE = 6,
  BLE_STATE_SAFETY_CUTOFF = 7,
  BLE_STATE_STOPPED = 8
};

static const char BLE_SERVICE_UUID[] = "0000ffe0-0000-1000-8000-00805f9b34fb";
static const char BLE_TELEMETRY_UUID[] = "0000ffe1-0000-1000-8000-00805f9b34fb";
static const char BLE_CAMERA_UUID[] = "0000ffe2-0000-1000-8000-00805f9b34fb";
static const char BLE_CONTROL_UUID[] = "0000ffe3-0000-1000-8000-00805f9b34fb";

static const size_t BLE_TELEMETRY_PAYLOAD_BYTES = 13;
static const size_t BLE_CONTROL_PAYLOAD_BYTES = 5;
static const size_t BLE_CAMERA_CHUNK_BYTES = 160;
static const uint32_t BLE_MANUAL_LEASE_MAX_MS = 1000;

