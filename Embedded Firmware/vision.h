#pragma once
/*
 * vision.h - public interface of the camera / target-tracking module.
 *
 * NOTE: esp_camera.h and Adafruit_Sensor.h (pulled in by Adafruit_BNO08x)
 * both define `sensor_t` and cannot be included in the same translation
 * unit. All camera code therefore lives in vision.cpp; main.ino only sees
 * this header.
 */
#include <Arduino.h>

// ---- Vision tunables --------------------------------------------------------
#define VISION_Y_MIN          8      // leave a small sky-glare margin
#define VISION_Y_MAX          120    // exclusive
#define VISION_CONF_THRESHOLD 12     // min detected pixels to count as a target
#define VISION_STALE_MS       250    // vision result older than this is ignored
#define LOST_TARGET_HOLD_MS   300    // keep steering on last err briefly after loss
                                     // (wave dip-out); set 0 to disable
#define SAT_MIN               140    // 0..255, warm-colour saturation floor
#define VAL_MIN               120    // 0..255, warm-colour brightness floor
#define ENABLE_WHITE_DETECT   1      // also track very bright, unsaturated blobs
#define WHITE_LUMA_MIN        210    // 0..255
#define WHITE_SAT_MAX         55     // 0..255
#define CAMERA_JPEG_MAX_BYTES 8192
#define RGB565_BYTE_SWAP      0      // set 1 if reds look like blues in testing
#define CAM_VFLIP             1      // rotate the upside-down camera image 180°
#define CAM_HMIRROR           1
#define CAM_RETRY_MS          10000
#define USE_EDGE_IMPULSE      0      // 1 -> call detectTargetModel() instead of blob

struct VisionResult {
  bool     valid;        // a frame was processed
  int      target_x;     // 0..159, -1 when nothing found
  int      target_y;     // bottom of the detected blob, 0..119
  float    err_x;        // -1.0 (left) .. +1.0 (right), 0.0 = centre
  float    proximity;    // 0 = top/far, 1 = bottom/near; not calibrated meters
  uint32_t confidence;   // matching pixel count (area)
  uint32_t stamp_ms;
};

void         visionBegin();      // starts the vision task on core 0
VisionResult visionRead();       // thread-safe copy of the latest result
bool         visionCameraOk();   // true once the camera initialised
bool         visionCopyJpeg(uint8_t* out, size_t capacity, size_t* length,
                            uint16_t* frameId);