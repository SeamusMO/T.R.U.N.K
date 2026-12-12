/*
 * vision.cpp - OV2640 capture + colour/contrast blob centroid tracker.
 * Do NOT include Adafruit_Sensor / Adafruit_BNO08x here (sensor_t clash).
 */
#include "vision.h"
#include "esp_camera.h"
#include "esp_heap_caps.h"
#include <freertos/FreeRTOS.h>
#include <freertos/semphr.h>

// XIAO ESP32S3 Sense OV2640 pins
#define CAM_PIN_PWDN   -1
#define CAM_PIN_RESET  -1
#define CAM_PIN_XCLK   10
#define CAM_PIN_SIOD   40
#define CAM_PIN_SIOC   39
#define CAM_PIN_Y9     48
#define CAM_PIN_Y8     11
#define CAM_PIN_Y7     12
#define CAM_PIN_Y6     14
#define CAM_PIN_Y5     16
#define CAM_PIN_Y4     18
#define CAM_PIN_Y3     17
#define CAM_PIN_Y2     15
#define CAM_PIN_VSYNC  38
#define CAM_PIN_HREF   47
#define CAM_PIN_PCLK   13

static VisionResult visionShared = {false, -1, -1, 0.0f, 0.0f, 0, 0};
static portMUX_TYPE visionMux = portMUX_INITIALIZER_UNLOCKED;
static volatile bool camOk = false;
static SemaphoreHandle_t jpegMutex = nullptr;
static uint8_t* latestJpeg = nullptr;
static size_t latestJpegLength = 0;
static uint16_t latestFrameId = 0;
static uint32_t lastJpegCaptureMs = 0;

#define JPEG_CAPTURE_INTERVAL_MS 500
#define JPEG_QUALITY             16
#define VISION_MAX_BLOB_PIXELS   2500

static uint8_t* pixelMask = nullptr;
static uint16_t* componentQueue = nullptr;
static size_t detectorPixelCapacity = 0;

// ---------------------------------------------------------------------------
static bool initCamera() {
  camera_config_t cfg = {};
  // XCLK uses LEDC timer 3 / channel 7 so it stays clear of the ESC PWM
  // (ESP32Servo allocates from timer 0 / channel 0 upward).
  cfg.ledc_timer   = LEDC_TIMER_3;
  cfg.ledc_channel = LEDC_CHANNEL_7;
  cfg.pin_d0 = CAM_PIN_Y2;  cfg.pin_d1 = CAM_PIN_Y3;
  cfg.pin_d2 = CAM_PIN_Y4;  cfg.pin_d3 = CAM_PIN_Y5;
  cfg.pin_d4 = CAM_PIN_Y6;  cfg.pin_d5 = CAM_PIN_Y7;
  cfg.pin_d6 = CAM_PIN_Y8;  cfg.pin_d7 = CAM_PIN_Y9;
  cfg.pin_xclk  = CAM_PIN_XCLK;
  cfg.pin_pclk  = CAM_PIN_PCLK;
  cfg.pin_vsync = CAM_PIN_VSYNC;
  cfg.pin_href  = CAM_PIN_HREF;
  cfg.pin_sccb_sda = CAM_PIN_SIOD;
  cfg.pin_sccb_scl = CAM_PIN_SIOC;
  cfg.pin_pwdn  = CAM_PIN_PWDN;
  cfg.pin_reset = CAM_PIN_RESET;
  cfg.xclk_freq_hz = 20000000;
  cfg.pixel_format = PIXFORMAT_RGB565;
  cfg.frame_size   = FRAMESIZE_QQVGA;          // 160x120
  cfg.jpeg_quality = 12;                       // unused for RGB565
  cfg.fb_count     = 2;
  cfg.fb_location  = CAMERA_FB_IN_PSRAM;
  cfg.grab_mode    = CAMERA_GRAB_LATEST;

  esp_err_t err = esp_camera_init(&cfg);
  if (err != ESP_OK) {
    Serial.printf("# ERR CAM: init failed 0x%x - vision disabled, will retry\n", err);
    return false;
  }
  sensor_t* s = esp_camera_sensor_get();
  if (s) {
    s->set_vflip(s, CAM_VFLIP);
    s->set_hmirror(s, CAM_HMIRROR);
  }
  Serial.println("# OK CAM: OV2640 QQVGA RGB565, 2 fb in PSRAM, grab-latest");
  return true;
}

#if USE_EDGE_IMPULSE
/* Drop-in hook: run the quantized FOMO / COCO model on `fb` and fill `out`
 * (target_x, err_x, confidence). Return true if a frame was processed. */
static bool detectTargetModel(const camera_fb_t* fb, VisionResult& out) {
  (void)fb; (void)out;
  return false;   // TODO: run_classifier() on fb->buf and fill `out`
}
#endif

static bool ensureDetectorMemory(size_t pixels) {
  if (pixels > UINT16_MAX) return false;
  if (pixels <= detectorPixelCapacity) return true;

  uint8_t* newMask = (uint8_t*)heap_caps_malloc(
      pixels, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  uint16_t* newQueue = (uint16_t*)heap_caps_malloc(
      pixels * sizeof(uint16_t), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  if (!newMask || !newQueue) {
    heap_caps_free(newMask);
    heap_caps_free(newQueue);
    return false;
  }

  heap_caps_free(pixelMask);
  heap_caps_free(componentQueue);
  pixelMask = newMask;
  componentQueue = newQueue;
  detectorPixelCapacity = pixels;
  return true;
}

/* Find compact warm-colour and bright-white connected components in RGB565. */
static bool detectTargetBlob(const camera_fb_t* fb, VisionResult& out) {
  out.valid = true;
  out.target_x = -1;
  out.target_y = -1;
  out.err_x = 0.0f;
  out.proximity = 0.0f;
  out.confidence = 0;

  if (fb->format != PIXFORMAT_RGB565 || fb->width < 2) return false;

  const int w = fb->width;
  const int h = fb->height;
  const int y0 = min((int)VISION_Y_MIN, h);
  const int y1 = min((int)VISION_Y_MAX, h);
  const size_t pixels = (size_t)w * h;
  if (y1 <= y0 || !ensureDetectorMemory(pixels)) return false;
  memset(pixelMask, 0, pixels);
  const uint8_t* buf = fb->buf;

  for (int y = y0; y < y1; y++) {
    const uint8_t* row = buf + (size_t)y * w * 2;
    for (int x = 0; x < w; x++) {
#if RGB565_BYTE_SWAP
      uint16_t p = ((uint16_t)row[2 * x + 1] << 8) | row[2 * x];
#else
      uint16_t p = ((uint16_t)row[2 * x] << 8) | row[2 * x + 1];
#endif
      int r = ((p >> 11) & 0x1F) << 3;
      int g = ((p >> 5)  & 0x3F) << 2;
      int b = (p & 0x1F) << 3;

      int mx = max(r, max(g, b));
      int mn = min(r, min(g, b));
      int sat = mx ? ((mx - mn) * 255) / mx : 0;

      uint32_t weight = 0;
      // Warm, saturated, bright (red / orange / yellow): red dominant,
      // blue not above green (rejects magenta, blue water, grey).
      if (r == mx && mx >= VAL_MIN && sat >= SAT_MIN && b <= g + 24) {
        weight = (uint32_t)sat;
      }
#if ENABLE_WHITE_DETECT
      else {
        int luma = (77 * r + 150 * g + 29 * b) >> 8;
        if (luma >= WHITE_LUMA_MIN && sat <= WHITE_SAT_MAX) weight = 1;
      }
#endif
      if (weight) pixelMask[(size_t)y * w + x] = 1;
    }
  }

  float bestScore = 0.0f;
  for (int y = y0; y < y1; y++) {
    for (int x = 0; x < w; x++) {
      const size_t start = (size_t)y * w + x;
      if (!pixelMask[start]) continue;

      size_t head = 0, tail = 0;
      pixelMask[start] = 0;
      componentQueue[tail++] = (uint16_t)start;
      uint32_t sumX = 0;
      int minX = x, maxX = x, minY = y, maxY = y;

      while (head < tail) {
        const uint16_t index = componentQueue[head++];
        const int currentX = index % w;
        const int currentY = index / w;
        sumX += currentX;
        minX = min(minX, currentX);
        maxX = max(maxX, currentX);
        minY = min(minY, currentY);
        maxY = max(maxY, currentY);

        for (int neighborY = max(y0, currentY - 1);
             neighborY <= min(y1 - 1, currentY + 1); neighborY++) {
          for (int neighborX = max(0, currentX - 1);
               neighborX <= min(w - 1, currentX + 1); neighborX++) {
            const size_t neighbor = (size_t)neighborY * w + neighborX;
            if (pixelMask[neighbor]) {
              pixelMask[neighbor] = 0;
              componentQueue[tail++] = (uint16_t)neighbor;
            }
          }
        }
      }

      const int boxWidth = maxX - minX + 1;
      const int boxHeight = maxY - minY + 1;
      const uint32_t boxArea = (uint32_t)boxWidth * boxHeight;
      if (tail < VISION_CONF_THRESHOLD || tail > VISION_MAX_BLOB_PIXELS ||
          boxWidth < 2 || boxHeight < 2 ||
          (float)tail / boxArea < 0.12f) continue;

      const float cx = (float)sumX / tail;
      const float half = (w - 1) * 0.5f;
      const float proximity = constrain(
          (float)(maxY - y0) / (float)max(1, y1 - y0 - 1), 0.0f, 1.0f);
      const float score = tail * (0.5f + proximity);
      if (score <= bestScore) continue;

      bestScore = score;
      out.target_x = constrain((int)(cx + 0.5f), 0, w - 1);
      out.target_y = maxY;
      out.err_x = constrain((cx - half) / half, -1.0f, 1.0f);
      out.proximity = proximity;
      out.confidence = tail;
    }
  }
  return true;
}

static void publishCameraFrame(camera_fb_t* fb) {
  const uint32_t now = millis();
  if (!jpegMutex || (now - lastJpegCaptureMs) < JPEG_CAPTURE_INTERVAL_MS) return;
  lastJpegCaptureMs = now;

  uint8_t* encoded = nullptr;
  size_t encodedLength = 0;
  if (!frame2jpg(fb, JPEG_QUALITY, &encoded, &encodedLength) ||
      !encoded || encodedLength > CAMERA_JPEG_MAX_BYTES) {
    free(encoded);
    return;
  }

  uint8_t* replacement = (uint8_t*)heap_caps_malloc(
      encodedLength, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  if (!replacement) {
    free(encoded);
    return;
  }
  memcpy(replacement, encoded, encodedLength);
  free(encoded);

  if (xSemaphoreTake(jpegMutex, pdMS_TO_TICKS(20)) == pdTRUE) {
    uint8_t* previous = latestJpeg;
    latestJpeg = replacement;
    latestJpegLength = encodedLength;
    latestFrameId++;
    xSemaphoreGive(jpegMutex);
    heap_caps_free(previous);
  } else {
    heap_caps_free(replacement);
  }
}

/* Grab a frame, analyse it, ALWAYS return the frame buffer. */
static bool detectTarget(VisionResult& out) {
  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) return false;

  bool ok;
#if USE_EDGE_IMPULSE
  ok = detectTargetModel(fb, out);
#else
  ok = detectTargetBlob(fb, out);
#endif

  publishCameraFrame(fb);
  esp_camera_fb_return(fb);                 // never leak PSRAM frame buffers
  out.stamp_ms = millis();
  return ok;
}

static void publishVision(const VisionResult& r) {
  portENTER_CRITICAL(&visionMux);
  visionShared = r;
  portEXIT_CRITICAL(&visionMux);
}

// Runs on core 0 so camera frame waits never stall IMU / PWM / FSM on core 1.
static void visionTask(void*) {
  uint32_t nextTry = 0;
  uint8_t  failCount = 0;
  bool     cam = false;

  for (;;) {
    if (!cam) {
      camOk = false;
      if ((int32_t)(millis() - nextTry) >= 0) {
        cam = initCamera();
        camOk = cam;
        failCount = 0;
        nextTry = millis() + CAM_RETRY_MS;
      }
      VisionResult none = {false, -1, -1, 0.0f, 0.0f, 0, millis()};
      publishVision(none);
      vTaskDelay(pdMS_TO_TICKS(100));
      continue;
    }

    VisionResult r = {false, -1, -1, 0.0f, 0.0f, 0, millis()};
    if (detectTarget(r)) {
      failCount = 0;
      publishVision(r);
    } else if (++failCount >= 10) {
      Serial.println("# ERR CAM: frame grab failing, re-initialising");
      esp_camera_deinit();
      cam = false;
      camOk = false;
    }
    vTaskDelay(1);                           // yield to idle task / watchdog
  }
}

// ---------------------------------------------------------------------------
void visionBegin() {
  jpegMutex = xSemaphoreCreateMutex();
  xTaskCreatePinnedToCore(visionTask, "vision", 8192, nullptr, 1, nullptr, 0);
}

VisionResult visionRead() {
  VisionResult r;
  portENTER_CRITICAL(&visionMux);
  r = visionShared;
  portEXIT_CRITICAL(&visionMux);
  return r;
}

bool visionCameraOk() { return camOk; }

bool visionCopyJpeg(uint8_t* out, size_t capacity, size_t* length,
                    uint16_t* frameId) {
  if (!out || !length || !jpegMutex) return false;
  if (xSemaphoreTake(jpegMutex, pdMS_TO_TICKS(20)) != pdTRUE) return false;
  const bool available = latestJpeg && latestJpegLength <= capacity;
  if (available) {
    memcpy(out, latestJpeg, latestJpegLength);
    *length = latestJpegLength;
    if (frameId) *frameId = latestFrameId;
  }
  xSemaphoreGive(jpegMutex);
  return available;
}