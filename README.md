# T.R.U.N.K. — Trash Remover & Unmanned Navigation Kraft

**A low-power, differential-drive trash skimmer that rides Lake Michigan's wave drift and only fires its thrusters to intercept debris.**

T.R.U.N.K. is a boogie-board-hulled autonomous surface vessel (USV). A camera spots floating debris, a small reinforcement-learning policy steers two forward-only brushless thrusters toward it, and a passive bow net does the collecting. The rest of the time the motors sit at 0 W and the boat drifts.

| | |
|---|---|
| **Hull** | Buoyant foam boogie board, passive bow/side debris net, no conveyors or pumps |
| **Compute** | Seeed XIAO ESP32-S3 Sense (OV2640 camera, PSRAM) |
| **Attitude** | Adafruit BNO085 9-DOF IMU (I²C `0x4A`) |
| **Propulsion** | 2× 1000KV brushless pods on EMAX SimonK 30A ESCs, forward-only |
| **Control** | On-board PPO policy (10→32→32→2 MLP) plus a safety-gated state machine |
| **Link** | BLE (NimBLE) to a Flutter companion app: live camera, telemetry, manual drive |

---

## Why

Ocean-style skimmers fail on freshwater lakes. Freshwater is about 2.5% less buoyant than seawater (1.000 vs 1.025 g/cm³), there are no steady tidal currents, and short-period wind chop punishes heavy battery-dense hulls and traps plastic against breakwaters and marina walls. Continuous-thrust designs burn energy fighting the same drift that could be carrying debris to them.

T.R.U.N.K. inverts that: **drift by default, thrust only when there is something to catch.**

## Repository layout

The paths below are the ones the code expects (see `default_weights_path()` in `policy.py` and the export step in `train_and_export.py`). Adjust if your checkout differs.

```
.
├── LakeMichCleaner/                 # Training + desktop simulation
│   ├── boogie_env.py                # Gymnasium training environment
│   ├── train_and_export.py          # PPO training -> policy_weights.h
│   ├── policy_weights.h             # Exported weights (generated)
│   ├── tests/test_boogie_env.py
│   └── boat_simulation/             # Tk desktop sim of the exported policy
│       ├── app.py                   # Dashboard UI (entry point)
│       ├── simulation.py            # 2D boat physics, sensors, obstacles
│       ├── policy.py                # Parses the C header, runs the MLP in NumPy
│       ├── requirements.txt
│       └── tests/test_simulation.py
├── Embedded Firmware/               # Firmware sketch folder
│   ├── T_R_U_N_K.ino                # Main sketch: FSM, IMU, ESCs, BLE
│   ├── vision.h / vision.cpp        # Camera + blob tracker (runs on core 0)
│   ├── ble_protocol.h               # Binary BLE protocol
│   └── policy_weights.h             # Same export, copied here by the trainer
└── boat_controller_app/             # Flutter companion app
    └── lib/
        ├── main.dart                # Dashboard UI
        ├── ble_protocol.dart        # Packet encode/decode, camera reassembly
        └── boat_ble_service.dart    # Scan / connect / notify / write
```

## How it works

### 1. Perception (`vision.cpp`)
The OV2640 runs at QQVGA (160×120) RGB565 on **core 0**, so camera waits never stall the control loop on core 1. Each frame is thresholded for:

- **warm, saturated, bright pixels** (red/orange/yellow), and
- optionally **very bright, unsaturated pixels** (white).

Connected components are found with a BFS flood fill, filtered by size and fill ratio, and scored by area weighted toward the bottom of the frame (closer). The winner becomes the target: `err_x` (−1 left … +1 right), `proximity` (0 far … 1 near), and `confidence` (pixel count). A JPEG snapshot is encoded about every 500 ms for the app. There is a stubbed hook (`USE_EDGE_IMPULSE`) for swapping in a FOMO/COCO model later.

### 2. Policy (`boogie_env.py`, `train_and_export.py`)
The policy sees 10 normalized floats at 10 Hz in training:

| # | Input | Source on the boat |
|---|---|---|
| 0 | Target steering error | camera `err_x` |
| 1 | Target proximity | camera blob position |
| 2 | Target visible | camera confidence |
| 3 | Yaw rate | BNO085 |
| 4 | Home heading error (return mode only) | BNO085 heading vs. launch heading + 180° |
| 5–6 | Previous left / right throttle | last commanded PWM |
| 7 | Wave phase | IMU tilt derivative |
| 8 | Wave strength | filtered IMU tilt |
| 9 | Return mode flag | outbound timer |

It outputs `[left, right]` throttle in `[0, 1]` (forward-only ESCs). Training uses PPO (Stable-Baselines3, 8 parallel envs, 400k steps, `tanh` 32×32 actor) with heavy domain randomization: drag, thrust and turn gains, per-motor bias (±15% for prop asymmetry), wave period/phase/strength, and flow direction. Reward is progress toward the nearest target or home, +10 per item netted, +15 for returning home, minus small penalties for off-center targets, throttle changes, and energy use.

`train_and_export.py` writes a dependency-free C++ inference function (`run_rl_policy`) plus the weight arrays into `policy_weights.h`, for both the simulator and the firmware.

### 3. Guidance state machine (`T_R_U_N_K.ino`, 20 Hz)

| State | What it does |
|---|---|
| `ARMING` | 3 s at 1000 µs while ESCs arm and launch heading is captured |
| `MANUAL` | Hold-to-run commands from the app, protected by a lease timeout |
| `INTERCEPT` | Target in view: run the RL policy |
| `WAVE_COAST` | Incoming swell detected: throttle drops to a coast level, steering kept |
| `SWEEP_OUTBOUND` / `SWEEP_RETURN` | No target: low-throttle heading-hold out, then back on the reciprocal heading (45 s each, time-based) |
| `DRIFT_IDLE` | Nothing to do or IMU invalid: motors at idle, ride the drift |
| `SAFETY_CUTOFF` | Pitch or roll > 45° (capsized or lifted out of water): motors off, releases below 40° |
| `STOPPED` | Commanded stop, or ESCs failed to attach |

Brief target dropouts (wave dips) are bridged with a 300 ms hold of the last steering error.

### 4. Safety design

- **`writeMotors()` is the only place the ESCs are written** and it clamps every output to `[1000, 1500] µs`.
- `MAX_SAFE_PWM` is capped at 1500 µs (50% thrust), enforced with a `static_assert` so it cannot be raised past 1500 by accident.
- Manual mode needs a lease (≤ 1000 ms) refreshed by the app; losing BLE or letting the lease lapse drops to `STOPPED`.
- Stale IMU data (> 500 ms) invalidates attitude and falls back to idle; the IMU is re-initialized automatically.
- BLE starts before the IMU and camera, so you can connect even if a sensor is missing. Camera init failures retry every 10 s.
- Status LED: fast blip = booting, 250 ms/1 s = advertising, solid = connected, double blink = BLE error.

## Getting started

### Desktop simulator

Requires Python 3.10+ with Tk (included in most Python installs).

```bash
cd LakeMichCleaner
pip install -r boat_simulation/requirements.txt     # numpy
python -m boat_simulation.app                        # uses the default policy_weights.h
python -m boat_simulation.app --weights path/to/policy_weights.h
pytest boat_simulation/tests                         # needs pytest
```

The simulator loads the **exact exported weights** from the firmware header and runs them against a 2D model with current drift, wave surge, moving buoys, a 65° camera FOV, and side-net capture. Current speed and direction are adjustable in the sidebar.

### Train and export a policy

```bash
cd LakeMichCleaner
pip install gymnasium numpy torch stable-baselines3 pytest
python train_and_export.py               # train, save boogie_ppo_policy.zip, export header
python train_and_export.py --export-only # re-export from the saved model
pytest tests
```

The header is written to `LakeMichCleaner/policy_weights.h` and to the firmware folder.

### Flash the firmware

**Arduino IDE** with the `esp32` core by Espressif (3.x recommended):

| Setting | Value |
|---|---|
| Board | `XIAO_ESP32S3` |
| USB CDC On Boot | Enabled |
| CPU Frequency | 240 MHz (WiFi) |
| Flash Size | 8MB (64Mb) |
| **PSRAM** | **OPI PSRAM (required)** |
| Partition Scheme | 8M with spiffs, or Huge APP |
| Upload Speed | 921600 |

**Libraries:** Adafruit BNO08x (with BusIO and Unified Sensor), ESP32Servo, NimBLE-Arduino. `esp_camera.h` ships with the ESP32 core.

Keep `T_R_U_N_K.ino`, `vision.h/.cpp`, `ble_protocol.h`, and `policy_weights.h` in one sketch folder.

> `vision.cpp` must **not** include Adafruit sensor headers. `esp_camera.h` and `Adafruit_Sensor.h` both define `sensor_t`, so camera code is isolated from the main sketch.

**Wiring**

| Function | Pin |
|---|---|
| I²C SDA / SCL (BNO085) | GPIO 5 (D4) / GPIO 6 (D5) |
| Port (left) ESC signal | GPIO 3 (D2) |
| Starboard (right) ESC signal | GPIO 4 (D3) |

**Bring-up tips:** serial at 115200 baud prints `TLM|STATE|YAW|PITCH|ROLL|TARGET_X|CONF|PWM_L|PWM_R` at 10 Hz. Set `DEBUG_SKIP_IMU` or `DEBUG_SKIP_CAMERA` to `1` to bisect boot hangs. If reds look blue in the vision output, flip `RGB565_BYTE_SWAP`. If the image is upside down, adjust `CAM_VFLIP` / `CAM_HMIRROR` in `vision.h`. Always test with props **out of the water and clear of fingers** until you trust the arming sequence.

### Run the companion app

```bash
cd boat_controller_app
flutter pub get
flutter run          # Android or iOS device (BLE needs real hardware)
```

Dependencies include `flutter_blue_plus` and `permission_handler`. The app scans for a device advertising the boat service UUID or a name starting with `LakeMichSkimmer`, then shows live camera, heading/attitude, wave state, thruster output, and a battery runtime estimate. You can toggle **Auto** vs. **Manual**, and manual drive is hold-to-run.

## BLE protocol

Service `0000ffe0-0000-1000-8000-00805f9b34fb`. All packets share a 5-byte header, and multi-byte values are little-endian.

```
[0] magic 0xB7  [1] version 1  [2] type  [3] sequence  [4] payload length
```

| Characteristic | UUID | Props | Type |
|---|---|---|---|
| Telemetry | `…ffe1…` | read, notify | 1 |
| Camera | `…ffe2…` | notify | 3 |
| Control | `…ffe3…` | write, write-no-response | 2 |

**Telemetry payload (13 B):** `state u8` · `flags u8` (bit0 target visible, bit1 IMU valid, bit2 wave incoming, bit3 camera ready) · `yaw i16 ×0.1°` · `pitch i8` · `roll i8` · `target_x i8 ×0.01` · `proximity u8 ×0.01` · `confidence u8` · `port % u8` · `starboard % u8` · `wave strength u8` · `battery u8` (`0xFF` = no sensor).

**Control payload (5 B):** `mode u8` (0 stop, 1 manual, 2 autonomous) · `port % u8` · `starboard % u8` · `lease_ms u16` (manual requires 1–1000 ms; the app sends 700).

**Camera payload:** `frame_id u16` · `chunk_index u8` · `chunk_count u8` · up to 160 bytes of JPEG. The app reassembles chunks per frame ID. Requested MTU is 185.
