# TSYP14-The-Living-Map-Challenge From IEEE AESSxRAS ESPRIT SB

YOLOv8 detection of human/fire/smoke/water, a decision layer, and a Raspberry Pi ↔ ESP32 serial link for the Writer robot in the TSYP14 "Living Map" USAR challenge.

# Living Map: Writer AI, Decision Layer and Pi↔ESP32 Link

Perception and decision code for the **Writer** robot of our TSYP14 (IEEE RAS × AESS Tunisia) challenge entry, *"The Living Map: Assured Spatial Memory for Disconnected Emergency Swarms via Stigmergic CRDTs"*.

This repository covers **only**:

1. A YOLOv8 detector for `human`, `fire`, `smoke`, `water` (dataset pipeline, training, evaluation, benchmarks).
2. A **decision layer** that turns detections into "halt and drop a tag" actions with the 16-byte CRDT payload from the paper.
3. The **Raspberry Pi side of the robot** (`living_map_writer.py`: camera → YOLO → decision engine → JSON over USB serial → ESP32, plus reactive exploration and an RTA cross-check) and the **Pi ↔ ESP32 serial protocol**.

It does **not** contain the ONA gateway, the Command Post dashboard, the Executor, ROS 2/Nav2 navigation or RFID reading/writing.

**Status**: development stage. The decision engine and the Pi-side script have only been tested with simulated inputs (a stub detector and a simulated ESP32), and the ESP32 firmware for the JSON protocol is not included. Nothing has been validated on a physical robot.

## How the pieces fit

```
camera frame ──► YOLOv8 ──► decision_engine.py ──► HALT_AND_DROP action
                                  ▲   (3-of-5 frames, thermal check,        │
        thermal reading ──────────┘    no duplicates, PoD)                   ▼
                                                           16-byte payload (+ beacon dict)
 Raspberry Pi: living_map_writer.py                                       │
   + Explorer (reactive roaming)   ──USB serial, JSON lines──►  ESP32       ▼
   + RtaWatch (10 m / 30 s check)   {"cmd":"drive"|"stop"|"drop"|...}   motors, encoders, range sensor,
                                   ◄── {"type":"odom"|"ack"|"dropped"|   RTA watchdog, tag write + drop
                                        "rta_halt"|"fault"...}          (firmware: see below)
```

### Classes and event codes

| id | class | event (paper / team `beacon_codec.py`)     | code |
| -- | ----- | ------------------------------------------ | ---- |
| 0  | human | VICTIM                                     | 0x01 |
| 1  | fire  | FIRE                                       | 0x02 |
| 2  | smoke | FIRE (**our assumption**, editable)        | 0x02 |
| 3  | water | HAZARD (transient hazard / standing water) | 0x03 |

## Repository layout

```
prepare_dataset.py              build one clean YOLO dataset from several sources
inspect_data.py                 label statistics + contact sheets
train_yolo.py                   train, evaluate (overall + per source), export ONNX
benchmark_model.py              latency / CPU / RAM / GPU-memory benchmark
live_camera.py                  live camera test with FPS, CPU, RAM overlay (+ optional decisions)
decision_engine.py              detections -> halt-and-drop decisions -> 16-byte payload
yolo_bridge.py                  adapter to the team's Robots-Network repository
living_map_writer.py            Pi-side robot script (vision check mode + real robot mode)
models/best.pt                  trained weights (publish via a Release or un-ignore this file)
robot_link.py                   EARLIER Pi-side draft (text protocol, see the legacy section)
writer_firmware_esp32/
  writer_firmware_esp32.ino     EARLIER ESP32 draft (text protocol, incompatible with living_map_writer.py)
requirements.txt
```

## Quick start

Developed on Windows with Python 3.14 and an NVIDIA RTX 4060 (8 GB). If a package fails to install, try Python 3.12.

```bash
pip install -r requirements.txt
# GPU training on Windows needs the CUDA build of PyTorch: see pytorch.org
```

**1. Get the datasets** (not included; see [Datasets](#datasets)) and unzip them into:

```
raw/dfire/        raw/human_fall/        raw/puddle/        (optional: raw/waterleak/, raw/mine/)
```

**2. Build and inspect the dataset**

```bash
python prepare_dataset.py
python inspect_data.py
```

Open `inspect/*.jpg` and check that the boxes sit on the right things and that no annotation graphics are burned into the photos.

**3. Train and evaluate**

```bash
python train_yolo.py             # 60 epochs, yolov8s, 640 px; prints the run folder, e.g. runs/detect/livingmap-2
```

**4. Try it**

```bash
python live_camera.py --list
python live_camera.py --weights runs/detect/livingmap-2/weights/best.pt
python live_camera.py --weights runs/detect/livingmap-2/weights/best.pt --decisions --thermal 200
python benchmark_model.py --weights runs/detect/livingmap-2/weights/best.pt --source test

# vision check on photos/folders: nothing is sent anywhere, no robot needed
python living_map_writer.py --weights models/best.pt --source test
```

## Datasets

Images are **not** redistributed here. Check each licence before using or sharing them.

| Source                                                                            | Used for    | Notes                                                                                                                                                    |
| --------------------------------------------------------------------------------- | ----------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| D-Fire ([github.com/gaiasd/DFireDataset](https://github.com/gaiasd/DFireDataset)) | fire, smoke | Large, real photos, includes images with neither (negatives). We assumed class ids smoke=0, fire=1: verify on download. Licence: check the project page. |
| Roboflow `final-year-project-i0ziv/human-fall` v2                                 | human       | Both `Fall-Detected` and `Person` mapped to `human`. Mostly fallen people. Public domain per its yaml.                                                   |
| Roboflow `projects-pwwbs/water-puddle-joyj6`                                      | water       | Outdoor puddles, some loose boxes, augmented copies. Check licence on its page.                                                                          |

**Rejected after inspection:**

- Roboflow `fire-smoke-mx4z8`: the annotation boxes and labels were **burned into the image pixels** (plus an undocumented `other` class). The model scored mAP50 0.99 and then detected **nothing** on clean photos.
- Roboflow `flood-warning`: a few repeated scenes, boxes covering about 70% of the image (it labels "flood scenes", not water regions).

`prepare_dataset.py` keeps all frames/augmented copies of one source image in the same split, converts polygon labels to boxes, and keeps the 7 test photos out of training.

## Detector results

Test split (894 images, mixed sources, **same distribution as training**), YOLOv8s, 60 epochs:

| Class   | mAP50    | mAP50-95 |
| ------- | -------- | -------- |
| human   | 0.98     | 0.90     |
| fire    | 0.61     | 0.30     |
| smoke   | 0.73     | 0.44     |
| water   | 0.44     | 0.25     |
| **all** | **0.69** | **0.47** |

Speed on the RTX 4060 laptop: about 7 ms/image in validation; about 12.8 ms inference at 30 FPS (camera-limited) in the live test.

**Real-photo sanity check (8 hand-picked photos, not from any dataset):** fire and smoke were detected on all four photos showing fire (smoke plume, wildfire, forest fire, bonfire). A lying person produced exactly one detection, and a man on stairs was found. A man on a smoky facade was detected only at 0.31 confidence, and the smoke in that image was missed. An indoor ceiling-leak puddle was missed.

**Known limitations**

- `water` is unreliable (outdoor-only puddle data); the paper's indoor leak/standing-water event is not solved.
- Humans come mostly from a fallen-person dataset: standing, partial or close-up people are weaker.
- No data from the real robot camera, no dust/low-light/rubble data, few hard negatives.
- Test metrics come from the same sources as training. Trust your own photos and robot footage more.
- Raspberry Pi performance is unmeasured. Expect `yolov8n` and/or a smaller `imgsz`, and export NCNN on the Pi.

## Decision layer (`decision_engine.py`)

Per frame it:

1. Drops detections below the class confidence or below 0.5% of the frame area.
2. Requires the class to be seen in **3 of the last 5 frames**.
3. Rejects `fire` when a thermal reading is given and is below **150 °C** (paper's MLX90640 rule; our BOM has a single-point MLX90614, so the sensor must be aimed at the fire).
4. Picks by priority human > fire > smoke > water.
5. Suppresses a duplicate tag within **300 cm and 120 s** of the same event.
6. Sets PoD = mean confidence over the confirming frames (smoke × 0.8, capped at 0.99; **uncalibrated**).
7. Packs the payload: `timestamp u32 | x_cm i24 | y_cm i24 | event_code u16 | pod float32`, big-endian, 16 bytes (byte-identical to the team's `beacon_codec.py` in our test).

```bash
python decision_engine.py --selftest
python decision_engine.py --weights runs/detect/livingmap-2/weights/best.pt --source clip.mp4 --thermal 200
```

**Assumptions and TODOs:** smoke → fire code is our choice; `CONF_MIN` is 0.50 for every class but the 8-photo check suggests about 0.30 for fire/human and stricter for water; the confirmation window, cooldown and radius are untuned; PoD needs calibration on real data; robot position is a stand-in (`--pose`) until odometry is connected.

`yolo_bridge.py` wraps the same logic for the team repo (`YoloWriterBridge.process_frame(frame, pose_m, thermal_max_c)` returns a beacon dict plus payload). It has **not** been connected to `writer.py`/`writer_client.py`.

## Pi side and serial protocol (`living_map_writer.py`)

Two modes, same script:

```bash
# vision check on a laptop: no robot, nothing is sent
python living_map_writer.py --weights models/best.pt --source "path/to/photo_or_folder"

# real robot (Raspberry Pi): camera -> YOLO -> DecisionEngine -> JSON over USB serial -> ESP32
python living_map_writer.py --weights models/best.pt --source 0 --port /dev/ttyUSB0
```

What it does on the robot: waits for odometry, syncs the clock, zeroes odometry; then for every frame it handles ESP32 events, runs YOLO and the decision engine, sends `stop` + `drop` (with the 16-byte payload) when an event is confirmed, cross-checks the RTA rule (`RtaWatch`: if the ESP32 is 20 % late, the Pi forces a position-only drop) and steers with `Explorer`, a reactive "bump and scan" roamer using one forward distance sensor (CRUISE → SCAN → TURN → BACK → STUCK; it stops instead of driving blind). If the ESP32 goes silent, it stops.

**Protocol**: one JSON object per line, `\n`-terminated, 115200 baud. Every message with a `seq` gets an `ack` with the same `seq`.

| Direction  | Message                                                                                  | Meaning                                                                                                    |
| ---------- | ---------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| Pi → ESP32 | `{"cmd":"drive","v":0.2,"w":0.0}`                                                        | speed (m/s) and turn rate (rad/s), repeated every 0.2 s, no ack; ESP32 stops after 0.5 s of silence        |
| Pi → ESP32 | `{"cmd":"stop","seq":5}`                                                                 | stop                                                                                                       |
| Pi → ESP32 | `{"cmd":"drop","seq":6,"payload_hex":"<32 hex>","event":1,"reason":"HUMAN"}`             | write the 16-byte payload to a tag and drop it; `"rta":true` when answering an `rta_halt`                  |
| Pi → ESP32 | `{"cmd":"zero","seq":2}`, `{"cmd":"time","seq":1,"unix":...}`                            | reset odometry, sync the clock for the tag timestamp                                                       |
| ESP32 → Pi | `{"type":"odom","x_cm":..,"y_cm":..,"th_rad":..,"range_cm":..}`                          | 10 Hz; `range_cm` -1 = no reading, 200 = nothing in range                                                  |
| ESP32 → Pi | `{"type":"ack","seq":6,"ok":true}` / `{"ok":false,"err":"tag_write_failed"}`             | reply to every command with a `seq`                                                                        |
| ESP32 → Pi | `{"type":"dropped","n":3,"reason":"HUMAN","x_cm":..,"y_cm":..}`                          | a tag was dropped                                                                                          |
| ESP32 → Pi | `{"type":"rta_halt","reason":"RTA_DIST","x_cm":..,"y_cm":..,"since_cm":..,"since_s":..}` | RTA limit reached, ESP32 halted and asks the Pi; it drops by itself if the Pi does not answer within 1.5 s |
| ESP32 → Pi | `{"type":"rta_failed",...}`, `{"type":"fault","reason":"stall_or_encoder_left"}`         | forced drop failed after 3 tries; motors cut, restart the script                                           |

RTA (10 m / 30 s) lives on the ESP32. The constants in `living_map_writer.py` (`RTA_DISTANCE_CM`, `RTA_TIME_S`, `RTA_MIN_MOVE_CM_FOR_TIME`) **must equal the firmware's**. Position-only RTA tags use event code 0x00 (NONE in the team codec).

**What we verified:** the script compiles, and a test against a fake ESP32 that speaks this protocol confirmed odometry parsing, the `stop` + `drop` sequence with a 32-hex-character payload, the position-only answer to `rta_halt`, the `RtaWatch` rules and the obstacle → SCAN transition.

**Current implementation status:** the tests described above use a simulated ESP32. The firmware side and the complete system on a real robot have not yet been tested. The exploration behaviour also needs further testing and tuning, including the `AVOID_CM`, `CLEAR_CM` and scan-timing thresholds.

**ESP32 firmware:** the ESP32 must implement the JSON protocol above (motor control, odometry, range sensor, the RTA watchdog, writing and dropping the tag, the emergency stop, acks). The matching firmware is not included in this repository yet.

### Legacy draft: text protocol (`robot_link.py` + `writer_firmware_esp32/`)

An earlier draft used a simple text protocol (`V v w`, `STOP`, `DROP`, `ZERO`, `PING` / `O x y ...`, `DROPPED n reason`). `robot_link.py` and `writer_firmware_esp32.ino` implement it. It is **incompatible** with `living_map_writer.py` (no acks, no range sensor, no tag payload, different RTA handshake). The firmware was syntax-checked against a mock API and has not been compiled for a real ESP32. It contains motor/encoder/PI-loop code from the earlier implementation.

## Open work

- [ ] Run the decision layer on real robot-camera video and tune thresholds
- [ ] Add the ESP32 firmware that speaks the JSON protocol; compile it and verify pins, encoder counts, gear ratio
- [ ] Run `living_map_writer.py` against the real ESP32 and tune the Explorer
- [ ] Pick ONE protocol: remove or archive `robot_link.py` and the text-protocol firmware
- [ ] Wire `yolo_bridge.py` into the team's Writer client
- [ ] Improve `water` (indoor puddle/leak data, own labelled frames)
- [ ] Collect robot-camera frames and negatives into `raw/mine`, retrain
- [ ] Measure latency/CPU/RAM on the Raspberry Pi (NCNN export), choose model size
- [ ] Calibrate PoD; decide the smoke event code
- [ ] RFID tag write/read (our BOM has an HF RC522, the paper specifies UHF Gen2)

## Licence and acknowledgements

- Released under the GNU Affero General Public License v3.0. See LICENSE. Copyright (C) 2026 Ahmed Ben Ayed.
- **Ultralytics YOLOv8 is AGPL-3.0** (an enterprise licence is also offered). Check that your use and any redistribution comply.
- Datasets keep their own licences; credit the D-Fire authors (GAIA) and the Roboflow dataset owners listed above.
- Challenge: TSYP14 Technical Challenge, IEEE RAS & AESS Tunisia, 2026.

## ESPRIT Student Branch

This work was developed as part of the **ESPRIT Student Branch (ESPRIT SB)** participation in the TSYP14 IEEE RAS × AESS Tunisia Technical Challenge.

The overall project was developed by the ESPRIT SB team. Different team members worked on different components of the project.

## Author

**Ahmed Ben Ayed**

Developed the perception and decision components documented in this repository, including YOLOv8-based object detection, the decision engine, and the Raspberry Pi–ESP32 communication interface.

## Project Context

This repository presents the individual contribution documented above to the team project:

*The Living Map: Assured Spatial Memory for Disconnected Emergency Swarms via Stigmergic CRDTs.*

Other team members worked on separate components of the overall project, which are not included in this repository.
