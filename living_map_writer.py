#!/usr/bin/env python3
r"""
Living Map - Writer robot, Raspberry Pi side.  UNTESTED on hardware.

REAL ROBOT:  camera -> YOLOv8 -> DecisionEngine -> JSON over USB serial -> ESP32
    python living_map_writer.py --weights models/best.pt --source 0 --port /dev/ttyUSB0

VISION CHECK (laptop, no robot; nothing is sent anywhere, no fake ESP32):
    python living_map_writer.py --weights models/best.pt --source "C:/path/photo.jpg"
    python living_map_writer.py --weights models/best.pt --source "C:/path/folder"

JSON PROTOCOL: one JSON object per line, ended by \n, 115200 baud.

  Pi -> ESP32
    {"cmd":"drive","v":0.2,"w":0.0}            repeated every 0.2 s, no ack.
                                               ESP32 stops if silent for 0.5 s.
    {"cmd":"stop","seq":5}
    {"cmd":"drop","seq":6,"payload_hex":"<32 hex chars>","event":1,"reason":"HUMAN"}
        add "rta":true when the drop answers an rta_halt (the ESP32 refuses it if none is pending)
    {"cmd":"zero","seq":2}                     reset odometry to (0,0)
    {"cmd":"time","seq":1,"unix":1796000000}   clock sync for the tag timestamp

  ESP32 -> Pi
    {"type":"odom","x_cm":120,"y_cm":3,"th_rad":0.01,"range_cm":85}   10 times per second
        range_cm = forward distance sensor: -1 = no valid reading, 200 = nothing in range
    {"type":"ack","seq":6,"ok":true}
    {"type":"ack","seq":6,"ok":false,"err":"tag_write_failed"}
    {"type":"dropped","n":3,"reason":"HUMAN","x_cm":120,"y_cm":3}
    {"type":"rta_halt","reason":"RTA_DIST","x_cm":120,"y_cm":3,"since_cm":1000,"since_s":31}
    {"type":"rta_failed","reason":"tag_write_failed","x_cm":120,"y_cm":3}   gave up after 3 tries
    {"type":"fault","reason":"stall_or_encoder_left"}                       motors cut, restart the script

Every message with a "seq" gets an "ack" with the same "seq".
The ESP32 writes the tag and drops it: it receives the 16-byte payload inside
the "drop" command. RTA (10 m / 30 s) lives on the ESP32: it halts, asks the Pi
with "rta_halt", and drops by itself if the Pi does not answer in 1.5 s.
The Pi cross-checks the rule (RtaWatch): if the ESP32 is 20 % late, the Pi forces the drop.
"""
import argparse
import json
import math
import os
import queue
import random
import threading
import time

import cv2
import numpy as np
from ultralytics import YOLO

from decision_engine import DecisionEngine, Detection, pack_payload

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")
DRIVE_HEARTBEAT_S = 0.2
ACK_TIMEOUT_S = 3.0
DROP_ACK_TIMEOUT_S = 10.0
ODOM_SILENCE_LIMIT_S = 1.5

# RTA (run-time assurance). The ESP32 enforces these limits; the Pi only cross-checks.
# KEEP EQUAL TO THE FIRMWARE: RTA_DISTANCE_CM, RTA_TIME_MS, RTA_MIN_MOVE_CM_FOR_TIME.
RTA_DISTANCE_CM = 1000.0
RTA_TIME_S = 30.0
RTA_MIN_MOVE_CM_FOR_TIME = 100.0
RTA_PI_MARGIN = 1.2          # the Pi acts only when the ESP32 is 20 % late


# ---------------------------------------------------------------- ESP32 link
class Esp32Link:
    def __init__(self, port, baud=115200):
        import serial  # pip install pyserial
        self.serial_port = serial.Serial(port, baud, timeout=0.05)
        time.sleep(2.0)                            # the ESP32 reboots when the port opens
        self.pose_cm = (0.0, 0.0)
        self.heading_rad = 0.0
        self.range_cm = -1
        self.last_odom_s = 0.0
        self.events = queue.Queue()                # dropped / rta_halt / other messages
        self._sequence = 0
        self._waiters = {}
        self._waiters_lock = threading.Lock()
        self._last_drive_s = 0.0
        self._last_drive = (None, None)
        threading.Thread(target=self._reader_loop, daemon=True).start()

    # --- receiving
    def _reader_loop(self):
        buffer = b""
        while True:
            buffer += self.serial_port.read(256)
            while b"\n" in buffer:
                line, buffer = buffer.split(b"\n", 1)
                self._handle_line(line.decode(errors="ignore").strip())

    def _handle_line(self, line):
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            return                                 # ESP32 boot text or a damaged line
        if not isinstance(message, dict):
            return
        kind = message.get("type")
        try:
            if kind == "odom":
                self.pose_cm = (float(message["x_cm"]), float(message["y_cm"]))
                self.heading_rad = float(message.get("th_rad", 0.0))
                self.range_cm = int(message.get("range_cm", -1))
                self.last_odom_s = time.time()
            elif kind == "ack":
                with self._waiters_lock:
                    waiter = self._waiters.get(message.get("seq"))
                if waiter:
                    waiter["reply"] = message
                    waiter["event"].set()
            else:
                self.events.put(message)
        except (KeyError, ValueError, TypeError):
            pass

    def is_alive(self):
        return time.time() - self.last_odom_s < ODOM_SILENCE_LIMIT_S

    def wait_until_alive(self, timeout_s):
        deadline_s = time.time() + timeout_s
        while time.time() < deadline_s:
            if self.is_alive():
                return True
            time.sleep(0.05)
        return False

    # --- sending
    def send(self, message):
        line = json.dumps(message, separators=(",", ":")) + "\n"
        self.serial_port.write(line.encode())

    def command(self, name, timeout_s=ACK_TIMEOUT_S, **fields):
        """Send a command with a sequence number and wait for its ack.
        Returns the ack dict, or None if the ESP32 did not answer in time."""
        with self._waiters_lock:
            self._sequence += 1
            sequence = self._sequence
            waiter = {"event": threading.Event(), "reply": None}
            self._waiters[sequence] = waiter
        self.send({"cmd": name, "seq": sequence, **fields})
        waiter["event"].wait(timeout_s)
        with self._waiters_lock:
            self._waiters.pop(sequence, None)
        return waiter["reply"]

    def drive(self, speed_mps, turn_rad_s=0.0):
        self.send({"cmd": "drive", "v": speed_mps, "w": turn_rad_s})
        self._last_drive = (speed_mps, turn_rad_s)
        self._last_drive_s = time.time()

    def drive_heartbeat(self, speed_mps, turn_rad_s=0.0):
        """Send the drive command when it changed, or when 0.2 s have passed."""
        changed = (speed_mps, turn_rad_s) != self._last_drive
        if changed or time.time() - self._last_drive_s >= DRIVE_HEARTBEAT_S:
            self.drive(speed_mps, turn_rad_s)

    def close(self):
        try:
            self.send({"cmd": "stop"})
        finally:
            self.serial_port.close()


# ---------------------------------------------------------------- helpers
def detect(model, frame_bgr, imgsz, device=None):
    result = model.predict(frame_bgr, imgsz=imgsz, conf=0.25, verbose=False, device=device)[0]
    class_names = model.names
    detections = [
        Detection(class_names[int(box.cls)], float(box.conf), tuple(box.xyxy[0].tolist()))
        for box in result.boxes
    ]
    frame_height_px, frame_width_px = result.orig_shape
    return detections, frame_height_px * frame_width_px


def read_image(path):
    """cv2.imread fails on Windows paths with accents (like a-circumflex); this does not."""
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def frame_source(source, repeat_count):
    """Yield BGR frames from a camera index, a video file, or one photo."""
    if source.isdigit():
        capture = cv2.VideoCapture(int(source))
    elif source.lower().endswith(IMAGE_EXTENSIONS):
        image_bgr = read_image(source)
        if image_bgr is None:
            raise FileNotFoundError(f"Cannot read image: {source}")
        for _ in range(repeat_count):              # same photo = several frames
            yield image_bgr
        return
    else:
        capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise FileNotFoundError(f"Cannot open source: {source}")
    while True:
        frame_ok, frame_bgr = capture.read()
        if not frame_ok:
            break
        yield frame_bgr
    capture.release()


# ---------------------------------------------------------------- exploration
SCAN_RATE_RAD_S = 0.6        # spin speed during scan and turn
AVOID_CM = 35                # obstacle closer than this -> stop and scan
CLEAR_CM = 60                # a scan direction needs at least this much free space
BACK_SPEED_MPS = 0.1
BACK_TIME_S = 1.5
MAX_FAILED_SCANS = 3
SCAN_WINDOW = 5              # samples averaged per direction (about 25 degrees)
SCAN_MIN_SAMPLES = 20
SCAN_TIMEOUT_S = 25.0
TURN_TIMEOUT_S = 15.0
TURN_TOLERANCE_RAD = 0.12
NO_RANGE_LIMIT_S = 1.0       # never cruise blind: no distance reading this long -> stop


def wrap_to_pi(angle_rad):
    return math.atan2(math.sin(angle_rad), math.cos(angle_rad))


class Explorer:
    """Reactive roaming ("bump and scan") using ONE forward distance sensor.

    CRUISE  drive straight.
    SCAN    something closer than AVOID_CM: stop, spin one full turn and note
            the distance at every angle.
    TURN    face a direction with lots of free space (random among the best,
            so the robot does not bounce between the same two walls).
    BACK    no free direction found: reverse a little (blind, no rear sensor).
    STUCK   several failed scans, a timeout, or no distance reading: stop.

    The ESP32 has its own emergency stop below STOP_CM that does not depend
    on this class."""

    def __init__(self, link, cruise_speed_mps):
        self.link = link
        self.cruise_speed_mps = cruise_speed_mps
        self.failed_scans = 0
        self.turn_sign = 1.0
        self.heading_follows_w = 1.0       # +1 if heading grows when w > 0 (measured in SCAN)
        self.goal_heading_rad = 0.0
        self.no_range_since_s = None
        self.seen_odom_s = 0.0
        self.state = ""
        self.state_started_s = time.time()
        self._set_state("CRUISE")

    def _set_state(self, new_state, why=""):
        print(f"[EXPLORE] {self.state or 'START'} -> {new_state} {why}".rstrip())
        self.state = new_state
        self.state_started_s = time.time()

    def skip_time(self, paused_s):
        """Do not count time spent on a tag drop against the state timeouts."""
        self.state_started_s += paused_s

    def _command(self):
        if self.state == "CRUISE":
            return self.cruise_speed_mps, 0.0
        if self.state == "SCAN":
            return 0.0, SCAN_RATE_RAD_S
        if self.state == "TURN":
            return 0.0, self.turn_sign * SCAN_RATE_RAD_S
        if self.state == "BACK":
            return -BACK_SPEED_MPS, 0.0
        return 0.0, 0.0                                  # STUCK

    def update(self):
        """Call once per loop pass. Also sends the drive command (the heartbeat)."""
        new_odom = self.link.last_odom_s != self.seen_odom_s
        self.seen_odom_s = self.link.last_odom_s
        elapsed_s = time.time() - self.state_started_s

        if self.state == "CRUISE":
            self._update_cruise()
        elif self.state == "SCAN":
            if new_odom:
                self._update_scan()
            if self.state == "SCAN" and elapsed_s > SCAN_TIMEOUT_S:
                self._set_state("STUCK", "(scan took too long: is the heading changing?)")
        elif self.state == "TURN":
            self._update_turn(elapsed_s)
        elif self.state == "BACK" and elapsed_s >= BACK_TIME_S:
            self._start_scan()

        speed_mps, turn_rad_s = self._command()
        self.link.drive_heartbeat(speed_mps, turn_rad_s)

    def _update_cruise(self):
        range_cm = self.link.range_cm
        if range_cm < 0:                                 # no valid reading
            if self.no_range_since_s is None:
                self.no_range_since_s = time.time()
            elif time.time() - self.no_range_since_s > NO_RANGE_LIMIT_S:
                self._set_state("STUCK", "(no distance reading, not driving blind)")
            return
        self.no_range_since_s = None
        if range_cm < AVOID_CM:
            self._start_scan()

    def _start_scan(self):
        self.scan_samples = []                           # (angle since scan start, range cm)
        self.scan_angle_rad = 0.0
        self.scan_start_heading_rad = self.link.heading_rad
        self.scan_last_heading_rad = self.link.heading_rad
        self._set_state("SCAN")

    def _update_scan(self):
        heading_rad = self.link.heading_rad
        self.scan_angle_rad += wrap_to_pi(heading_rad - self.scan_last_heading_rad)
        self.scan_last_heading_rad = heading_rad
        if abs(self.scan_angle_rad) > 1.0:
            self.heading_follows_w = 1.0 if self.scan_angle_rad > 0 else -1.0
        if self.link.range_cm >= 0:
            self.scan_samples.append((self.scan_angle_rad, self.link.range_cm))
        if abs(self.scan_angle_rad) >= 2 * math.pi - 0.1:        # one full turn done
            self._finish_scan()

    def _finish_scan(self):
        samples = self.scan_samples
        half_window = SCAN_WINDOW // 2
        scored = []                                      # (average range cm, angle)
        if len(samples) >= SCAN_MIN_SAMPLES:
            for i in range(half_window, len(samples) - half_window):
                window_cm = [r for _, r in samples[i - half_window:i + half_window + 1]]
                scored.append((sum(window_cm) / len(window_cm), samples[i][0]))
        best_cm = max((score for score, _ in scored), default=0.0)

        if best_cm < CLEAR_CM:
            self.failed_scans += 1
            if self.failed_scans >= MAX_FAILED_SCANS:
                self._set_state("STUCK", f"(no free direction after {self.failed_scans} scans)")
            else:
                self._set_state("BACK", f"(best free space only {best_cm:.0f} cm)")
            return

        self.failed_scans = 0
        candidates = [angle for score, angle in scored if score >= 0.8 * best_cm]
        goal_angle_rad = random.choice(candidates)
        self.goal_heading_rad = wrap_to_pi(self.scan_start_heading_rad + goal_angle_rad)
        self._set_state("TURN", f"(free space about {best_cm:.0f} cm)")

    def _update_turn(self, elapsed_s):
        error_rad = wrap_to_pi(self.goal_heading_rad - self.link.heading_rad)
        if abs(error_rad) < TURN_TOLERANCE_RAD:
            self._set_state("CRUISE")
        elif elapsed_s > TURN_TIMEOUT_S:
            self._set_state("STUCK", "(turn took too long)")
        else:
            self.turn_sign = self.heading_follows_w * (1.0 if error_rad > 0 else -1.0)


# ---------------------------------------------------------------- RTA cross-check
class RtaWatch:
    """Second line of defence for the 10 m / 30 s rule. The ESP32 enforces it.
    If the ESP32 is ever 20 % late, the Pi forces the drop itself."""

    def __init__(self, pose_cm=(0.0, 0.0)):
        self.reset(pose_cm)

    def reset(self, pose_cm):
        """Call after every tag drop (the ESP32 reports each one)."""
        self.last_pose_cm = (float(pose_cm[0]), float(pose_cm[1]))
        self.path_cm = 0.0
        self.last_drop_s = time.time()

    def update(self, pose_cm):
        self.path_cm += math.hypot(pose_cm[0] - self.last_pose_cm[0],
                                   pose_cm[1] - self.last_pose_cm[1])
        self.last_pose_cm = (float(pose_cm[0]), float(pose_cm[1]))

    def overdue(self):
        """Returns a reason string if a drop is overdue, else None."""
        if self.path_cm >= RTA_DISTANCE_CM * RTA_PI_MARGIN:
            return "RTA_PI_DIST"
        waited_s = time.time() - self.last_drop_s
        if waited_s >= RTA_TIME_S * RTA_PI_MARGIN and self.path_cm >= RTA_MIN_MOVE_CM_FOR_TIME:
            return "RTA_PI_TIME"
        return None


# ---------------------------------------------------------------- real robot
def send_drop(link, payload, event_code, reason, rta=False):
    fields = {"payload_hex": payload.hex(), "event": event_code, "reason": reason}
    if rta:
        fields["rta"] = True               # lets the ESP32 refuse a stale answer
    reply = link.command("drop", DROP_ACK_TIMEOUT_S, **fields)
    if reply is None:
        print("WARNING: ESP32 did not answer the drop command")
        return False
    if not reply.get("ok"):
        error = reply.get("err")
        if rta and error in ("rta_not_pending", "busy"):
            print(f"[RTA] no extra drop needed ({error}): the ESP32 already handled it")
        else:
            print(f"WARNING: drop failed on the ESP32: {error}")
        return False
    if reply.get("written") is False:
        print("NOTE: tag dropped but NOT written (no tag reader in the firmware)")
    return True


def handle_action(link, action):
    print(f"DECISION: {action.cls} code=0x{action.event_code:02X} "
          f"PoD={action.pod:.2f} at {action.pose_cm} cm | {action.reason}")
    link.command("stop")
    send_drop(link, action.payload, action.event_code, action.cls.upper())


def handle_events(link, rta_watch=None):
    while not link.events.empty():
        message = link.events.get()
        kind = message.get("type")
        if kind == "rta_halt":
            x_cm, y_cm = message.get("x_cm", 0), message.get("y_cm", 0)
            reason = message.get("reason", "RTA")
            print(f"[RTA] {reason} at ({x_cm}, {y_cm}) cm, {message.get('since_cm', '?')} cm and "
                  f"{message.get('since_s', '?')} s since the last tag -> position-only tag")
            payload = pack_payload(int(time.time()), x_cm, y_cm, 0x00, 0.0)
            send_drop(link, payload, 0x00, reason, rta=True)
        elif kind == "rta_failed":
            print(f"[RTA] WARNING: the forced drop FAILED ({message.get('reason')}) at "
                  f"({message.get('x_cm')}, {message.get('y_cm')}) cm. "
                  f"The trail has a gap: check the dispenser and the tag reader.")
        elif kind == "fault":
            print(f"[FAULT] the ESP32 cut the motors: {message.get('reason')}. "
                  f"Fix the cause, then restart this script.")
        elif kind == "dropped":
            print(f"[ESP32] tag #{message.get('n')} dropped ({message.get('reason')})")
            if rta_watch is not None:
                rta_watch.reset((message.get("x_cm", rta_watch.last_pose_cm[0]),
                                 message.get("y_cm", rta_watch.last_pose_cm[1])))
        else:
            print("[ESP32]", message)


def force_rta_drop(link, rta_watch, reason):
    """The ESP32 is more than 20 % late with its own RTA: do it from the Pi."""
    x_cm, y_cm = rta_watch.last_pose_cm
    print(f"[RTA-PI] {reason}: the ESP32 did not enforce the limit in time -> forcing a drop")
    link.command("stop")
    payload = pack_payload(int(time.time()), x_cm, y_cm, 0x00, 0.0)
    send_drop(link, payload, 0x00, reason)
    rta_watch.reset(rta_watch.last_pose_cm)        # do not repeat on every frame


def run_robot(model, args):
    link = Esp32Link(args.port)
    engine = DecisionEngine()
    try:
        if not link.wait_until_alive(5.0):
            raise SystemExit("ESP32 sent no odometry in 5 s. Check the cable, "
                             "baud rate and that the JSON firmware is flashed.")
        link.command("time", unix=int(time.time()))
        link.command("zero")
        time.sleep(0.3)                                # let a fresh odometry message arrive
        rta_watch = RtaWatch(link.pose_cm)
        explorer = Explorer(link, args.speed)
        frame_count = 0
        for frame_bgr in frame_source(args.source, args.repeat):
            if not link.is_alive():
                print("ESP32 went silent -> stopping")
                break
            started_s = time.time()
            blocked_s = 0.0                            # time spent waiting on tag drops
            handle_events(link, rta_watch)
            blocked_s += time.time() - started_s
            detections, frame_area_px = detect(model, frame_bgr, args.imgsz, args.device)
            action = engine.step(detections, frame_area_px, link.pose_cm)
            if action is not None:
                drop_started_s = time.time()
                handle_action(link, action)
                blocked_s += time.time() - drop_started_s
            rta_watch.update(link.pose_cm)
            overdue_reason = rta_watch.overdue()
            if overdue_reason:
                forced_started_s = time.time()
                force_rta_drop(link, rta_watch, overdue_reason)
                blocked_s += time.time() - forced_started_s
            explorer.skip_time(blocked_s)
            explorer.update()
            frame_count += 1
            if frame_count % 30 == 0:
                print(f"frame {frame_count}: {(time.time() - started_s) * 1000:.0f} ms "
                      f"(budget 80 ms) | explorer: {explorer.state} | "
                      f"range {link.range_cm} cm")
    except KeyboardInterrupt:
        print("Stopped by user")
    finally:
        link.close()                                   # always sends STOP


# ---------------------------------------------------------------- vision check
def list_sources(source):
    if os.path.isdir(source):
        return sorted(os.path.join(root, name)
                      for root, _, names in os.walk(source)
                      for name in names if name.lower().endswith(IMAGE_EXTENSIONS))
    return [source]


def run_vision_check(model, args):
    print("VISION CHECK ONLY: no robot connected, nothing is sent anywhere.")
    sources = list_sources(args.source)
    if not sources:
        raise SystemExit(f"No images found in: {args.source}")
    total_s, total_frames = 0.0, 0
    try:
        for source in sources[:args.limit]:
            engine = DecisionEngine()              # fresh memory for every photo
            found_any = False
            raw_best = {}                          # best confidence per class, before any filter
            name = os.path.basename(source)
            try:
                for frame_bgr in frame_source(source, args.repeat):
                    started_s = time.time()
                    detections, frame_area_px = detect(model, frame_bgr, args.imgsz, args.device)
                    total_s += time.time() - started_s
                    total_frames += 1
                    for detection in detections:
                        raw_best[detection.cls] = max(raw_best.get(detection.cls, 0.0),
                                                      detection.conf)
                    action = engine.step(detections, frame_area_px, (0.0, 0.0))
                    if action is not None:
                        found_any = True
                        print(f"{name}: {action.cls} "
                              f"(code 0x{action.event_code:02X}, PoD {action.pod:.2f})")
            except FileNotFoundError as error:
                print(f"{name}: SKIPPED ({error})")
                continue
            if not source.isdigit():
                raw_text = ", ".join(f"{c} {v:.2f}" for c, v in sorted(raw_best.items())) or "none"
                label = ("   raw detections" if found_any
                         else f"{name}: nothing confirmed | raw detections")
                print(f"{label} (model output >= 0.25, before the engine's filters): {raw_text}")
    except KeyboardInterrupt:
        pass
    if total_frames:
        print(f"Average inference: {total_s / total_frames * 1000:.0f} ms/frame "
              f"on THIS computer (not the Raspberry Pi)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--source", default="0", help="camera index, video, photo or folder")
    parser.add_argument("--port", default=None, help="ESP32 serial port; omit for vision check")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="input size; must match the size the model was exported at")
    parser.add_argument("--device", default=None,
                        help="use cpu to force the CPU (needed for .onnx on a PC with an NVIDIA GPU)")
    parser.add_argument("--speed", type=float, default=0.2, help="cruise speed in m/s")
    parser.add_argument("--repeat", type=int, default=5, help="frames per single photo")
    parser.add_argument("--limit", type=int, default=50, help="max photos from a folder")
    args = parser.parse_args()

    if not args.source.isdigit() and not os.path.exists(args.source):
        raise SystemExit(f"Path not found: {args.source}\nCheck it with:  Test-Path \"<path>\"  (PowerShell)")
    if not os.path.exists(args.weights):
        raise SystemExit(f"Weights not found: {args.weights}")
    model = YOLO(args.weights, task="detect")
    if args.port:
        run_robot(model, args)
    else:
        run_vision_check(model, args)


if __name__ == "__main__":
    main()