#!/usr/bin/env python3
"""
Living Map - Writer decision layer.
Turns raw YOLO detections into DECISIONS: halt + drop an RFID tag with a
16-byte CRDT payload (paper Table I), or ignore.

    python decision_engine.py --selftest
    python decision_engine.py --weights runs/detect/livingmap/weights/best.pt --source testmedia/clip.mp4
    (still images: add --window 1 --need 1)

Everything marked ASSUMPTION is a choice the paper does not specify; tune it.
"""
import argparse
import struct
import time
from collections import deque
from dataclasses import dataclass, field

# ---- event mapping (paper Sec. V) ------------------------------------------
EVENT_CODE = {'human': 0x01, 'fire': 0x02, 'smoke': 0x02, 'water': 0x03}
PRIORITY = ['human', 'fire', 'smoke', 'water']        # most urgent first

# ---- tunable policy ---------------------------------------------------------
CONF_MIN = {'human': 0.50, 'fire': 0.50, 'smoke': 0.50, 'water': 0.50}
MIN_AREA_FRAC = 0.005      # ignore boxes smaller than 0.5% of the frame
WINDOW, NEED = 5, 3        # must be seen in NEED of the last WINDOW frames
COOLDOWN_S = 120           # no repeat tag for same event nearby within this time
DEDUP_RADIUS_CM = 300      # ...and within this distance
THERMAL_FIRE_C = 150.0     # paper: MLX90640 spike must exceed 150 C
SMOKE_POD_SCALE = 0.8      # ASSUMPTION: smoke is a fire precursor, lower PoD
POD_CAP = 0.99
POD_CALIB = {c: 1.0 for c in PRIORITY}   # replace with fitted calibration later


@dataclass
class Detection:
    cls: str
    conf: float
    xyxy: tuple          # pixels


@dataclass
class Action:
    kind: str            # 'HALT_AND_DROP'
    cls: str
    event_code: int
    pod: float
    pose_cm: tuple
    payload: bytes
    reason: str = ''


# ---- 16-byte payload (Table I), big-endian ---------------------------------
def _i24(v):
    v = int(round(v))
    if not -(1 << 23) <= v < (1 << 23):
        raise ValueError(f'coordinate {v} cm outside int24 range')
    return v.to_bytes(3, 'big', signed=True)


def pack_payload(ts, x_cm, y_cm, event_code, pod):
    p = struct.pack('>I', ts) + _i24(x_cm) + _i24(y_cm) + struct.pack('>Hf', event_code, pod)
    assert len(p) == 16
    return p


def unpack_payload(p):
    ts = struct.unpack('>I', p[0:4])[0]
    x = int.from_bytes(p[4:7], 'big', signed=True)
    y = int.from_bytes(p[7:10], 'big', signed=True)
    ev, pod = struct.unpack('>Hf', p[10:16])
    return dict(timestamp=ts, x_cm=x, y_cm=y, event_code=ev, pod=pod)


# ---- decision engine --------------------------------------------------------
class DecisionEngine:
    def __init__(self, window=WINDOW, need=NEED):
        self.need = need
        self.hist = {c: deque(maxlen=window) for c in PRIORITY}
        self.drops = []      # (event_code, x, y, t)
        self.log = []        # human-readable reasons for ignored candidates

    def _dup(self, ev, x, y, now):
        return any(e == ev and now - t < COOLDOWN_S and
                   ((x - dx) ** 2 + (y - dy) ** 2) ** 0.5 < DEDUP_RADIUS_CM
                   for e, dx, dy, t in self.drops)

    def step(self, dets, frame_area, pose_cm, now=None, thermal_max_c=None):
        """One frame in -> Action or None."""
        now = time.time() if now is None else now
        best = {c: 0.0 for c in PRIORITY}
        for d in dets:
            if d.cls not in best or d.conf < CONF_MIN[d.cls]:
                continue
            x0, y0, x1, y1 = d.xyxy
            if (x1 - x0) * (y1 - y0) < MIN_AREA_FRAC * frame_area:
                continue
            best[d.cls] = max(best[d.cls], d.conf)
        for c in PRIORITY:
            self.hist[c].append(best[c])

        for c in PRIORITY:                                   # urgency order
            seen = [v for v in self.hist[c] if v > 0]
            if len(seen) < self.need:
                continue                                     # not confirmed yet
            if c == 'fire' and thermal_max_c is not None and thermal_max_c < THERMAL_FIRE_C:
                self.log.append(f'fire rejected: thermal {thermal_max_c:.0f}C < {THERMAL_FIRE_C:.0f}C')
                continue
            ev = EVENT_CODE[c]
            x, y = pose_cm
            if self._dup(ev, x, y, now):
                continue                                     # already tagged here
            pod = sum(seen) / len(seen) * POD_CALIB[c]
            if c == 'smoke':
                pod *= SMOKE_POD_SCALE
            pod = max(0.0, min(POD_CAP, pod))
            self.drops.append((ev, x, y, now))
            self.hist[c].clear()
            return Action('HALT_AND_DROP', c, ev, pod, (x, y),
                          pack_payload(int(now), x, y, ev, pod),
                          reason=f'{c} confirmed in {len(seen)}/{self.hist[c].maxlen} frames')
        return None


# ---- runner -----------------------------------------------------------------
def run(weights, source, pose, window, need, thermal):
    from ultralytics import YOLO
    model = YOLO(weights)
    eng = DecisionEngine(window, need)
    names = model.names
    for r in model.predict(source=source, stream=True, conf=0.25, verbose=False):
        h, w = r.orig_shape
        dets = [Detection(names[int(b.cls)], float(b.conf), tuple(b.xyxy[0].tolist()))
                for b in r.boxes]
        act = eng.step(dets, h * w, pose, thermal_max_c=thermal)
        if act:
            print(f'DECISION {act.kind}: {act.cls} event=0x{act.event_code:02X} '
                  f'PoD={act.pod:.2f} at {act.pose_cm} cm | {act.reason}')
            print('  payload:', act.payload.hex())
            # robot side: preempt planner -> halt -> servo drop -> verify write
    for m in eng.log:
        print('ignored:', m)


def selftest():
    e = DecisionEngine()
    A = 640 * 480
    det = lambda c, p=0.9: [Detection(c, p, (100, 100, 300, 300))]
    t = 1000.0
    # human must persist: 2 frames -> nothing, 3rd -> drop
    assert e.step(det('human'), A, (0, 0), t) is None
    assert e.step(det('human'), A, (0, 0), t + 1) is None
    a = e.step(det('human'), A, (0, 0), t + 2)
    assert a and a.event_code == 0x01 and abs(a.pod - 0.9) < 1e-6
    # same person right after -> no duplicate tag
    for i in range(6):
        assert e.step(det('human'), A, (50, 0), t + 3 + i) is None
    # tiny box and low confidence are ignored (fresh engine = independent scenario)
    e2 = DecisionEngine()
    tiny = [Detection('human', 0.9, (0, 0, 5, 5))]
    low = det('water', 0.3)
    for i in range(5):
        assert e2.step(tiny, A, (900, 0), t + 20 + i) is None
        assert e2.step(low, A, (900, 0), t + 20 + i) is None
    # fire seen by camera but thermal says cold (e.g. a lamp) -> rejected
    for i in range(5):
        assert e2.step(det('fire'), A, (900, 0), t + 30 + i, thermal_max_c=80) is None
    # real fire -> drop 0x02
    a = None
    for i in range(3):
        a = e2.step(det('fire'), A, (900, 0), t + 40 + i, thermal_max_c=220) or a
    assert a and a.event_code == 0x02
    # new human far away -> new tag
    a = None
    for i in range(3):
        a = e.step(det('human'), A, (2500, 400), t + 60 + i) or a
    assert a and a.event_code == 0x01
    # payload round-trip
    d = unpack_payload(pack_payload(1234567, -1500, 3200, 0x03, 0.75))
    assert (d['timestamp'], d['x_cm'], d['y_cm'], d['event_code']) == (1234567, -1500, 3200, 3)
    assert abs(d['pod'] - 0.75) < 1e-6
    print('selftest OK  |', *e2.log[:1])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--weights', default='runs/detect/livingmap/weights/best.pt')
    ap.add_argument('--source')
    ap.add_argument('--pose', default='0,0', help='robot x,y in cm (simulation)')
    ap.add_argument('--window', type=int, default=WINDOW)
    ap.add_argument('--need', type=int, default=NEED)
    ap.add_argument('--thermal', type=float, default=None, help='max MLX90640 temp C')
    a = ap.parse_args()
    if a.selftest:
        selftest()
    else:
        x, y = (float(v) for v in a.pose.split(','))
        run(a.weights, a.source, (x, y), a.window, a.need, a.thermal)