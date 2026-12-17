#!/usr/bin/env python3
"""Live camera test: runs the YOLO model on the camera and shows boxes plus
FPS, latency, CPU and RAM in the window. Press q or Esc in the window to stop.

    python live_camera.py --weights runs/detect/livingmap-2/weights/best.pt
    python live_camera.py --weights best.pt --camera 1          # another camera
    python live_camera.py --weights best.pt --camera clip.mp4   # a video file instead
    python live_camera.py --list                                # which cameras open?
    python live_camera.py --weights best.pt --decisions         # also run decision_engine.py
"""
import argparse
import statistics
import time
from collections import deque

import psutil

MB = 1024 * 1024


def open_capture(source):
    """Open a camera index (trying several Windows backends) or a video file."""
    import cv2
    if not str(source).isdigit():
        cap = cv2.VideoCapture(source)
        return (cap, 'file') if cap.isOpened() else (None, None)
    index = int(source)
    backends = [('DirectShow', getattr(cv2, 'CAP_DSHOW', None)),
                ('MediaFoundation', getattr(cv2, 'CAP_MSMF', None)),
                ('default', cv2.CAP_ANY)]
    for name, backend in backends:
        if backend is None:
            continue
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                return cap, name
        cap.release()
    return None, None


def draw_text(img, lines, origin=(10, 24)):
    import cv2
    x, y = origin
    for text in lines:
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        y += 24


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', default='runs/detect/livingmap-2/weights/best.pt')
    ap.add_argument('--camera', default='0', help="camera index (0,1,2...) or a video file")
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--conf', type=float, default=0.25)
    ap.add_argument('--device', default=None, help="'cpu', '0', or empty for automatic")
    ap.add_argument('--decisions', action='store_true', help='also run decision_engine.py')
    ap.add_argument('--thermal', type=float, default=None, help='fake thermal reading in C')
    ap.add_argument('--max-frames', type=int, default=0, help='stop after N frames (0 = no limit)')
    ap.add_argument('--list', action='store_true', help='list cameras that can be opened')
    args = ap.parse_args()

    import cv2

    if args.list:
        for i in range(5):
            cap, backend = open_capture(str(i))
            print(f'camera {i}: ' + (f'OK ({backend})' if cap else 'not available'))
            if cap:
                cap.release()
        return 0

    cap, backend = open_capture(args.camera)
    if cap is None:
        print(f'Could not open "{args.camera}". Try:\n'
              '  1. python live_camera.py --list     (see which index works, then use --camera N)\n'
              '  2. Windows Settings > Privacy & security > Camera: allow desktop apps\n'
              '  3. Close Teams / Zoom / the Camera app, which may be using it\n'
              '  4. Device Manager > Cameras: is a camera listed?\n'
              '  5. Test with a video file: --camera clip.mp4')
        return 1

    from ultralytics import YOLO
    model = YOLO(args.weights)

    engine, last_action_text, last_action_time = None, '', 0.0
    if args.decisions:
        from decision_engine import DecisionEngine, Detection
        engine = DecisionEngine()

    proc = psutil.Process()
    proc.cpu_percent(None)
    cores = psutil.cpu_count(logical=True)
    cpu_now, last_cpu_time, cpu_history, peak_rss = 0.0, time.time(), [], 0
    infer_ms, all_infer_ms, loop_times = deque(maxlen=30), [], deque(maxlen=30)
    previous = time.perf_counter()
    frames_done = 0
    print(f'Camera opened ({backend}). Press q or Esc in the window to stop.')

    while True:
        ok, frame = cap.read()
        if not ok:
            print('No more frames from the camera/video.')
            break

        t = time.perf_counter()
        result = model.predict(frame, imgsz=args.imgsz, conf=args.conf,
                               device=args.device, verbose=False)[0]
        ms = (time.perf_counter() - t) * 1000
        infer_ms.append(ms)
        all_infer_ms.append(ms)
        shown = result.plot()

        now_pc = time.perf_counter()
        loop_times.append(now_pc - previous)
        previous = now_pc

        if time.time() - last_cpu_time >= 0.5:               # sample CPU/RAM twice a second
            cpu_now = proc.cpu_percent(None)
            cpu_history.append(cpu_now)
            last_cpu_time = time.time()
            peak_rss = max(peak_rss, proc.memory_info().rss)

        if engine is not None:
            h, w = result.orig_shape
            names = model.names
            dets = [Detection(names[int(b.cls)], float(b.conf), tuple(b.xyxy[0].tolist()))
                    for b in result.boxes]
            action = engine.step(dets, h * w, (0.0, 0.0), thermal_max_c=args.thermal)
            if action:
                last_action_text = (f'DROP TAG: {action.cls} event 0x{action.event_code:02X} '
                                    f'PoD {action.pod:.2f}')
                last_action_time = time.time()
                print(last_action_text, '| payload', action.payload.hex())

        fps = 1.0 / (sum(loop_times) / len(loop_times)) if loop_times else 0.0
        lines = [f'FPS {fps:4.1f}   inference {statistics.mean(infer_ms):5.1f} ms',
                 f'CPU {cpu_now:4.0f}% of one core ({cpu_now / cores:.0f}% of total)',
                 f'RAM {proc.memory_info().rss / MB:5.0f} MB   system {psutil.virtual_memory().percent:.0f}%']
        try:
            import torch
            if torch.cuda.is_available() and args.device != 'cpu':
                lines.append(f'GPU mem {torch.cuda.max_memory_allocated() / MB:.0f} MB (peak)')
        except ImportError:
            pass
        if time.time() - last_action_time < 2.0 and last_action_text:
            lines.append(last_action_text)
        draw_text(shown, lines)

        cv2.imshow('Living Map - live test (q = quit)', shown)
        key = cv2.waitKey(1) & 0xFF
        frames_done += 1
        if key in (ord('q'), 27) or (args.max_frames and frames_done >= args.max_frames):
            break

    cap.release()
    cv2.destroyAllWindows()
    peak_rss = max(peak_rss, proc.memory_info().rss)

    if all_infer_ms:
        s = sorted(all_infer_ms)
        print('\n=========== SUMMARY ===========')
        print(f'Frames processed : {frames_done}')
        print(f'Inference        : mean {statistics.mean(s):.1f} ms | median {statistics.median(s):.1f} '
              f'| p95 {s[int(0.95 * (len(s) - 1))]:.1f} | max {s[-1]:.1f}   (paper budget: 80 ms)')
        if cpu_history:
            avg = statistics.mean(cpu_history)
            print(f'CPU              : average {avg:.0f}% of one core = {avg / cores:.0f}% of total '
                  f'({cores} threads), peak {max(cpu_history):.0f}%')
        print(f'RAM              : peak {peak_rss / MB:.0f} MB')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())