#!/usr/bin/env python3
"""Measure how much CPU, RAM (and GPU memory) the YOLO model uses, and how fast it is.
    pip install psutil
    python benchmark_model.py --weights runs/detect/livingmap-2/weights/best.pt --source test
    python benchmark_model.py --weights best.pt --source clip.mp4 --frames 300 --device cpu
On the Raspberry Pi use the exported folder:  --weights best_ncnn_model
"""
import argparse
import statistics
import threading
import time
from pathlib import Path

import psutil

IMG_EXT = {'.jpg', '.jpeg', '.png', '.bmp'}
MB = 1024 * 1024


class Monitor(threading.Thread):
    """Samples this process's CPU and RAM a few times per second."""

    def __init__(self, process, period_s=0.25):
        super().__init__(daemon=True)
        self.process, self.period_s = process, period_s
        self.cpu_samples = []                 # % of ONE core (can exceed 100 on multi-core)
        self.peak_rss = 0
        self._halt = threading.Event()        # not "_stop": Thread already uses that name
        self.process.cpu_percent(None)        # first call only primes the counter

    def run(self):
        while not self._halt.wait(self.period_s):
            self.cpu_samples.append(self.process.cpu_percent(None))
            self.peak_rss = max(self.peak_rss, self.process.memory_info().rss)

    def stop(self):
        self._halt.set()


def frame_iterator(source):
    """Yield BGR frames forever, cycling through images or a video."""
    import cv2
    path = Path(source)
    if path.is_dir() or path.suffix.lower() in IMG_EXT:
        files = (sorted(p for p in path.iterdir() if p.suffix.lower() in IMG_EXT)
                 if path.is_dir() else [path])
        frames = [cv2.imread(str(p)) for p in files]
        frames = [f for f in frames if f is not None]
        if not frames:
            raise SystemExit(f'No readable images in {source}')
        while True:
            for f in frames:
                yield f
    else:
        while True:
            cap = cv2.VideoCapture(source)
            ok, frame = cap.read()
            if not ok:
                raise SystemExit(f'Cannot read video {source}')
            while ok:
                yield frame
                ok, frame = cap.read()
            cap.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', required=True)
    ap.add_argument('--source', required=True, help='image folder, image or video')
    ap.add_argument('--frames', type=int, default=200)
    ap.add_argument('--warmup', type=int, default=10)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--device', default=None, help="'cpu', '0' (first GPU), or leave empty")
    args = ap.parse_args()

    proc = psutil.Process()
    rss_before = proc.memory_info().rss
    from ultralytics import YOLO
    model = YOLO(args.weights)
    rss_loaded = proc.memory_info().rss

    frames = frame_iterator(args.source)
    kw = dict(imgsz=args.imgsz, device=args.device, verbose=False)
    for _ in range(args.warmup):                         # first runs are slow, ignore them
        model.predict(next(frames), **kw)

    mon = Monitor(proc)
    mon.start()
    latencies = []
    t0 = time.perf_counter()
    for _ in range(args.frames):
        frame = next(frames)
        t = time.perf_counter()
        model.predict(frame, **kw)
        latencies.append((time.perf_counter() - t) * 1000)
    wall = time.perf_counter() - t0
    mon.stop()
    mon.join()

    cores = psutil.cpu_count(logical=True)
    cpu_one_core = statistics.mean(mon.cpu_samples) if mon.cpu_samples else float('nan')
    latencies.sort()
    p95 = latencies[int(0.95 * (len(latencies) - 1))]

    print('\n=========== RESULTS ===========')
    print(f'Frames measured     : {args.frames}   (device: {args.device or "auto"}, imgsz {args.imgsz})')
    print(f'Latency per frame   : mean {statistics.mean(latencies):.1f} ms | '
          f'median {statistics.median(latencies):.1f} | p95 {p95:.1f} | max {latencies[-1]:.1f}')
    print(f'Throughput          : {args.frames / wall:.1f} frames/s')
    print(f'CPU (this process)  : {cpu_one_core:.0f}% of one core  =  '
          f'{cpu_one_core / cores:.0f}% of the whole CPU ({cores} threads)')
    print(f'RAM, before model   : {rss_before / MB:.0f} MB')
    print(f'RAM, model loaded   : {rss_loaded / MB:.0f} MB   (model itself ~{(rss_loaded - rss_before) / MB:.0f} MB)')
    print(f'RAM, peak running   : {mon.peak_rss / MB:.0f} MB')
    print(f'RAM, system total   : {psutil.virtual_memory().total / MB:.0f} MB '
          f'({psutil.virtual_memory().percent:.0f}% in use now)')
    try:
        import torch
        if torch.cuda.is_available() and args.device != 'cpu':
            print(f'GPU memory (torch)  : peak allocated {torch.cuda.max_memory_allocated() / MB:.0f} MB, '
                  f'reserved {torch.cuda.max_memory_reserved() / MB:.0f} MB')
    except ImportError:
        pass
    print('Latency target from the paper: 80 ms (p95).')


if __name__ == '__main__':
    main()