#!/usr/bin/env python3
"""Train YOLOv8 for the Living Map Writer robot. Run after prepare_dataset.py.
    python Train_Yolo.py
Classes: 0 human, 1 fire, 2 smoke, 3 water
CRDT event_code mapping: human->0x01, fire/smoke->0x02, water->0x03
"""
import os
os.environ['PIN_MEMORY'] = 'False'   # fixes Windows "CUDA error: resource already mapped"

from pathlib import Path
from ultralytics import YOLO

MODEL = 'yolov8s.pt'   # use yolov8n.pt if you must hit the 80 ms budget on a weak board
EPOCHS, IMGSZ, BATCH, WORKERS = 60, 640, 16, 4


def main():
    model = YOLO(MODEL)
    results = model.train(
        data='data.yaml', epochs=EPOCHS, imgsz=IMGSZ, batch=BATCH,
        workers=WORKERS, patience=15, name='livingmap', seed=42,
        # augmentation suited to rubble / low light / smoke
        hsv_h=0.015, hsv_s=0.6, hsv_v=0.5, degrees=10, translate=0.1,
        scale=0.5, fliplr=0.5, mosaic=1.0, mixup=0.1, close_mosaic=10,
    )
    # Ultralytics decides the output folder (e.g. runs/detect/livingmap), so ask it
    best = Path(results.save_dir) / 'weights' / 'best.pt'
    print('Best weights:', best)
    model = YOLO(str(best))

    print('\n=== TEST SET (all sources) ===')
    model.val(data='data.yaml', split='test', imgsz=IMGSZ, workers=WORKERS)

    for lst in sorted(Path('dataset/test_lists').glob('*.txt')):
        print(f'\n=== TEST: {lst.stem} only ===')
        tmp = Path(f'_tmp_{lst.stem}.yaml')
        tmp.write_text(
            f"path: {Path('dataset').resolve()}\ntrain: images/train\nval: {lst.resolve()}\n"
            "names: {0: human, 1: fire, 2: smoke, 3: water}\n")
        model.val(data=str(tmp), imgsz=IMGSZ, workers=WORKERS)
        tmp.unlink()

    model.export(format='onnx', imgsz=IMGSZ)
    # model.export(format='engine', half=True, imgsz=IMGSZ)   # run on the Jetson

if __name__ == '__main__':
    main()