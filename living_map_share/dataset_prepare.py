#!/usr/bin/env python3
"""
Build ONE clean YOLO dataset from several sources.

Edit SOURCES below, then run:   python3 prepare_dataset.py
Creates:
  dataset/images|labels/{train,val,test}/
  dataset/test_lists/<source>.txt   (lets you test on ONE source later)
  data.yaml                          (ready for train_yolo.py)

Rules that stop you from fooling yourself:
  * Frames from the same video stay in the same split. Name frames like
    video03_000120.jpg and set group_frames=True, otherwise near-identical
    frames land in train AND test and the score is fake.
  * Synthetic / aerial sources get a test ratio of 0, so the test set only
    holds images that look like what the robot really sees.
  * A missing label file = "no objects in this image" (a negative example).
"""
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import yaml

OUT = Path('dataset')
SEED = 42
CLASS_NAMES = ['human', 'fire', 'smoke', 'water']   # class ids 0..3
SPLITS = ('train', 'val', 'test')
IMG_EXT = {'.jpg', '.jpeg', '.png', '.bmp'}

SOURCES = [
    {   # D-Fire: real fire/smoke photos + ~9,800 images with neither (negatives).
        # VERIFY class order in its readme, then check inspect/dfire.jpg.
        'name': 'dfire',
        'images': 'raw/dfire', 'labels': 'raw/dfire',
        'map': {0: 2, 1: 1},   # assumed smoke=0 -> 2, fire=1 -> 1
        'max_images': 8000,
        'ratios': (0.85, 0.10, 0.05),
        'group_frames': False,
    },
    {   # Roboflow fire-smoke-mx4z8: names = ['fire', 'smoke'] -> fire=0, smoke=1
        'name': 'firesmoke',
        'enabled': False,   # BAD: annotation boxes/labels are burned into the pixels
        'images': 'raw/fire_smoke', 'labels': 'raw/fire_smoke',
        'map': {0: 1, 1: 2},               # fire->1, smoke->2
        'max_images': 4000,
        'ratios': (0.85, 0.10, 0.05),
        'group_frames': False,
    },
    {   # Roboflow human-fall: names = ['Fall-Detected', 'Person']
        # Both become "human" (a fallen person is exactly the USAR target).
        'name': 'humanfall',
        'images': 'raw/human_fall', 'labels': 'raw/human_fall',
        'map': {0: 0, 1: 0},
        'max_images': 3000,
        'ratios': (0.8, 0.1, 0.1),
        'group_frames': False,
    },
    {   # Roboflow flood-warning: names = ['Flood-Area']. May be polygons:
        # remap_label() converts polygons to bounding boxes automatically.
        'name': 'flood',
        'enabled': False,   # BAD: few repeated scenes, scene-sized boxes
        'images': 'raw/flood', 'labels': 'raw/flood',
        'map': {0: 3},
        'max_images': 1500,
        'ratios': (0.8, 0.1, 0.1),
        'group_frames': False,
    },
    {   # Roboflow water-puddle (projects-pwwbs): standing water. Unzip to raw/puddle.
        # CHECK raw/puddle/data.yaml: if the puddle class is not id 0, edit 'map'.
        'name': 'puddle',
        'images': 'raw/puddle', 'labels': 'raw/puddle',
        'map': {0: 3},
        'max_images': 2000,
        'ratios': (0.8, 0.1, 0.1),
        'group_frames': False,
    },
    {   # OPTIONAL: Roboflow water-leak (school-yfphj). Unzip to raw/waterleak.
        # Skipped automatically if the folder is missing.
        'name': 'waterleak',
        'images': 'raw/waterleak', 'labels': 'raw/waterleak',
        'map': {0: 3},
        'max_images': 1500,
        'ratios': (0.8, 0.1, 0.1),
        'group_frames': False,
    },
    {   # OPTIONAL: C2A synthetic aerial humans (skipped if folder missing)
        'name': 'c2a',
        'images': 'raw/c2a/images', 'labels': 'raw/c2a/labels',
        'map': {0: 0},
        'max_images': 3000,
        'ratios': (0.9, 0.1, 0.0),
        'group_frames': False,
    },
    {   # YOUR OWN robot-camera images: most valuable data (skipped if missing)
        'name': 'mine',
        'images': 'raw/mine/images', 'labels': 'raw/mine/labels',
        'map': {0: 0, 1: 1, 2: 2, 3: 3},
        'ratios': (0.60, 0.15, 0.25),
        'group_frames': True,
    },
]


def group_of(stem, group_frames):
    stem = re.sub(r'^[0-9a-fA-F]{8}-', '', stem)
    stem = stem.split('.rf.')[0]      # Roboflow augmented copies stay with their original
    return stem.rsplit('_', 1)[0] if group_frames and '_' in stem else stem


def label_path_for(p, img_dir, lab_dir):
    cand = lab_dir / p.relative_to(img_dir).with_suffix('.txt')
    if cand.exists():
        return cand
    parts = list(p.with_suffix('.txt').parts)      # Roboflow: .../train/images/x.jpg
    for i in range(len(parts) - 2, -1, -1):
        if parts[i] == 'images':
            parts[i] = 'labels'
            return Path(*parts)
    return cand


def remap_label(path, mapping):
    """Return label lines with our class ids; None if the file is missing.
    Handles boxes (5 fields, or 6 with C2A pose) AND polygons (-> bounding box)."""
    if not path.exists():
        return None
    out = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cid = int(float(parts[0]))
        if cid not in mapping:
            continue
        if len(parts) in (5, 6):
            box = parts[1:5]
        elif len(parts) >= 7 and (len(parts) - 1) % 2 == 0:   # polygon -> bbox
            xs = [float(v) for v in parts[1::2]]
            ys = [float(v) for v in parts[2::2]]
            x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
            box = [f'{(x0+x1)/2:.6f}', f'{(y0+y1)/2:.6f}',
                   f'{x1-x0:.6f}', f'{y1-y0:.6f}']
        else:
            continue
        out.append(' '.join([str(mapping[cid])] + box))
    return out


def main():
    random.seed(SEED)
    if OUT.exists():
        shutil.rmtree(OUT)
    for s in SPLITS:
        (OUT / 'images' / s).mkdir(parents=True)
        (OUT / 'labels' / s).mkdir(parents=True)
    (OUT / 'test_lists').mkdir()

    inst = {s: Counter() for s in SPLITS}          # instances per class
    n_img, n_neg = Counter(), Counter()
    test_lists = defaultdict(list)

    for src in SOURCES:
        if not src.get('enabled', True):
            print(f"[off]  {src['name']}: disabled in SOURCES")
            continue
        img_dir, lab_dir = Path(src['images']), Path(src['labels'])
        if not img_dir.exists():
            print(f"[skip] {src['name']}: {img_dir} not found")
            continue

        groups = defaultdict(list)
        for p in sorted(img_dir.rglob('*')):
            if p.suffix.lower() in IMG_EXT:
                groups[group_of(p.stem, src.get('group_frames', False))].append(p)

        keys = sorted(groups)
        random.shuffle(keys)
        chosen, total = [], 0
        for k in keys:
            if src.get('max_images') and total >= src['max_images']:
                break
            chosen.append(k)
            total += len(groups[k])

        r_train, r_val, _ = src['ratios']
        cut1 = round(len(chosen) * r_train)
        cut2 = cut1 + round(len(chosen) * r_val)
        missing = 0

        for i, key in enumerate(chosen):
            split = 'train' if i < cut1 else 'val' if i < cut2 else 'test'
            for p in groups[key]:
                rel = p.relative_to(img_dir)
                lines = remap_label(label_path_for(p, img_dir, lab_dir), src['map'])
                if lines is None:
                    lines, missing = [], missing + 1
                stem = f"{src['name']}_{rel.with_suffix('').as_posix().replace('/', '_')}"
                dst_img = OUT / 'images' / split / (stem + p.suffix.lower())
                shutil.copy2(p, dst_img)
                (OUT / 'labels' / split / (stem + '.txt')).write_text(
                    '\n'.join(lines) + ('\n' if lines else ''))
                n_img[split] += 1
                n_neg[split] += (not lines)
                for ln in lines:
                    inst[split][int(ln.split()[0])] += 1
                if split == 'test':
                    test_lists[src['name']].append(str(dst_img.resolve()))

        print(f"[ok]   {src['name']}: {total} images, {missing} without label file")

    for name, paths in test_lists.items():
        (OUT / 'test_lists' / f'{name}.txt').write_text('\n'.join(paths) + '\n')

    cfg = {'path': str(OUT.resolve()), 'train': 'images/train',
           'val': 'images/val', 'test': 'images/test',
           'names': dict(enumerate(CLASS_NAMES))}
    Path('data.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))

    print('\nImages per split :', {s: n_img[s] for s in SPLITS})
    print('Negative images  :', {s: n_neg[s] for s in SPLITS})
    print(f"\n{'instances':<10}" + ''.join(f'{s:>8}' for s in SPLITS))
    for i, name in enumerate(CLASS_NAMES):
        print(f'{name:<10}' + ''.join(f'{inst[s][i]:>8}' for s in SPLITS))
        if inst['train'][i] < 300:
            print(f'  WARNING: few training examples of "{name}"')
        if inst['val'][i] == 0 or inst['test'][i] == 0:
            print(f'  WARNING: "{name}" missing from val or test: its score will be unreliable')
    print('\nWrote data.yaml. Next: python3 train_yolo.py')


if __name__ == '__main__':
    main()