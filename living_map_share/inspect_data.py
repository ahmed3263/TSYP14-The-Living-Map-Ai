#!/usr/bin/env python3
"""See what the model actually trained on.
    python inspect_data.py
Prints label statistics per source/class and saves contact sheets with the boxes
drawn on random training images to inspect/<source>.jpg. Open them and look.
"""
import random
import statistics as st
from collections import defaultdict
from pathlib import Path
from PIL import Image, ImageDraw

NAMES = {0: 'human', 1: 'fire', 2: 'smoke', 3: 'water'}
COL = {0: (0, 200, 255), 1: (255, 60, 0), 2: (170, 170, 170), 3: (0, 90, 255)}
IMG = Path('dataset/images/train')
LAB = Path('dataset/labels/train')
random.seed(1)

stats = defaultdict(list)
by_src = defaultdict(list)
for f in sorted(LAB.glob('*.txt')):
    src = f.stem.split('_')[0]
    by_src[src].append(f)
    for ln in f.read_text().splitlines():
        p = ln.split()
        stats[(src, int(p[0]))].append(float(p[3]) * float(p[4]) * 100)

print(f"{'source':<10}{'class':<7}{'boxes':>6}{'median %':>10}{'mean %':>8}{'>70% of img':>13}")
for (src, c), a in sorted(stats.items()):
    big = sum(v > 70 for v in a) / len(a) * 100
    print(f'{src:<10}{NAMES[c]:<7}{len(a):>6}{st.median(a):>10.1f}{st.mean(a):>8.1f}{big:>12.0f}%')

Path('inspect').mkdir(exist_ok=True)
T, COLS, ROWS = 320, 4, 3
for src, files in by_src.items():
    sheet = Image.new('RGB', (T * COLS, T * ROWS))
    for i, f in enumerate(random.sample(files, min(len(files), COLS * ROWS))):
        img = next((IMG / (f.stem + e) for e in ('.jpg', '.jpeg', '.png', '.bmp')
                    if (IMG / (f.stem + e)).exists()), None)
        if img is None:
            continue
        im = Image.open(img).convert('RGB').resize((T, T))
        d = ImageDraw.Draw(im)
        for ln in f.read_text().splitlines():
            c, x, y, w, h = int(ln.split()[0]), *map(float, ln.split()[1:5])
            d.rectangle([(x - w / 2) * T, (y - h / 2) * T, (x + w / 2) * T, (y + h / 2) * T],
                        outline=COL[c], width=3)
            d.text(((x - w / 2) * T + 3, (y - h / 2) * T + 3), NAMES[c], fill=COL[c])
        sheet.paste(im, ((i % COLS) * T, (i // COLS) * T))
    sheet.save(f'inspect/{src}.jpg')
    print('saved', f'inspect/{src}.jpg')