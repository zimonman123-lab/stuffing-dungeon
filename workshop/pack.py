"""Shrinks the surfaces for the web. name_c: colour. name_n: grey, normal x over normal y over (roughness | occlusion), so nothing is lost to colour compression."""
import sys, os, json
import numpy as np
from PIL import Image
src, dst = sys.argv[1], sys.argv[2]; names = ['castle', 'flags', 'planks', 'iron', 'rock', 'padding', 'steel', 'stone', 'cloth']; tot = {}
for sz, d in ((1, 'hi'), (2, 'lo')):
    os.makedirs(f'{dst}/{d}', exist_ok=True); n = 0
    for k in names:
        c = Image.open(f'{src}/{k}_a.png').convert('RGB'); N = np.asarray(Image.open(f'{src}/{k}_n.png').convert('RGB')).astype(np.float32); R = np.asarray(Image.open(f'{src}/{k}_r.png').convert('RGB')).astype(np.float32); H, W = R.shape[:2]
        half = lambda a, s: a.reshape(a.shape[0] // s, s, a.shape[1] // s, s).mean((1, 3)) if s > 1 else a
        c = c.resize((W // sz, H // sz), Image.LANCZOS) if sz > 1 else c; c.save(f'{dst}/{d}/{k}_c.webp', quality=80, method=6)
        s = np.concatenate([half(N[..., 0], sz), half(N[..., 1], sz), np.concatenate([half(R[..., 0], 2 * sz), half(N[..., 2], 2 * sz)], 1)], 0); Image.fromarray(np.clip(s + .5, 0, 255).astype(np.uint8)).save(f'{dst}/{d}/{k}_n.webp', quality=76 if sz == 1 else 84, method=6); n += os.path.getsize(f'{dst}/{d}/{k}_c.webp') + os.path.getsize(f'{dst}/{d}/{k}_n.webp')
    tot[d] = n
json.dump({k: json.load(open(f'{src}/{k}_rects.json')) for k in names if os.path.exists(f'{src}/{k}_rects.json')}, open(f'{dst}/blocks.json', 'w'), separators=(',', ':')); print(tot)
