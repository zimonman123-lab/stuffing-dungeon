"""Thin things that lie on other things: cobwebs, stains, cracks, claw marks, lint. One grey picture, white is where there is something."""
import numpy as np, sys, math
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import gaussian_filter, zoom
rg = np.random.default_rng(11); N = 512; Q = 3
def fbm(n, o=6, p=.55, f=3, seed=0):
    r = np.random.default_rng(seed); a = np.zeros((n, n)); w = 1; t = 0
    for i in range(o): k = min(f * 2 ** i, n // 2); g = r.random((k + 3, k + 3)); z = zoom(g, n / k, order=3)[:n, :n]; a += w * z; t += w; w *= p
    return a / t
def canvas(): im = Image.new('L', (N * Q, N * Q), 0); return im, ImageDraw.Draw(im)
def down(im): return np.asarray(im.resize((N, N), Image.LANCZOS)).astype(np.float32) / 255
def line(d, pts, w, v):
    p = [(x * N * Q, y * N * Q) for x, y in pts]; d.line(p, fill=int(v), width=max(1, int(round(w * Q))), joint='curve')
def web(seed, holes):
    r = np.random.default_rng(seed); im, d = canvas(); nr = r.integers(8, 11); A = np.sort(np.concatenate([[0.015, math.pi / 2 - .015], (np.arange(1, nr - 1) + r.uniform(-.28, .28, nr - 2)) / (nr - 1) * math.pi / 2])); L = r.uniform(.66, .97, nr); L[0] = .98; L[-1] = .95; P = lambda i, t: (math.cos(A[i]) * t, math.sin(A[i]) * t + .05 * t * (1 - t) * math.cos(A[i]))
    for i in range(nr): line(d, [P(i, t) for t in np.linspace(0, L[i], 24)], 1.5, r.uniform(120, 230))
    t = .045
    while t < .95:
        t += r.uniform(.013, .03) * (1 + t)
        for i in range(nr - 1):
            a, b = min(1, t + r.normal(0, .004)), min(1, t + r.normal(0, .004))
            if a > L[i] or b > L[i + 1] or r.random() < holes * (.4 + t): continue
            p, q = P(i, a), P(i + 1, b); s = r.uniform(.10, .30) * math.hypot(p[0] - q[0], p[1] - q[1]); m = lambda k: (p[0] + (q[0] - p[0]) * k - math.cos((A[i] + A[i + 1]) / 2) * s * 4 * k * (1 - k) * .55, p[1] + (q[1] - p[1]) * k - math.sin((A[i] + A[i + 1]) / 2) * s * 4 * k * (1 - k) * .20 + s * .28 * 4 * k * (1 - k)); K = np.linspace(0, 1 if r.random() > .06 else r.uniform(.3, .8), 10); line(d, [m(k) for k in K], 1.05, r.uniform(70, 190))
    for _ in range(9): # hanging dust
        i = r.integers(0, nr); t0 = r.uniform(.2, L[i]); x, y = P(i, t0); l = r.uniform(.05, .22); w = r.uniform(-.02, .02); line(d, [(x + w * k, y + l * k) for k in np.linspace(0, 1, 8)], 1.1, r.uniform(60, 150))
    a = down(im); dust = gaussian_filter(a, 2.2) * .9 * fbm(N, seed=seed) * 1.6; y, x = np.mgrid[0:N, 0:N] / N; rr = np.hypot(x, y); sheet = np.clip(1 - rr / .30, 0, 1) ** 1.5 * (.25 + .5 * fbm(N, seed=seed + 5, f=9)); return np.clip(a + dust + sheet * .55, 0, 1) * np.clip((1 - np.maximum(x, y)) * 40, 0, 1)
def stain(seed, hard):
    y, x = (np.mgrid[0:N, 0:N] / N - .5) * 2; n = fbm(N, 7, .58, 2, seed); r = np.hypot(x, y * 1.1); f = .80 - r * 1.42 + (n - .5) * 2.1; a = np.clip(f / hard, 0, 1); ring = np.exp(-((f - .06) / .05) ** 2) * .35; a = np.clip(a * (.55 + .6 * fbm(N, 6, .6, 6, seed + 1)) + ring, 0, 1); e = np.clip((1 - np.maximum(abs(x), abs(y))) * 6, 0, 1); return a * e
def cracks(seed):
    r = np.random.default_rng(seed); im, d = canvas()
    def go(x, y, a, w, n):
        pts = [(x, y)]
        for i in range(n):
            a += r.normal(0, .42); l = r.uniform(.012, .035); x += math.cos(a) * l; y += math.sin(a) * l; pts.append((x, y)); line(d, pts[-2:], w * (1 - i / n) + .7, 235)
            if r.random() < .13 and w > 1.4: go(x, y, a + r.choice([-1, 1]) * r.uniform(.5, 1.2), w * .6, int((n - i) * .7) + 2)
    for k in range(5): go(.5 + r.normal(0, .02), .5 + r.normal(0, .02), k * 1.256 + r.normal(0, .3), r.uniform(3, 6), 24)
    a = down(im); e = gaussian_filter(a, 4) * .5; y, x = np.mgrid[0:N, 0:N] / N; return np.clip(a + e, 0, 1) * np.clip(np.minimum(np.minimum(x, 1 - x), np.minimum(y, 1 - y)) * 16, 0, 1)
def claws(seed):
    r = np.random.default_rng(seed); im, d = canvas()
    for k in range(4):
        x0 = .2 + k * .17 + r.normal(0, .012); y0 = .10 + abs(k - 1.3) * .055; l = .78 - abs(k - 1.4) * .10; T = np.linspace(0, 1, 90); b = r.uniform(.05, .10)
        for i in range(89): t = T[i]; w = 13 * math.sin(math.pi * min(1, t * 1.15 + .03)) ** .7 * (1 - .55 * t) * (1 + r.normal(0, .10)); line(d, [(x0 + b * math.sin(t * 2.2) - .02 * t, y0 + l * t), (x0 + b * math.sin(T[i + 1] * 2.2) - .02 * T[i + 1], y0 + l * T[i + 1])], w, 245)
    a = down(im); return np.clip(a + gaussian_filter(a, 5) * .35, 0, 1)
def lint(seed):
    r = np.random.default_rng(seed); im, d = canvas(); y, x = (np.mgrid[0:N, 0:N] / N - .5) * 2
    for _ in range(420):
        a = r.uniform(0, 6.28); q = abs(r.normal(0, .17)); px, py = .5 + math.cos(a) * q, .5 + math.sin(a) * q; t = r.uniform(0, 6.28); c = r.normal(0, .35); pts = []
        for i in range(r.integers(10, 26)): pts.append((px, py)); t += c * .3 + r.normal(0, .13); px += math.cos(t) * .011; py += math.sin(t) * .011
        line(d, pts, .8, r.uniform(60, 190))
    a = down(im); b = np.clip(fbm(N, 6, .6, 5, seed) * 1.9 - .55 - np.hypot(x, y) * .85, 0, 1); b = b * (.6 + .6 * fbm(N, 6, .7, 20, seed + 3)); return np.clip(a * .8 + b * 1.1 + gaussian_filter(a, 3) * .6, 0, 1) * np.clip((1 - np.hypot(x, y)) * 5, 0, 1)
C = [web(3, .10), web(8, .34), stain(4, .5), stain(9, .22), stain(15, .9), cracks(5), claws(2), lint(6)]
S = np.concatenate([np.concatenate(C[:4], 1), np.concatenate(C[4:], 1)], 0); im = Image.fromarray((np.clip(S, 0, 1) * 255).astype(np.uint8)); im.convert('RGB').save(sys.argv[1], quality=84, method=6)
if len(sys.argv) > 2: im.resize((1400, 700)).save(sys.argv[2])
