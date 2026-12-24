"""Cotton. Thousands of curly fibres are laid into a small volume, then lit from six sides, so a flat card can take any light.
python cotton.py out.webp"""
import numpy as np, numba as nb, sys
from PIL import Image
from scipy.ndimage import gaussian_filter
from concurrent.futures import ThreadPoolExecutor
N, C = 224, 256
@nb.njit(fastmath=True)
def lay(vol, P, w):
    n = vol.shape[0]
    for i in range(len(P)):
        x, y, z = P[i, 0], P[i, 1], P[i, 2]; a, b, c = int(x), int(y), int(z)
        if a < 1 or b < 1 or c < 1 or a > n - 3 or b > n - 3 or c > n - 3: continue
        u, v, q = x - a, y - b, z - c
        for d in range(8): i0, j0, k0 = d & 1, d >> 1 & 1, d >> 2; vol[a + i0, b + j0, c + k0] += w[i] * (u if i0 else 1 - u) * (v if j0 else 1 - v) * (q if k0 else 1 - q)
def fibres(R, n, seeds, spread, length, curl, steps=70, ends=1.):
    s = R.integers(len(seeds), size=n); p = seeds[s, :3] + R.normal(size=(n, 3)) * seeds[s, 3:4] * spread; d = R.normal(size=(n, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True); ax = R.normal(size=(n, 3)); ax /= np.linalg.norm(ax, axis=1, keepdims=True); L = length * R.uniform(.4, 1.5, n) / steps; k = curl * R.uniform(.3, 1.6, n) / steps * 6.28; out, w = [], []
    for t in range(steps):
        c, si = np.cos(k)[:, None], np.sin(k)[:, None]; d = d * c + np.cross(ax, d) * si + ax * (ax * d).sum(1, keepdims=True) * (1 - c); ax += R.normal(size=(n, 3)) * .16; ax /= np.linalg.norm(ax, axis=1, keepdims=True)
        pull = seeds[s, :3] - p; r = np.linalg.norm(pull, axis=1, keepdims=True); d += pull / np.maximum(r, 1e-6) * np.clip(r / seeds[s, 3:4] - 1.0, 0, 1.4) * .10; d /= np.linalg.norm(d, axis=1, keepdims=True); p = p + d * L[:, None]; out.append(p.copy()); w.append(np.full(n, 1. if t < steps * .8 else ends))
    return np.concatenate(out), np.concatenate(w)
def shape(i):
    R = np.random.default_rng(40 + i)
    if i < 6:
        k = [13, 11, 15, 10, 17, 12][i]; sx = [(1, 1, 1), (1.45, .72, .9), (1, .85, 1), (.85, 1.25, .9), (1.25, .95, 1), (1.55, .55, .8)][i]; s = np.c_[R.normal(size=(k, 3)) * .165 * np.array(sx), R.uniform(.055, .125, k) ** 1.0]; s[0] = (0, 0, 0, .13)
        P, w = fibres(R, 5200, s, .62, .40, 1.2); P2, w2 = fibres(R, 1500, s, 1.25, .60, .8, ends=.6); lo, hi = np.percentile(P, 1.5, 0), np.percentile(P, 98.5, 0); f = lambda q: (q - (lo + hi) / 2) * .80 / (hi - lo)[:2].max(); P, P2 = f(P), f(P2); P = np.r_[P, P2]; w = np.r_[w, w2 * .60]
    else:
        # a loose end of thread
        t = np.linspace(0, 1, 2600); a = t * R.uniform(9, 13); q = np.stack([(t - .5) * 1.1 + .10 * np.sin(a * 1.3 + i), .20 * np.sin(a * .8) * (.4 + t) + .05 * np.sin(a * 2.7), .1 * np.cos(a)], 1); O = [q + .0135 * np.stack([0 * t, np.sin(t * 190 + o), np.cos(t * 190 + o)], 1) for o in (0, 2.09, 4.19)]; P = np.concatenate([o + R.normal(size=o.shape) * .0045 for o in O for _ in range(9)]); w = np.ones(len(P)) * 2.2; fr = q[-1] + np.cumsum(np.r_[np.zeros((1, 3)), R.normal(size=(1, 3)) * 0], 0)[0]; F, wf = fibres(R, 60, np.r_[fr, .03][None], .2, .16, .5); P = np.r_[P, F]; w = np.r_[w, wf]
    v = np.zeros((N, N, N), np.float32); lay(v, (P * .86 + .5) * N, w); return v if i > 5 else v * .8 + gaussian_filter(v, 2.2) * .35 + gaussian_filter(v, 6) * .35
def render(i):
    v = shape(i); m = np.percentile(v[v > .05], 90); v = v / m; dens = .058 if i < 6 else .5; e = 2.2 / N
    def light(axis, rev):
        q = np.flip(v, axis) if rev else v; a = np.cumsum(q, axis) - q * .5; a = np.flip(a, axis) if rev else a; a = gaussian_filter(a, .8); return .60 * np.exp(-a * dens * 1.25) + .28 * np.exp(-a * dens * .34) + .12 * np.exp(-a * dens * .08)
    # x right, y up, z towards the eye
    al = 1 - np.exp(-v * dens * 1.9); T = np.cumprod(1 - al[:, :, ::-1], 2); T = np.concatenate([np.ones_like(T[:, :, :1]), T[:, :, :-1]], 2)[:, :, ::-1]; W = T * al; A = W.sum(2); out = []
    for ax, rev in ((0, True), (0, False), (1, True), (1, False), (2, True), (2, False)): L = (W * light(ax, rev)).sum(2); f = np.maximum(A, 1e-4); g = L / f; k = A > .03; b = gaussian_filter(np.where(k, g, 0), 7) / np.maximum(gaussian_filter(k * 1., 7), 1e-4); out.append(np.where(k, g, np.where(b > 0, b, .5)))
    z = lambda a: np.asarray(Image.fromarray(np.clip(np.rot90(a), 0, 1).astype(np.float32)).resize((C, C), Image.LANCZOS)); e = np.clip((np.abs(np.mgrid[:C, :C] - C / 2 + .5).max(0) - C / 2 + 12) / 8, 0, 1); print(i, 'alpha', round(float(A.max()), 2), 'light', [round(float(o[A > .5].mean()), 2) for o in out], flush=True); return [z(o) for o in out] + [z(A) * (1 - e)]
if __name__ == '__main__':
    with ThreadPoolExecutor(4) as ex: cells = list(ex.map(render, range(8)))
    sheet = np.zeros((C * 6, C * 4, 3))
    for i, c in enumerate(cells):
        x, y = i % 4 * C, i // 4 * C
        for k, ch in enumerate(((0, 1, 2), (3, 4, 5), (6, 6, 6))): sheet[y + k * 2 * C:y + k * 2 * C + C, x:x + C] = np.stack([c[j] for j in ch], 2)
    Image.fromarray((np.clip(sheet, 0, 1) * 255).round().astype(np.uint8)).save(sys.argv[1], quality=88, method=6)
