"""Stone dust. Eight little clouds, folded by turbulence and lit from six sides, laid out like cotton.webp so the same trick can light them.
python dust.py out.webp"""
import numpy as np, sys
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy import fft
from concurrent.futures import ThreadPoolExecutor
N, C = 144, 192
F = np.sqrt(sum(np.meshgrid(fft.fftfreq(N, 1 / N) ** 2, fft.fftfreq(N, 1 / N) ** 2, fft.rfftfreq(N, 1 / N) ** 2, indexing='ij'))).astype(np.float32)
def field(R, k):
    # smooth noise with about k bumps across
    z = fft.irfftn(fft.rfftn(R.normal(size=(N, N, N)).astype(np.float32)) * np.exp(-((F - k * .5) / (k * .28 + .4)) ** 2), (N, N, N)); return (z - z.mean()) / z.std()
def shape(i):
    R = np.random.default_rng(700 + i); P = np.stack(np.mgrid[:N, :N, :N].astype(np.float32)) / N * 2 - 1
    # folded over and over: every fold is finer and weaker
    for k, a in ((2, .23), (4, .13), (8, .062), (15, .030), (28, .014)): P = P + a * np.stack([field(R, k) for _ in range(3)])
    d = np.zeros((N, N, N)); wide = 1.15 if i % 2 else .95
    for _ in range(9): c = R.normal(size=3) * (.21 * wide, .16, .16); r = R.uniform(.16, .34); d += R.uniform(.6, 1.1) * np.exp(-((P - c[:, None, None, None]) ** 2).sum(0) / (r * r))
    d = np.clip(d - .16, 0, None); d = d / (d + .55); d *= np.clip(.78 + .30 * field(R, 11) + .20 * field(R, 24), .08, 1.6)
    q = np.stack(np.mgrid[:N, :N, :N]) / N * 2 - 1; e = np.clip((1 - np.abs(q).max(0)) / .16, 0, 1); return gaussian_filter(d * e * e * (3 - 2 * e), .6)
def render(i):
    v = shape(i); v = v / np.percentile(v[v > .02], 92); dens = .030
    def light(ax, rev):
        q = np.flip(v, ax) if rev else v; a = np.cumsum(q, ax) - q * .5; a = np.flip(a, ax) if rev else a; return .66 * np.exp(-a * dens * 1.5) + .24 * np.exp(-a * dens * .5) + .10 * np.exp(-a * dens * .12)
    al = 1 - np.exp(-v * dens * 1.6); T = np.cumprod(1 - al[:, :, ::-1], 2); T = np.concatenate([np.ones_like(T[:, :, :1]), T[:, :, :-1]], 2)[:, :, ::-1]; W = T * al; A = W.sum(2); out = []
    for ax, rev in ((0, True), (0, False), (1, True), (1, False), (2, True), (2, False)): L = (W * light(ax, rev)).sum(2); k = A > .02; g = L / np.maximum(A, 1e-4); b = gaussian_filter(np.where(k, g, 0), 6) / np.maximum(gaussian_filter(k * 1., 6), 1e-4); out.append(np.where(k, g, np.where(b > 0, b, .5)))
    z = lambda a: np.asarray(Image.fromarray(np.clip(np.rot90(a), 0, 1).astype(np.float32)).resize((C, C), Image.LANCZOS)); print(i, 'alpha', round(float(A.max()), 2), 'light', [round(float(o[A > .3].mean()), 2) for o in out], flush=True); return [z(o) for o in out] + [z(A / A.max())]
if __name__ == '__main__':
    with ThreadPoolExecutor(4) as ex: cells = list(ex.map(render, range(8)))
    sheet = np.zeros((C * 6, C * 4, 3))
    for i, c in enumerate(cells):
        x, y = i % 4 * C, i // 4 * C
        for k, ch in enumerate(((0, 1, 2), (3, 4, 5), (6, 6, 6))): sheet[y + k * 2 * C:y + k * 2 * C + C, x:x + C] = np.stack([c[j] for j in ch], 2)
    Image.fromarray((np.clip(sheet, 0, 1) * 255).round().astype(np.uint8)).save(sys.argv[1], quality=84, method=6)
