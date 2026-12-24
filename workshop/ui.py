"""Menu pieces: leather patches with real stitches, and a brass plate.
Each patch is a nine-slice picture: the corners stay as they are, the middle repeats.   python ui.py outfolder"""
import sys, numpy as np
from PIL import Image
from scipy import ndimage as nd
from scipy.spatial import cKDTree
def sm(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
lin = lambda *c: np.where((q := np.array(c, float) / 255) <= .04045, q / 12.92, ((q + .055) / 1.055) ** 2.4)
srgb = lambda c: np.where((c := np.clip(c, 0, 1)) <= .0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - .055)

class Patch:
    """fields that repeat every (pw, ph) pixels, seen through a window with corners c around the middle"""
    def __init__(s, c, pw, ph, seed): s.c, s.pw, s.ph, s.seed = c, pw, ph, seed; s.W, s.H = pw + 2 * c, ph + 2 * c; s.X, s.Y = np.meshgrid(np.arange(s.W) + .5, np.arange(s.H) + .5); s.ix = ((s.X - c) % pw).astype(int); s.qh = max(ph, 128) if ph >= 100 else 128; s.iy = ((s.Y - c) % s.qh).astype(int); s.n = 0
    def rnd(s): s.n += 1; return np.random.default_rng(s.seed * 100 + s.n)
    def noise(s, size, beta=2., ax=1., ay=1.):
        """a cloud whose biggest lumps are size pixels"""
        r = s.rnd(); fx = np.fft.rfftfreq(s.pw)[None] / ax; fy = np.fft.fftfreq(s.qh)[:, None] / ay; f = np.hypot(fx, fy); f[0, 0] = 1e9; a = np.where(f > .7 / size, f, 1e9) ** (-beta / 2) * np.exp(-(f / .42) ** 4); t = np.fft.irfft2((r.normal(size=a.shape) + 1j * r.normal(size=a.shape)) * a, s=(s.qh, s.pw)); t -= t.mean(); return (t / t.std())[s.iy, s.ix]
    def cells(s, size):
        n = int(s.pw * s.qh / size ** 2); p = s.rnd().random((n, 2)) * [s.pw, s.qh]; g = np.stack(np.meshgrid(np.arange(s.pw) + .5, np.arange(s.qh) + .5), -1).reshape(-1, 2)
        for _ in range(2): q = cKDTree(p, boxsize=[s.pw, s.qh]).query(g)[1]; d = g - p[q]; d -= np.round(d / [s.pw, s.qh]) * [s.pw, s.qh]; k = np.maximum(np.bincount(q, minlength=n), 1); p = (p + np.stack([np.bincount(q, d[:, j], n) / k for j in (0, 1)], 1) * .6) % [s.pw, s.qh]
        d, i = cKDTree(p, boxsize=[s.pw, s.qh]).query(g, k=2); v = s.rnd().normal(size=n); return (d[:, 1] - d[:, 0]).reshape(s.qh, s.pw)[s.iy, s.ix], v[i[:, 0]].reshape(s.qh, s.pw)[s.iy, s.ix]
    def rim(s, r, wob=0): x, y = abs(s.X - s.W / 2) - s.W / 2 + r + 1.5, abs(s.Y - s.H / 2) - s.H / 2 + r + 1.5; return r - np.hypot(np.maximum(x, 0), np.maximum(y, 0)) - np.minimum(np.maximum(x, y), 0) + wob
    def seam(s, r, inset, step):
        """how far along the sewing line, in stitches, and how far beside it"""
        a = r - inset; c = s.c; x, y = np.minimum(s.X, s.W - s.X), np.minimum(s.Y, s.H - s.Y); top = (y < x) if s.H >= s.W else (y < x); flat = c - r; Lc = flat + a * np.pi / 2 + flat; k = Lc / max(1, round(Lc / step))
        dx, dy = r - x, r - y; arc = (dx > 0) & (dy > 0); th = np.arctan2(dx, dy); u = np.where(arc, flat + th * a, np.where(top, c - x, flat + a * np.pi / 2 + (y - r))); v = np.where(arc, np.hypot(dx, dy) - a, np.where(top, inset - y, inset - x)); inmid = np.where(top, x > c, y > c); u = np.where(inmid, np.where(top, (s.X - c) % s.pw, (s.Y - c) % max(s.ph, 1)) / step, u / k); return u, v

def light(col, h, rough, metal, L=(-.50, -.72, .62), amb=.30, key=2.5, shadow=1., env=None):
    gx, gy = nd.sobel(h, 1) / 8, nd.sobel(h, 0) / 8; N = np.stack([-gx, -gy, np.ones_like(h)], -1); N /= np.linalg.norm(N, axis=-1, keepdims=True); L = np.array(L) / np.linalg.norm(L); V = np.array([0, 0, 1.]); H = L + V; H /= np.linalg.norm(H); nl, nh, nv = np.clip(N @ L, 0, 1), np.clip(N @ H, 0, 1), np.clip(N[..., 2], .05, 1)
    sh = np.ones_like(h); yy, xx = np.mgrid[0:h.shape[0], 0:h.shape[1]].astype(float)
    for t in (1., 2, 3, 4.5, 6, 8, 11, 15): q = nd.map_coordinates(h, [yy + L[1] / np.hypot(*L[:2]) * t, xx + L[0] / np.hypot(*L[:2]) * t], order=1, mode='nearest'); sh = np.minimum(sh, 1 - np.clip((q - h - t * L[2] / np.hypot(*L[:2]) * .55) / 1.2, 0, 1) * shadow)
    ao = np.ones_like(h)
    for k, w in ((2, .30), (5, .22), (12, .12)): ao *= 1 / (1 + w * np.clip(nd.gaussian_filter(h, k, mode='nearest') - h, 0, 9))
    a2 = np.clip(rough, .08, 1) ** 4; D = a2 / (np.pi * (nh * nh * (a2 - 1) + 1) ** 2 + 1e-6); F0 = (.045 * (1 - metal))[..., None] + col * metal[..., None]; k = (np.clip(rough, .1, 1) + 1) ** 2 / 8; G = 1 / ((nl * (1 - k) + k) * (nv * (1 - k) + k)) / 4; warm = np.array([1., .80, .58]); sky = amb * (.65 + .35 * -N[..., 1])[..., None] * np.array([1., .92, .84]); o = col * (1 - metal)[..., None] * (sky * ao[..., None] + (nl * sh)[..., None] * warm * key / np.pi) + F0 * (D * G * nl * sh)[..., None] * warm * key
    if env is not None: o += F0 * env(N)[..., None] * ao[..., None] * np.array([1., .88, .72])
    o = o * (2.51 * o + .03) / (o * (2.43 * o + .59) + .14); return srgb(o)
def save(rgb, a, path, q=86): Image.fromarray((np.dstack([rgb, np.clip(a, 0, 1)]) * 255 + .5).astype(np.uint8)).save(path, quality=q, method=6, alpha_quality=90); print(path, rgb.shape)

def leather(path, c, pw, ph, r, base, dark, inset=15, step=16, seed=1, grain=5.2, thread=(222, 202, 160), worn=1., disc=False):
    s = Patch(c, pw, ph, seed); d = s.rim(r, s.noise(60, 2.4) * .7)
    if disc: q = np.hypot(s.X - s.W / 2, s.Y - s.H / 2); d = r - q + s.noise(60, 2.4) * .7
    g, v = s.cells(grain); big = s.noise(150, 2.8); mid = s.noise(26, 2.0); fine = s.noise(4, .6); cr = np.exp(-(np.abs(s.noise(90, 2.6)) / .035) ** 2) * sm(-.2, 1.2, s.noise(120, 2)) + .6 * np.exp(-(np.abs(s.noise(50, 2.4)) / .05) ** 2) * sm(.3, 1.5, s.noise(90, 2))
    peb = sm(0, grain * .50, g); h = peb * .85 + v * .10 + mid * .35 + big * .5 + fine * .06 - cr * 1.6; edge = 1 - sm(0, 9, d); h = h * (1 - .7 * edge) - edge ** 2 * 7
    if disc: n = round(2 * np.pi * (r - inset) / step); u, w = np.arctan2(s.X - s.W / 2, s.H / 2 - s.Y) / 2 / np.pi * n, q - (r - inset)
    else: u, w = s.seam(r, inset, step)
    ch = np.exp(-(w / 4.2) ** 2); h -= ch * 2.6; h -= .8 * np.exp(-((w - 9) / 1.6) ** 2)
    f = u % 1 - .5; k = np.floor(u); jit = np.sin(k * 12.9898) * 43758.5453 % 1; q = np.abs(f) * step - step * .27; y = w + f * 2.4 + (jit - .5) * .9; cap = np.hypot(np.maximum(q, 0), y) - 2.5; T = sm(.6, -.6, cap); th = np.sqrt(np.clip(1 - np.clip(1 + cap / 2.5, 0, 1) ** 2, 0, 1)) * 3.0 + .5 * np.sin((f * step + y * 1.1) * 1.9); hole = np.exp(-((np.abs(f) * step - step / 2) ** 2 + w ** 2) / 4.2); h -= hole * 3.4; h = h * (1 - T) + (nd.gaussian_filter(h, 3) + 1.6 + th) * T
    wear = np.clip(sm(.2, 1.9, big * .5 + mid * .6 + .25 * peb) * .55 * worn + np.exp(-((d - 5) / 3.4) ** 2) * .5 * worn, 0, 1); base, dark = lin(*base), lin(*dark); col = dark + (base - dark) * np.clip(.62 + .16 * big + .10 * mid + .10 * v + .20 * (peb - .6), 0, 1.3)[..., None]; col = col + (base * 1.9 + .012 - col) * (wear * .42)[..., None]; col *= (1 - .55 * cr - .40 * (1 - peb) * .7)[..., None]; col *= (1 - .55 * ch - .5 * hole)[..., None]; tc = lin(*thread) * (.70 + .30 * np.sin((f * step + y * 1.1) * 1.9))[..., None] * (.80 + .3 * jit)[..., None]; col = col * (1 - T[..., None]) + tc * T[..., None]
    ro = np.clip(.52 - .10 * wear + .10 * (1 - peb) + .05 * mid, .3, 1) * (1 - T) + .9 * T; im = light(np.clip(col, 0, 1), h * .9, ro, np.zeros_like(h)); save(im, sm(-.7, .9, d), path); return s
def brass(path, c, pw, ph, r, seed=9):
    s = Patch(c, pw, ph, seed); d = s.rim(r, s.noise(40, 2.2) * .3); br = s.noise(60, 1.1, ax=.06, ay=1.); big = s.noise(110, 2.6); mid = s.noise(22, 2.); pit = sm(1.3, 2.4, s.noise(6, 1.)); sc = np.zeros_like(d); R = s.rnd()
    for _ in range(26): a = R.uniform(-.9, .9); x0, y0 = R.uniform(0, s.pw), R.uniform(0, s.H); l = R.uniform(10, 60); X = (s.X - c - x0 + s.pw / 2) % s.pw - s.pw / 2; t = X * np.cos(a) + (s.Y - y0) * np.sin(a); n = -X * np.sin(a) + (s.Y - y0) * np.cos(a); sc += np.exp(-(n / .7) ** 2) * sm(l, l * .7, abs(t)) * R.uniform(.3, 1)
    h = br * .05 + mid * .05 + big * .40 - pit * .30 - np.clip(sc, 0, 1) * .5; e = 1 - sm(0, 7, d); h -= e ** 2 * 6.5; gr = np.exp(-((d - 12.5) / 1.5) ** 2); h -= gr * 1.9; riv = np.zeros_like(d)
    for sx in (-1, 1): q = np.hypot(s.X - (s.W / 2 + sx * (s.W / 2 - 27)), s.Y - s.H / 2); m = sm(8.4, 7.4, q); riv = np.maximum(riv, m); h = h * (1 - m) + (2.2 + 7.6 * np.sqrt(np.clip(1 - (q / 8.6) ** 2, 0, 1)) + mid * .1) * m - 2.6 * np.exp(-((q - 9.6) / 1.5) ** 2)
    old = np.clip(sm(-.3, 1.7, big * .8 + mid * .5) * .62 + e * .35 + gr * .6 + pit * .8 + .25 * sm(20, 0, d) * sm(-.6, .8, mid), 0, 1); col = lin(196, 154, 96) * (1 + .05 * br)[..., None]; col = col + (lin(58, 38, 22) - col) * old[..., None]; me = 1 - .75 * old; ro = np.clip(.34 + .28 * old + .05 * mid, .2, 1)
    env = lambda N: .16 + .80 * np.exp(-((s.Y / s.H - .24 + N[..., 1] * .8) / .20) ** 2) + .25 * np.exp(-((s.Y / s.H - .80 + N[..., 1] * .8) / .16) ** 2); im = light(np.clip(col, 0, 1), h * .8, ro, me, env=env, amb=.35, key=1.5); save(im, sm(-.7, .9, d), path)

if __name__ == '__main__':
    out = sys.argv[1]
    leather(f'{out}/card.webp', 96, 320, 320, 44, (62, 40, 28), (26, 16, 12), 22, 20, 1, 6.0, worn=.7)
    leather(f'{out}/patch.webp', 48, 192, 16, 26, (128, 74, 42), (56, 28, 17), 13, 16, 2, 4.6)
    leather(f'{out}/round.webp', 8, 200, 200, 106, (128, 74, 42), (56, 28, 17), 17, 18, 3, 5.0, disc=True)
    brass(f'{out}/brass.webp', 56, 192, 16, 14)
