"""Tools for sculpting tileable surfaces. Heights are in metres, a tile is 4 m wide and 2 m high, everything wraps."""
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from PIL import Image

W, H = 2048, 1024          # 512 pixels to the metre
PPM = 512.0
X, Y = np.meshgrid((np.arange(W) + .5) / PPM, (np.arange(H) + .5) / PPM)      # metres; y runs up the wall

def rng(s): return np.random.default_rng(s)
def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def lerp(a, b, t): return a + (b - a) * t
def norm(a): a = a - a.mean(); return a / (a.std() + 1e-9)

def field(seed, beta=2.0, lo=.5, hi=200., ax=1., ay=1., soft=.35):
    """a cloud: random phases under a power law. lo and hi are waves per metre, ax and ay stretch it (bigger = finer along that axis)"""
    r = rng(seed); fx = np.fft.rfftfreq(W, 1 / PPM)[None, :] / ax; fy = np.fft.fftfreq(H, 1 / PPM)[:, None] / ay; f = np.hypot(fx, fy); f[0, 0] = 1e9
    a = f ** (-beta / 2) * smooth(lo * (1 - soft), lo * (1 + soft), f) * (1 - smooth(hi * (1 - soft), hi * (1 + soft), f))
    s = (r.normal(size=a.shape) + 1j * r.normal(size=a.shape)) * a; return norm(np.fft.irfft2(s, s=(H, W)))
def warp(a, dx, dy):
    """dx, dy in metres"""
    yy, xx = np.mgrid[0:H, 0:W]; return nd.map_coordinates(a, [yy + dy * PPM, xx + dx * PPM], order=1, mode='grid-wrap')
def blur(a, s, sy=None):
    """s in metres"""
    return nd.gaussian_filter(a, [(s if sy is None else sy) * PPM, s * PPM], mode='wrap')
def points(n, seed, relax=0):
    p = rng(seed).random((n, 2)) * [4, 2]
    for _ in range(relax):
        q = np.stack([X[::8, ::8].ravel(), Y[::8, ::8].ravel()], 1); i = cKDTree(p, boxsize=[4, 2]).query(q)[1]; d = q - p[i]; d -= np.round(d / [4, 2]) * [4, 2]; m = np.zeros_like(p); c = np.bincount(i, minlength=n)
        for k in range(2): m[:, k] = np.bincount(i, d[:, k], minlength=n)
        p = (p + m / np.maximum(c, 1)[:, None]) % [4, 2]
    return p
def cells(p, dx=0, dy=0, k=2):
    """distance to the nearest and second nearest point, and which one it was"""
    q = np.stack([((X + dx) % 4).ravel(), ((Y + dy) % 2).ravel()], 1); d, i = cKDTree(p, boxsize=[4, 2]).query(q, k=k, workers=4); return [d[:, j].reshape(H, W) for j in range(k)], i[:, 0].reshape(H, W)
def edge(p, dx=0, dy=0):
    """true distance to the border between cells, and the cell"""
    q = np.stack([((X + dx) % 4).ravel(), ((Y + dy) % 2).ravel()], 1); d, i = cKDTree(p, boxsize=[4, 2]).query(q, k=4, workers=4); L = np.array([4, 2]); a = p[i[:, 0]] - q; a -= np.round(a / L) * L; best = np.full(len(q), 9.)
    for j in range(1, 4):
        b = p[i[:, j]] - q; b -= np.round(b / L) * L; n = b - a; l = np.linalg.norm(n, axis=1) + 1e-9; best = np.minimum(best, ((a + b) * .5 * n).sum(1) / l)
    return best.reshape(H, W), i[:, 0].reshape(H, W)
def facets(seed, n, tilt, relax=1, w=.004):
    """broken stone: every cell is its own tilted plane"""
    p = points(n, seed, relax); wx, wy = field(seed + 1, 2.2, 1, 30) * w, field(seed + 2, 2.2, 1, 30) * w; q = np.stack([((X + wx) % 4).ravel(), ((Y + wy) % 2).ravel()], 1); d, i = cKDTree(p, boxsize=[4, 2]).query(q, k=3, workers=4); g = rng(seed + 3).normal(size=(n, 2)) * tilt; o = rng(seed + 4).normal(size=n) * tilt * .12; L = np.array([4, 2]); h = []
    for j in range(3):
        e = q - p[i[:, j]]; e -= np.round(e / L) * L; h.append((e * g[i[:, j]]).sum(1) + o[i[:, j]])
    # the higher of the near planes wins, so the ridges are sharp and the hollows are not
    wgt = np.exp(-(d - d[:, :1]) * 90); return ((np.stack(h, 1) * wgt).sum(1) / wgt.sum(1)).reshape(H, W)
def cracks(seed, n=14, w=.0016, cover=.5):
    """thin dark lines that start and stop"""
    e, _ = edge(points(n, seed, 0), field(seed + 1, 2.4, .7, 40) * .05, field(seed + 2, 2.4, .7, 40) * .05); m = smooth(cover - .1, cover + .5, field(seed + 3, 2, .4, 3)); wd = w * (1 + .6 * field(seed + 4, 1.5, 2, 20)); return np.exp(-(e / np.maximum(wd, .0006)) ** 2) * m
def pits(seed, f=60, amt=1.6):
    a = field(seed, 1.0, f * .5, f * 1.6); return np.clip(a - amt, 0, None)

def normals(h, k=1.0):
    gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * PPM * .5 * k; gy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * PPM * .5 * k; l = np.sqrt(gx * gx + gy * gy + 1); return np.stack([-gx / l, -gy / l, 1 / l], -1)
def occlusion(h, k=1.0):
    """how much of the sky each point sees: look for higher ground in 12 directions"""
    s = np.zeros_like(h); D = 12
    for i in range(D):
        a = i / D * 2 * np.pi; m = np.zeros_like(h)
        for r in (2, 4, 8, 15, 26, 44):
            q = np.roll(h, (int(round(np.sin(a) * r)), int(round(np.cos(a) * r))), (0, 1)); m = np.maximum(m, (q - h) * k * PPM / r)
        s += 1 - m / np.sqrt(1 + m * m)
    return s / D
def rgb(*c): return np.array(c, float) / 255.
def lin(c): return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
def srgb(c): c = np.clip(c, 0, 1); return np.where(c <= .0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - .055)
def tone(a, *cs):
    """colour along a list of sRGB stops, by a 0..1 map"""
    cs = np.array(cs, float) / 255.; t = np.clip(a, 0, 1) * (len(cs) - 1); i = np.minimum(t.astype(int), len(cs) - 2); f = (t - i)[..., None]; return cs[i] * (1 - f) + cs[i + 1] * f
def mixc(a, b, t): return a * (1 - t[..., None]) + b * t[..., None]

def save(name, col, h, rough, out, nk=1.0, aok=1.0, metal=None):
    """name_a: colour. name_n: normal x, y and occlusion. name_r: roughness (and metal)"""
    n = normals(h, nk); ao = occlusion(h, aok); col8 = (np.clip(col, 0, 1) * 255 + .5).astype(np.uint8)
    Image.fromarray(col8[::-1]).save(f'{out}/{name}_a.png'); N = np.stack([n[..., 0] * .5 + .5, n[..., 1] * .5 + .5, ao], -1); Image.fromarray((np.clip(N, 0, 1) * 255 + .5).astype(np.uint8)[::-1]).save(f'{out}/{name}_n.png')
    R = np.stack([np.clip(rough, 0, 1), np.zeros_like(h) if metal is None else metal, smooth(np.percentile(h, .5), np.percentile(h, 99.5), h)], -1); Image.fromarray((np.clip(R, 0, 1) * 255 + .5).astype(np.uint8)[::-1]).save(f'{out}/{name}_r.png'); np.save(f'{out}/{name}_h.npy', h.astype(np.float32))
    return n, ao

def preview(col, n, ao, rough, path, metal=None, L=((.9, 1.35, .45), (3.3, 1.2, .7)), C=(1., .62, .32), power=1.6, crop=None, eye=(2., 1., 1.6)):
    """lit by torches, seen from in front"""
    P = np.stack([X, Y, np.zeros_like(X)], -1); A = lin(col); V = np.array(eye) - P; V /= np.linalg.norm(V, axis=-1, keepdims=True); o = A * np.array([.03, .028, .035]) * ao[..., None]; m = np.zeros_like(X) if metal is None else metal
    for l in L:
        d = np.array(l) - P; d2 = (d * d).sum(-1); d /= np.sqrt(d2)[..., None]; nl = np.clip((n * d).sum(-1), 0, 1); hv = d + V; hv /= np.linalg.norm(hv, axis=-1, keepdims=True); nh = np.clip((n * hv).sum(-1), 0, 1); a2 = np.clip(rough, .08, 1) ** 4; D = a2 / (np.pi * (nh * nh * (a2 - 1) + 1) ** 2); nv = np.clip((n * V).sum(-1), .05, 1); F0 = lerp(.04, 1, m)[..., None] * np.where(m[..., None] > .5, A, 1.); F = F0 + (1 - F0) * ((1 - np.clip((V * hv).sum(-1), 0, 1)) ** 5)[..., None]; sp = (D * .25 / nv / np.maximum(nl, .05) * np.minimum(nl, nv))[..., None] * F
        o += (A * (1 - m[..., None]) / np.pi * 3.1 + sp * 1.) * (nl * ao / (.12 + d2))[..., None] * np.array(C) * power
    o = o * (2.51 * o + .03) / (o * (2.43 * o + .59) + .14); im = Image.fromarray((srgb(o) * 255).astype(np.uint8)[::-1]); (im if crop is None else im.crop(crop)).save(path, quality=92)
