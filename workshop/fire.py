"""Fire, worked out as moving hot air on a 3D grid, then photographed into a sheet of 64 frames.
python fire.py out torch|puff"""
import sys, math, numpy as np
from numba import njit, prange
from PIL import Image

@njit(parallel=True, fastmath=True, cache=True)
def advect(q, u, v, w, dt, out):
    nx, ny, nz = q.shape
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                x = min(max(i - dt * u[i, j, k], 0.), nx - 1.001); y = min(max(j - dt * v[i, j, k], 0.), ny - 1.001); z = min(max(k - dt * w[i, j, k], 0.), nz - 1.001)
                a = int(x); b = int(y); c = int(z); f = x - a; g = y - b; h = z - c
                out[i, j, k] = ((q[a, b, c] * (1 - f) + q[a + 1, b, c] * f) * (1 - g) + (q[a, b + 1, c] * (1 - f) + q[a + 1, b + 1, c] * f) * g) * (1 - h) + ((q[a, b, c + 1] * (1 - f) + q[a + 1, b, c + 1] * f) * (1 - g) + (q[a, b + 1, c + 1] * (1 - f) + q[a + 1, b + 1, c + 1] * f) * g) * h
@njit(parallel=True, fastmath=True, cache=True)
def sharpen(q, u, v, w, dt, a, b, out):   # MacCormack: undo half of what the first pass smeared
    nx, ny, nz = q.shape
    advect(q, u, v, w, dt, a); advect(a, u, v, w, -dt, b)
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                x = min(max(i - dt * u[i, j, k], 0.), nx - 1.001); y = min(max(j - dt * v[i, j, k], 0.), ny - 1.001); z = min(max(k - dt * w[i, j, k], 0.), nz - 1.001)
                p = int(x); r = int(y); s = int(z); lo = 1e9; hi = -1e9
                for d in range(8):
                    e = q[p + (d & 1), r + (d >> 1 & 1), s + (d >> 2)]
                    if e < lo: lo = e
                    if e > hi: hi = e
                out[i, j, k] = min(max(a[i, j, k] + .5 * (q[i, j, k] - b[i, j, k]), lo), hi)
@njit(parallel=True, fastmath=True, cache=True)
def curl(u, v, w, cx, cy, cz, m):
    nx, ny, nz = u.shape
    for i in prange(1, nx - 1):
        for j in range(1, ny - 1):
            for k in range(1, nz - 1):
                cx[i, j, k] = .5 * (w[i, j + 1, k] - w[i, j - 1, k] - v[i, j, k + 1] + v[i, j, k - 1]); cy[i, j, k] = .5 * (u[i, j, k + 1] - u[i, j, k - 1] - w[i + 1, j, k] + w[i - 1, j, k]); cz[i, j, k] = .5 * (v[i + 1, j, k] - v[i - 1, j, k] - u[i, j + 1, k] + u[i, j - 1, k]); m[i, j, k] = math.sqrt(cx[i, j, k] ** 2 + cy[i, j, k] ** 2 + cz[i, j, k] ** 2)
@njit(parallel=True, fastmath=True, cache=True)
def confine(u, v, w, cx, cy, cz, m, eps):
    nx, ny, nz = u.shape
    for i in prange(2, nx - 2):
        for j in range(2, ny - 2):
            for k in range(2, nz - 2):
                a = m[i + 1, j, k] - m[i - 1, j, k]; b = m[i, j + 1, k] - m[i, j - 1, k]; c = m[i, j, k + 1] - m[i, j, k - 1]; l = math.sqrt(a * a + b * b + c * c) + 1e-5; a /= l; b /= l; c /= l
                u[i, j, k] += eps * (b * cz[i, j, k] - c * cy[i, j, k]); v[i, j, k] += eps * (c * cx[i, j, k] - a * cz[i, j, k]); w[i, j, k] += eps * (a * cy[i, j, k] - b * cx[i, j, k])
@njit(parallel=True, fastmath=True, cache=True)
def project(u, v, w, p, d, grow, it):
    nx, ny, nz = u.shape
    for i in prange(1, nx - 1):
        for j in range(1, ny - 1):
            for k in range(1, nz - 1): d[i, j, k] = .5 * (u[i + 1, j, k] - u[i - 1, j, k] + v[i, j + 1, k] - v[i, j - 1, k] + w[i, j, k + 1] - w[i, j, k - 1]) - grow[i, j, k]
    om = 1.72
    for n in range(it):
        for c in range(2):
            for i in prange(1, nx - 1):
                for j in range(1, ny - 1):
                    for k in range(1 + (i + j + c) % 2, nz - 1, 2):
                        b = p[i, j - 1, k] if j > 1 else p[i, j, k]
                        p[i, j, k] += om * ((p[i - 1, j, k] + p[i + 1, j, k] + b + p[i, j + 1, k] + p[i, j, k - 1] + p[i, j, k + 1] - d[i, j, k]) / 6. - p[i, j, k])
    for i in prange(1, nx - 1):
        for j in range(1, ny - 1):
            for k in range(1, nz - 1): u[i, j, k] -= .5 * (p[i + 1, j, k] - p[i - 1, j, k]); v[i, j, k] -= .5 * (p[i, j + 1, k] - p[i, j - 1, k]); w[i, j, k] -= .5 * (p[i, j, k + 1] - p[i, j, k - 1])

@njit(parallel=True, fastmath=True, cache=True)
def calm(q, k, o):                        # a little thickness, so the grid itself cannot be seen
    nx, ny, nz = q.shape
    for i in prange(1, nx - 1):
        for j in range(1, ny - 1):
            for c in range(1, nz - 1): o[i, j, c] = q[i, j, c] * (1 - k) + k / 6. * (q[i - 1, j, c] + q[i + 1, j, c] + q[i, j - 1, c] + q[i, j + 1, c] + q[i, j, c - 1] + q[i, j, c + 1])
    for i in prange(1, nx - 1):
        for j in range(1, ny - 1):
            for c in range(1, nz - 1): q[i, j, c] = o[i, j, c]

def run(kind, N=(80, 168, 80), frames=64, seed=3, **kw):
    rg = np.random.default_rng(seed); nx, ny, nz = N; Z = lambda: np.zeros(N, np.float32); u, v, w, T, S, p, d, m, a, b, o, cx, cy, cz, gr = [Z() for _ in range(15)]
    X, Y, Q = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing='ij'); cxn, czn = (nx - 1) / 2, (nz - 1) / 2; R = np.hypot(X - cxn, Q - czn); out = []; smoke = []
    dt = .5; blend = 20; pre = 150; total = (pre + (frames + blend) * 2) if kind == 'torch' else frames * 2; ph = rg.uniform(0, 6.28, (12, 3)); fr = rg.uniform(.05, .22, 12); an = rg.uniform(0, 6.28, 12)
    for s in range(total):
        t = s * dt
        if kind == 'torch':
            # a fist-sized lump of burning rag: hot on its sides and top, uneven, never still
            n = sum(np.sin((X - cxn) * math.cos(an[i]) * fr[i] * 2.2 + (Q - czn) * math.sin(an[i]) * fr[i] * 2.2 + t * (.10 + .32 * fr[i] * 5) + ph[i, 0]) for i in range(12)).astype(np.float32) / 4; r0 = nx * kw.get('wide', .135); src = np.clip(1.25 - R / r0 + n * kw.get('lump', .22), 0, 1) * np.exp(-((Y - 9) / 6.) ** 2) * (Y > 1); T[:] = np.maximum(T, (src * (1.0 + .25 * n)).astype(np.float32)); S += (src * .10).astype(np.float32); sway = .035 * math.sin(t * .11) + .05 * math.sin(t * .047 + 1) + .02 * math.sin(t * .31 + 2); u += (sway * kw.get('sway', 1.) * (Y / ny) * dt).astype(np.float32); buoy, cool, eps, thick, rad = kw.get('buoy', .23), kw.get('cool', .010), kw.get('eps', .10), kw.get('thick', .22), kw.get('rad', .020)
        else:
            if s < 9:
                from scipy.ndimage import zoom
                def nz_(q): g = rg.normal(0, 1, (nx // q + 2, ny // q + 2, nz // q + 2)); f = zoom(g, q, order=3); a = [(f.shape[i] - N[i]) // 2 for i in range(3)]; return f[a[0]:a[0] + nx, a[1]:a[1] + ny, a[2]:a[2] + nz]
                if s == 0: big = [nz_(nx // 7) for _ in range(4)]; small = [nz_(nx // 14) for _ in range(4)]; base = big[3] * .30 + small[3] * .22
                r = np.sqrt((X - cxn) ** 2 + ((Y - ny * .5) * .62) ** 2 + (Q - czn) ** 2) / (nx * kw.get('size', .15)); src = np.clip((1.1 - r + base) * 1.5, 0, 1); T[:] = np.maximum(T, (src * 1.5).astype(np.float32)); S[:] = np.maximum(S, src.astype(np.float32)); k = src * kw.get('push', 1.1) / (r + .35)
                for q, c, f in ((u, X - cxn, 0), (v, (Y - ny * .5) * .62, 1), (w, Q - czn, 2)): q += (k * (c / (nx * .15) * .55 + big[f] * .55 + small[f] * .5) * dt).astype(np.float32)
            buoy, cool, eps, thick, rad = kw.get('buoy', .03), kw.get('cool', .006), kw.get('eps', .16), kw.get('thick', .16), kw.get('rad', .02)
        v += dt * buoy * T * (1 - np.clip(v * kw.get('drag', 0.), 0, .9)); gr[:] = kw.get('grow', .05) * T * (T > .35) * (dt if kind == 'torch' else .8)
        curl(u, v, w, cx, cy, cz, m); confine(u, v, w, cx, cy, cz, m, eps * dt); p *= .85; [calm(q, thick, o) for q in (u, v, w)]; project(u, v, w, p, d, gr, 26)
        nu, nv, nw = Z(), Z(), Z(); sharpen(u, u, v, w, dt, a, b, nu); sharpen(v, u, v, w, dt, a, b, nv); sharpen(w, u, v, w, dt, a, b, nw); sharpen(T, u, v, w, dt, a, b, o); T[:] = o; sharpen(S, u, v, w, dt, a, b, o); S[:] = o; u, v, w = nu, nv, nw
        T -= dt * (cool + rad * np.clip(T, 0, 2) ** 3) * (T > 0); np.clip(T, 0, 2, out=T); S *= .992; edge = np.clip(np.minimum(np.minimum(X, nx - 1 - X), np.minimum(Q, nz - 1 - Q)) / 5., 0, 1).astype(np.float32); T *= edge; S *= edge
        if (kind == 'torch' and s >= pre and s % 2 == 0) or (kind == 'puff' and s % 2 == 0):
            # hot soot glows; the more of it you look through, the brighter
            e = np.clip(T - kw.get('cut', .10), 0, 2); out.append((e ** kw.get('glow', 2.1)).sum(2).T[::-1].astype(np.float32)); smoke.append(S.sum(2).T[::-1].astype(np.float32))
    if kind == 'torch':
        for l in (out, smoke):
            for i in range(blend): k = i / blend; k = k * k * (3 - 2 * k); l[i] = l[i] * k + l[frames + i] * (1 - k)
    return np.array(out[:frames]), np.array(smoke[:frames])

def sheet(F, name, W, H, crop, gain, gam, q):
    y0, y1, x0, x1 = crop; S = np.zeros((H * 8, W * 8), np.uint8)
    for i, f in enumerate(F):
        g = np.clip(f[y0:y1, x0:x1] * gain, 0, None); g = 1 - np.exp(-g); g = g ** gam; h, w = g.shape; fx = np.clip(np.minimum(np.arange(w), w - 1 - np.arange(w)) / 4., 0, 1); fy = np.clip(np.minimum(np.arange(h), h - 1 - np.arange(h)) / 4., 0, 1); g = g * fx[None] * fy[:, None]; im = Image.fromarray((g * 255).astype(np.uint8)).resize((W, H), Image.LANCZOS); S[(i // 8) * H:(i // 8 + 1) * H, (i % 8) * W:(i % 8 + 1) * W] = np.asarray(im)
    Image.fromarray(S).convert('RGB').save(name, quality=q, method=6); return S

if __name__ == '__main__':
    out, kind = sys.argv[1:3]; kw = dict((a.split('=')[0], float(a.split('=')[1])) for a in sys.argv[3:]); tag = kw.pop('tag', None); n = int(kw.pop('n', 80)); seed = int(kw.pop('seed', 3)); F, K = run(kind, (n, int(n * 2.1), n), seed=seed, **kw); kind += '' if tag is None else str(int(tag)); np.save(f'{out}/fire_{kind}.npy', F.astype(np.float16)); np.save(f'{out}/smoke_{kind}.npy', K.astype(np.float16)); print(kind, F.shape, F.max(), np.percentile(F, 99.5), K.max())
