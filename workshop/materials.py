"""Every surface in the dungeon, sculpted as a height map and then stained, worn and dirtied."""
import sys, os
from texlib import *

def stones(rects, seed, gap=.010, bev=.022, warpk=.011, corner=.035, skew=.012):
    """lay rounded, slightly crooked blocks. gives distance inside the block, its number, and where on the block you are"""
    wx = field(seed, 2.6, .8, 9) * warpk * .55 + field(seed + 5, 1.6, 9, 70) * warpk * .13; wy = field(seed + 1, 2.6, .8, 9) * warpk * .55 + field(seed + 6, 1.6, 9, 70) * warpk * .13; x, y = X + wx, Y + wy; best = np.full((H, W), -9.); idx = np.zeros((H, W), int); U = np.zeros((H, W)); Vv = np.zeros((H, W)); r = rng(seed + 2)
    for k, (x0, x1, y0, y1) in enumerate(rects):
        cx, cy, hx, hy = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2 - gap, (y1 - y0) / 2 - gap; dx = x - cx; dx -= np.round(dx / 4) * 4; dy = y - cy; dy -= np.round(dy / 2) * 2; m = (abs(dx) < hx + .08) & (abs(dy) < hy + .08); a, b = dx[m], dy[m]; sk = r.normal(size=4) * skew; a2 = a + b * sk[0] / max(hy, .1) + sk[1] * .5; b2 = b + a * sk[2] / max(hx, .1) * .7; c = corner * r.uniform(.6, 1.5); qx, qy = abs(a2) - hx + c, abs(b2) - hy + c; d = -(np.minimum(np.maximum(qx, qy), 0) + np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) - c); o = best[m]; w = d > o; t = np.where(w, d, o); best[m] = t; I = idx[m]; I[w] = k; idx[m] = I; u = U[m]; u[w] = a[w]; U[m] = u; v = Vv[m]; v[w] = b[w]; Vv[m] = v
    return best, idx, U, Vv

def courses(hs, wmin, wmax, seed):
    r = rng(seed); y = 0; R = []; prev = []
    for h in hs:
        for _ in range(200):
            ws = []; s = 0
            while s < 4 - wmin * .8: w = r.uniform(wmin, wmax); ws.append(w); s += w
            ws = np.array(ws) * 4 / s; e = (np.cumsum(ws) + r.uniform(0, 4)) % 4
            if not len(prev) or min(abs((a - b + 2) % 4 - 2) for a in e for b in prev) > .07: break       # joints never line up with the course below
        e0 = e - ws
        for a, w in zip(e0, ws): R.append((a, a + w, y, y + h))
        prev = e; y += h
    return R

def fold(R, ins, dep, h, c, rough, s=.0045, amt=1., hi=100):
    """the game folds the rim of every block down into the joint (ins: REL in js/geo.js) and stretches it. small pits would turn into the teeth of a comb there, so the rim is worn smooth and gets a grain that is squeezed just as much beforehand"""
    e = np.zeros((H, W)); side = np.zeros((H, W), bool); k = np.hypot(ins, dep) / ins * 1.25
    for x0, x1, y0, y1 in R: dx = X - (x0 + x1) / 2; dx -= np.round(dx / 4) * 4; dy = Y - (y0 + y1) / 2; dy -= np.round(dy / 2) * 2; a = (x1 - x0) / 2 - abs(dx); b = (y1 - y0) / 2 - abs(dy); w = np.minimum(a, b) > e; e[w] = np.minimum(a, b)[w]; side[w] = (a < b)[w]
    g = np.where(side, field(901, 1.3, 14, hi, ax=k), field(902, 1.3, 14, hi, ay=k)) * amt; q = field(903, 2., 4, 30)
    m = 1 - smooth(ins - .002, ins + .006, e); return lerp(h, blur(h, s) + g * .00030 + q * .0004, m), mixc(c, np.stack([blur(c[..., i], s) for i in range(3)], -1) * (1 + g * .075 + q * .05)[..., None], m), lerp(rough, blur(rough, s), m)

def castle(out):
    """big dressed blocks, old lime mortar, damp"""
    R = courses([.30, .37, .33, .36, .27, .37], .36, .82, 11); d, i, u, v = stones(R, 21, gap=.007, bev=.02, warpk=.009, corner=.028); n = len(R); r = rng(5); inn = d > 0
    per = lambda s=1, m=0: (r.normal(size=n) * s + m)[i]; f1 = field(31, 2.6, .8, 14); f2 = field(32, 2.0, 6, 60); f3 = field(33, 1.2, 40, 230); fc = facets(34, 1500, .10)
    # the face: a slow belly, tool marks, broken places, grain
    a = np.where(per() > 0, .75, 2.3) + per(.12); tool = np.sin((u * np.cos(a) + v * np.sin(a)) * 2 * np.pi * 22 + f1 * 1.6 + f2 * .9) * smooth(.2, 1.5, field(35, 2, 1, 9)) * smooth(-1.2, 1.2, f3 + f2); face = f1 * .0042 + f2 * .0014 + f3 * .00033 + fc * .030 * smooth(-.6, 1.4, field(36, 2, .8, 5)) + tool * .0004 - pits(37, 45, 1.5) * .0022 - pits(38, 110, 1.3) * .0009 + u * per(.012) + v * per(.018)
    chip = smooth(.9, 2.4, field(39, 2.0, 2.5, 30)) * (1 - smooth(.0, .06, d)); bev = np.sqrt(np.clip(1 - (1 - np.clip(d / .030, 0, 1)) ** 2, 0, 1)); st = .030 * bev + face * smooth(0, .03, d) + per(.0045) - chip * .013; ck = cracks(41, 9, .0017, .9); st = st - ck * .006 * inn
    mort = .0075 + field(51, 2.2, 5, 60) * .0012 + field(54, .8, 60, 220) * .00016 + field(52, 2.4, .6, 5) * .0035 - pits(53, 45, 1.6) * .0016; h = np.where(inn, np.maximum(st, mort), mort); isM = smooth(.0005, .0035, mort - np.where(inn, st, -1.)); h = blur(h, .0007)
    ao = occlusion(h)
    base = tone(np.clip(.5 + per(.24) + f1 * .07 + field(61, 2.2, .5, 4) * .12, 0, 1), (74, 68, 62), (108, 99, 88), (131, 121, 106), (156, 146, 128)); hue = per(1.); base = base * (1 + np.stack([hue * .035, hue * .006, -hue * .045], -1)); base *= (1 + f3 * .045 + f2 * .05 - pits(38, 110, 1.3) * .22 - pits(37, 45, 1.5) * .16)[..., None]
    sp = field(62, .6, 90, 240); base *= (1 + np.clip(sp - 1.6, 0, 2) * .16 - np.clip(-sp - 1.7, 0, 2) * .22)[..., None]; wear = smooth(.0, .5, blur(h, .004) * 0 + (h - blur(h, .012)) / .004); base = mixc(base, base * 1.22 + .02, wear * .55)
    mc = tone(np.clip(.5 + field(63, 2, .7, 30) * .2, 0, 1), (92, 84, 74), (128, 118, 103), (150, 140, 124)) * (1 + field(64, .8, 60, 240) * .07)[..., None]; c = mixc(base, mc, isM)
    # what the years left: dirt in the low places, water marks, soot, white salt, a skin of green
    dirt = smooth(.92, .45, ao) * (.6 + .4 * smooth(-1, 1, field(71, 2, 1, 12))); c = mixc(c, c * rgb(92, 76, 60) * 1.35, dirt * .85); run = field(72, 2.0, 1.2, 40, ax=2., ay=.16) ; run = smooth(.5, 2.0, run + field(73, 2, .5, 3) * .7); c = mixc(c, c * rgb(120, 112, 104), run * .42); salt = smooth(.9, 2.3, field(74, 2.0, 1.2, 60) + isM * .5); c = mixc(c, rgb(176, 170, 158) * (1 + f3 * .05)[..., None], salt * .38)
    damp = smooth(.1, 1.5, field(75, 2.6, .4, 5)); moss = smooth(.55, 1.5, field(76, 1.9, 1.5, 50) + (1 - ao) * 2.6 + damp * .8 - 1.0) * (.4 + .6 * smooth(.95, .6, ao)); mc = tone(np.clip(.5 + field(77, 1.7, 8, 110) * .17, 0, 1), (38, 44, 22), (62, 72, 34), (92, 98, 50)); c = mixc(c, mc, moss * .62); h = h + moss * (.0016 + field(78, 1.8, 14, 90) * .0005 + field(79, .8, 90, 230) * .00012); c = mixc(c, c * .66, damp * .55); c = c * (1 - ck * .6 * inn)[..., None]
    rough = np.clip(.86 - damp * .34 + moss * .1 + f2 * .02 - wear * .05 + isM * .06, .3, 1); h, c, rough = fold(R, .017, .024, h, c, rough); return 'castle', c, h, rough, R

def flags(out):
    """worn paving, dished by feet, sand in the joints"""
    r = rng(8); gx, gy = 16, 8; occ = -np.ones((gy, gx), int); R = []           # quarter-metre squares, tiled with rectangles
    order = [(a, b) for b in range(gy) for a in range(gx)]
    for a, b in order:
        if occ[b, a] >= 0: continue
        opts = [(3, 2), (2, 3), (2, 2), (3, 3), (4, 2), (2, 1), (1, 2), (3, 1), (1, 1)]; w8 = np.array([5, 5, 5, 2.5, 2.5, 1.2, 1.2, .8, .3])
        for k in r.choice(len(opts), len(opts), replace=False, p=w8 / w8.sum()):
            w, hh = opts[k]; cellsq = [((b + j) % gy, (a + q) % gx) for j in range(hh) for q in range(w)]
            if all(occ[c] < 0 for c in cellsq):
                for c in cellsq: occ[c] = len(R)
                R.append((a * .25, (a + w) * .25, b * .25, (b + hh) * .25)); break
    d, i, u, v = stones(R, 121, gap=.006, warpk=.010, corner=.022); n = len(R); inn = d > 0; per = lambda s=1, m=0: (r.normal(size=n) * s + m)[i]
    f1 = field(131, 2.6, .7, 10); f2 = field(132, 2.0, 5, 60); f3 = field(133, 1.1, 40, 230); lay = np.floor(field(134, 2.5, .6, 12) * 1.6 + per(1.)) * .0011        # slate splits in sheets
    bev = np.sqrt(np.clip(1 - (1 - np.clip(d / .017, 0, 1)) ** 2, 0, 1)); worn = smooth(.0, .2, d); face = f1 * .0022 + blur(lay, .0016) + f2 * .0006 * (1.3 - worn) + f3 * .00016 - worn * .0022 - pits(135, 60, 1.75) * .0016 + u * per(.007) + v * per(.007); chip = smooth(.8, 2.2, field(136, 1.7, 4, 50)) * (1 - smooth(0, .05, d)); st = .016 * bev + face + per(.0022) - chip * .008; ck = cracks(141, 12, .0016, .7); st = st - ck * .005 * inn
    grit = .0035 + field(151, 2.0, 8, 70) * .0008 + field(153, .7, 70, 230) * .00014 + field(152, 2.2, .6, 6) * .0028; h = np.where(inn, np.maximum(st, grit), grit); isG = smooth(.0002, .0022, grit - np.where(inn, st, -1.)); h = blur(h, .0006); ao = occlusion(h, 1.2)
    base = tone(np.clip(.48 + per(.22) + f1 * .06 + field(161, 2.2, .4, 5) * .1, 0, 1), (62, 60, 58), (92, 88, 83), (116, 110, 101), (138, 130, 117)); hue = per(1.); base = base * (1 + np.stack([hue * .03, hue * .004, -hue * .04], -1)); base *= (1 + f3 * .04 + f2 * .045 - pits(135, 60, 1.75) * .2)[..., None]; scr = np.zeros((H, W))
    for k in range(5): a = r.uniform(-.6, .6) + k * .7; q = field(170 + k, .4, 70, 240, ax=1, ay=1); q = field(180 + k, 1., 1, 240, ax=9 if k % 2 else .15, ay=.15 if k % 2 else 9); scr += np.clip(q - 2.3, 0, 1)
    base *= (1 + scr * .16)[..., None]; g = tone(np.clip(.5 + field(162, 1.8, 3, 60) * .15 + field(165, .7, 60, 230) * .06, 0, 1), (44, 37, 30), (78, 66, 53), (112, 98, 80)); c = mixc(base, g, isG); dirt = smooth(.97, .55, ao) * .8 + smooth(.6, 1.9, field(163, 2., .8, 40)) * .45; c = mixc(c, c * rgb(106, 88, 68) * 1.25, np.clip(dirt, 0, 1) * .8)
    wet = smooth(.35, 1.25, field(164, 2.7, .35, 6) - (h - .012) * 45); c = mixc(c, c * .52, wet * .85); rough = np.clip(.78 - worn * .16 + isG * .16 + f2 * .02 - wet * .62, .07, 1); h = lerp(h, blur(h, .006) + .0006, wet * .9); h, c, rough = fold(R, .010, .011, h, c, rough, .0036, .42, 60); return 'flags', c, h, rough, R


def planks(out):
    """old boards. the grain runs along x"""
    r = rng(41); R = []; rows = 8; hh = 2 / rows
    for k in range(rows):
        cuts = np.sort((np.array([0, 1.7 + r.uniform(-.3, .5)]) + r.uniform(0, 4)) % 4); R += [(cuts[0], cuts[1], k * hh, (k + 1) * hh), (cuts[1], cuts[0] + 4, k * hh, (k + 1) * hh)]
    n = len(R); d = np.full((H, W), -9.); i = np.zeros((H, W), int); u = np.zeros((H, W)); v = np.zeros((H, W)); wob = field(401, 2.6, .3, 3) * .0022
    for k, (x0, x1, y0, y1) in enumerate(R):
        dx = X - (x0 + x1) / 2; dx -= np.round(dx / 4) * 4; dy = Y + wob - (y0 + y1) / 2; dy -= np.round(dy / 2) * 2; e = np.minimum((x1 - x0) / 2 - .0035 - abs(dx), (y1 - y0) / 2 - .0032 - abs(dy)); w = e > d; d = np.where(w, e, d); i = np.where(w, k, i); u = np.where(w, dx, u); v = np.where(w, dy, v)
    per = lambda s=1, m=0: (r.normal(size=n) * s + m)[i]; uni = lambda a, b: r.uniform(a, b, n)[i]; inn = d > 0
    # rings: the board is a slice through a log
    v0, dp, tl = uni(-.10, .10), uni(.03, .16), per(.022); lw = field(402, 2.4, .3, 4, ax=.35, ay=1.4); q = dp + u * tl + lw * .013; rad = np.sqrt((v - v0) ** 2 + q * q) + field(403, 2.2, 1, 30, ax=.12, ay=1.6) * .0016; kn = np.zeros((H, W))
    for k in range(26):
        kx, ky, ks = r.uniform(0, 4), (r.integers(rows) + r.uniform(.22, .78)) * hh, r.uniform(.010, .021); dx = X - kx; dx -= np.round(dx / 4) * 4; dy = Y - ky; dy -= np.round(dy / 2) * 2; same = i == i[int(ky * PPM) % H, int(kx * PPM) % W]; e = np.sqrt((dx * .55) ** 2 + dy * dy); rad = rad + same * ks * 1.5 * np.exp(-(e / (ks * 2.1)) ** 2); kn = np.maximum(kn, same * (1 - smooth(ks * .55, ks * 1.05, np.sqrt((dx * .8) ** 2 + dy * dy))))
    ph = rad * uni(95, 150); fr = ph - np.floor(ph); late = smooth(.45, .92, fr) * (1 - smooth(.94, 1., fr)); fib = field(404, 1.0, 12, 240, ax=.035, ay=1.); fib2 = field(405, 1.6, 3, 70, ax=.05, ay=1.); chk = field(406, 1.5, 3, 90, ax=.03, ay=1.2); chk = smooth(2.0, 2.7, chk + field(407, 2, .5, 4) * .7) * smooth(.004, .02, d)
    f1 = field(408, 2.6, .5, 8); wear = smooth(-.4, 1.4, field(409, 2.4, .4, 5)); bev = np.sqrt(np.clip(1 - (1 - np.clip(d / .011, 0, 1)) ** 2, 0, 1)); ding = pits(410, 14, 1.9) * .0035
    h = np.where(inn, .012 * bev + per(.0016) + late * .00055 * (1.2 - wear * .6) + fib * .00022 + fib2 * .0004 - (v / .125) ** 2 * .0016 + f1 * .0006 - chk * .0042 - ding + kn * .0008, 0) + field(411, 1.2, 10, 150) * .0004
    nail = np.zeros((H, W)); halo = np.zeros((H, W)); hd = np.zeros((H, W))
    for (x0, x1, y0, y1) in R:
        L = x1 - x0; xs = [x0 + .05, x1 - .05] + [x0 + L * k / max(1, int(L / .95)) for k in range(1, int(L / .95))]
        for x in xs:
            for y in (y0 + .055, y1 - .055):
                jx, jy = x + r.normal() * .008, y + r.normal() * .006; dx = X - jx; dx -= np.round(dx / 4) * 4; dy = Y - jy; dy -= np.round(dy / 2) * 2; e = np.hypot(dx, dy); nail = np.maximum(nail, 1 - smooth(.0052, .0068, e)); hd = np.maximum(hd, np.clip(1 - (e / .0068) ** 2, 0, 1)); halo = np.maximum(halo, np.exp(-(np.hypot(dx * .55, dy) / .016) ** 2))
    h = np.where(nail > .5, h - .0012 + hd * .0012, h - halo * .0006 * inn); h = blur(h, .0005); ao = occlusion(h, 1.2)
    t = np.clip(.52 + per(.17) + f1 * .05 - late * .30 + fib * .055 + fib2 * .075, 0, 1); c = tone(t, (43, 28, 18), (82, 56, 37), (121, 88, 60), (152, 119, 86)); hue = per(1.); c = c * (1 + np.stack([hue * .04, hue * .002, -hue * .05], -1)); gray = c.mean(-1, keepdims=True) * np.array([1.06, 1.0, .92]) * 1.05; c = mixc(c, gray, np.clip(.25 + wear * .35 + per(.12), 0, .75)); c = mixc(c, rgb(38, 24, 15) * np.ones_like(c), kn * .72); c = c * (1 - chk * .72)[..., None]
    c = mixc(c, rgb(30, 20, 15) * np.ones_like(c), np.clip(halo * .62 + ding * 60, 0, .8)); nc = tone(np.clip(.5 + field(412, 1, 60, 240) * .2, 0, 1), (46, 36, 32), (92, 66, 50), (118, 104, 96)); c = mixc(c, nc, nail); c = mixc(c, rgb(24, 17, 12) * np.ones_like(c), (~inn) * .9 + 0.); dirt = smooth(.95, .55, ao) * .7 + smooth(.6, 2, field(413, 2.2, .7, 30)) * .5; c = mixc(c, c * rgb(118, 96, 74) * 1.1, np.clip(dirt, 0, 1) * .8); st = smooth(.9, 1.5, field(414, 2.7, .35, 7)); c = mixc(c, c * .55, st * .7)
    rough = np.clip(.72 - wear * .12 + late * .05 - st * .18 + (1 - bev) * .1 - nail * .2 + fib * .02, .25, 1); return 'planks', c, h, rough, R

def iron(out):
    """riveted plate, painted once, a long time ago"""
    r = rng(51); R = []
    for k in range(3):
        o = (k % 2) * .5 + r.uniform(-.06, .06); R += [(o + a, o + a + 1, k * 2 / 3, (k + 1) * 2 / 3) for a in range(4)]
    d, i, u, v = stones(R, 501, gap=.0012, warpk=.0006, corner=.006, skew=.0004); n = len(R); inn = d > 0; per = lambda s=1, m=0: (r.normal(size=n) * s + m)[i]; f1 = field(502, 2.8, .5, 5); f2 = field(503, 2., 4, 60); f3 = field(504, 1.2, 40, 230)
    riv = np.zeros((H, W)); near = np.zeros((H, W))
    for (x0, x1, y0, y1) in R:
        P = [(x0 + .045 + (x1 - x0 - .09) * a / 8, y) for a in range(9) for y in (y0 + .042, y1 - .042)] + [(x, y0 + .042 + (y1 - y0 - .084) * a / 5) for a in range(1, 5) for x in (x0 + .045, x1 - .045)]
        for px, py in P:
            ax0, ay0 = int((px - .05) * PPM), int((py - .05) * PPM); jj, ii = np.arange(ay0, ay0 + 52), np.arange(ax0, ax0 + 52); dx = (ii + .5) / PPM - px; dy = (jj + .5) / PPM - py; e = np.hypot(dx[None, :], dy[:, None]); ix = np.ix_(jj % H, ii % W); riv[ix] = np.maximum(riv[ix], np.sqrt(np.clip(1 - (e / .0135) ** 2, 0, 1))); near[ix] = np.maximum(near[ix], np.exp(-(e / .021) ** 2))
    run = np.zeros((H, W)); src = near * .9 + (np.exp(-(np.clip(d, 0, 9) / .012) ** 2)) * .8; src = src * smooth(-.5, 1.2, field(505, 1.6, 2, 40)); a = src.copy()
    for k in range(9): a = np.maximum(a * .5, np.roll(a, -(2 ** k) // 2 - 1, 0) * .86) if k < 7 else a; run = np.maximum(run, a * .97 ** k)
    run = blur(run, .0025, .012) * smooth(-.8, 1.1, field(506, 1.2, 8, 90, ax=1, ay=.10))
    fl = field(507, 2.5, 1.6, 90) * .62 + near * .75 + (1 - smooth(0, .03, d)) * .9 + f1 * .45 + field(508, 1.4, 20, 160) * .10; bare = smooth(1.02, 1.07, fl); lip = np.exp(-((fl - 1.04) / .05) ** 2); rust = np.clip(bare * smooth(-1.4, .6, field(509, 1.8, 3, 80) + near * .5) + 0, 0, 1)
    h = np.where(inn, .010 * np.sqrt(np.clip(1 - (1 - np.clip(d / .004, 0, 1)) ** 2, 0, 1)) + per(.0008), 0) + f1 * .0020 + riv * .0085 - bare * .0007 + lip * .00025 + rust * (field(510, .9, 25, 230) * .00035) + f3 * .00006 + field(511, 1.6, 6, 30) * .0002; h = blur(h, .0004); ao = occlusion(h, 1.1)
    pc = tone(np.clip(.5 + per(.16) + f1 * .1 + f2 * .05, 0, 1), (62, 70, 62), (92, 101, 88), (118, 125, 108)) * (1 + f3 * .03)[..., None]; chalk = smooth(.2, 1.8, field(512, 2, 1, 40)); pc = mixc(pc, rgb(138, 142, 124) * np.ones_like(pc), chalk * .22); rc = tone(np.clip(.5 + field(513, 1.5, 6, 200) * .2, 0, 1), (34, 23, 18), (68, 42, 28), (98, 62, 40), (124, 86, 58)); mc = tone(np.clip(.5 + f3 * .15, 0, 1), (58, 54, 52), (92, 88, 84)); c = mixc(pc, mixc(mc, rc, rust), bare); c = mixc(c, rgb(82, 54, 34) * (1 + f3 * .05)[..., None], np.clip(run * 1.0, 0, 1) * .62 * (1 - bare)); c = mixc(c, c * .5, smooth(.95, .5, ao) * .8); gr = smooth(.3, 1.8, field(514, 2.4, .5, 20)); c = mixc(c, c * rgb(150, 138, 118) * .9, gr * .55)
    rough = np.clip(np.where(bare > .5, .52 + rust * .36, .46 + chalk * .2) + run * .22 + gr * .12 + f3 * .015, .2, 1); return 'iron', c, h, rough, R

def rock(out):
    """the mountain itself, cut with picks and cooked"""
    f1 = field(601, 2.6, .4, 4); f2 = field(604, 2.0, 5, 70); f3 = field(605, 1.2, 40, 230); h = np.full((H, W), -9.); L = np.array([4, 2])
    # three sizes of chunk, each a cluster of planes: the highest plane is the one you see
    for sd, n, t, amp, wk in ((602, 70, .62, 1., .012), (610, 420, .55, .42, .005), (620, 2600, .5, .15, .002)):
        p = points(n, sd, 1); wx, wy = field(sd + 1, 2.8, .8, 14) * wk, field(sd + 2, 2.8, .8, 14) * wk; q = np.stack([((X + wx) % 4).ravel(), ((Y + wy) % 2).ravel()], 1); i = cKDTree(p, boxsize=[4, 2]).query(q, k=7, workers=4)[1]; g = rng(sd + 3).normal(size=(n, 2)) * t; o = rng(sd + 4).uniform(-.05, .05, n) * np.sqrt(70 / n); best = np.full(len(q), 9.); hi = np.full(len(q), -9.)
        for j in range(7): e = q - p[i[:, j]]; e -= np.round(e / L) * L; z = o[i[:, j]] + (e * g[i[:, j]]).sum(1) - (e * e).sum(1) * 1.1 * np.sqrt(n / 70); hi = np.maximum(hi, z)
        lay = hi.reshape(H, W) * amp; h = lay if n == 70 else h + lay
    st = np.sin((Y + f1 * .05 + h * 1.2) * 2 * np.pi * 7 + f2 * .7) * .5; ck = cracks(606, 12, .0020, .5); h = h * .62 + f1 * .010 + st * .0022 + f2 * .0011 + f3 * .00030 - ck * .010 - pits(607, 60, 1.8) * .0010; h = h - h.mean(); h = blur(h, .0007); ao = occlusion(h, .8); edge_ = smooth(.0, .010, h - blur(h, .012))
    c = tone(np.clip(.48 + f1 * .10 + st * .12 + f2 * .05 + field(608, 2, 1, 10) * .1, 0, 1), (50, 43, 41), (80, 67, 61), (104, 87, 78), (130, 112, 100)); c = c * (1 + f3 * .05 + edge_ * .26)[..., None]; ox = smooth(.6, 1.8, field(609, 2.4, .8, 30)); c = mixc(c, rgb(112, 72, 50) * (1 + f3 * .05)[..., None], ox * .35); c = mixc(c, c * rgb(70, 60, 57) * 1.35, smooth(.9, .45, ao) * .85); soot = smooth(.3, 1.6, field(611, 2.5, .4, 6)); c = mixc(c, c * .6, soot * .5); c = c * (1 - ck * .6)[..., None]
    rough = np.clip(.84 - edge_ * .12 + f2 * .02 - soot * .06, .3, 1); return 'rock', c, h, rough, None

def padding(out):
    """a padded cell that used to be somebody's quilts"""
    r = rng(71); R = [(a * .5, (a + 1) * .5, b * .5, (b + 1) * .5) for b in range(4) for a in range(8)]; n = 32; wx, wy = field(701, 2.4, 1, 8) * .0035, field(702, 2.4, 1, 8) * .0035; x, y = X + wx, Y + wy; ci, cj = np.floor(x / .5).astype(int) % 8, np.floor(y / .5).astype(int) % 4; i = cj * 8 + ci; u, v = (x % .5) - .25, (y % .5) - .25; per = lambda s=1, m=0: (r.normal(size=n) * s + m)[i]; du, dv = .25 - abs(u), .25 - abs(v); d = np.minimum(du, dv); dome = np.sqrt(np.clip(1 - (abs(u) / .252) ** 3.2, 0, 1)) * np.sqrt(np.clip(1 - (abs(v) / .252) ** 3.2, 0, 1))
    # the cloth pulls into the seams
    al = np.where(du < dv, v, u); pk = np.sin(al * 2 * np.pi * 26 + field(703, 2, 2, 12) * 2.6 + per(3)) * np.exp(-d / .035) * smooth(0, .006, d); wr = field(704, 2.3, 3, 26); th = field(705, 1., 60, 240); wv = np.sin(X * 2 * np.pi * 150) * np.sin(Y * 2 * np.pi * 150); btn = np.hypot(u, v); hole = np.exp(-(btn / .035) ** 2); bt = np.sqrt(np.clip(1 - (btn / .017) ** 2, 0, 1)); an = np.arctan2(v, u); pull = np.sin(an * 9 + per(3) + wr * .8) * np.exp(-btn / .05) * smooth(.012, .03, btn); on = (r.random(n) < .82)[i]
    h = dome * .055 + pk * .0032 + wr * .0024 * dome + wv * .00012 + th * .00014 + per(.003) * dome - on * (hole * .030 - bt * .010) + on * pull * .0026
    # hand stitches either side of every seam
    s1 = abs(d - .011) < .0016; along = ((al + .25 + per(.01)) % .021) < .013; sti = s1 & along; h = h + np.where(sti, .0011, 0) - np.where(s1 & ~along, .0004, 0); tr = smooth(1.95, 2.1, field(706, 2.7, 1.2, 60) + 0) * smooth(.03, .06, d) * smooth(.04, .07, btn); h = h - tr * .004 + tr * field(707, 1.4, 8, 120) * .0016; h = blur(h, .0005); ao = occlusion(h, .55)
    base = [((186, 172, 144), (74, 84, 104), 0), ((150, 128, 104), (112, 58, 50), 1), ((120, 124, 116), (170, 158, 132), 2), ((132, 74, 66), (178, 160, 130), 0), ((92, 104, 118), (168, 158, 138), 1), ((168, 150, 118), (96, 104, 78), 2), ((116, 98, 112), (172, 156, 140), 3), ((146, 136, 118), (128, 112, 92), 3)]; pick = r.integers(0, len(base), n); c = np.zeros((H, W, 3)); fx = np.where(r.random(n)[i] < .5, u, v)
    for k, (a_, b_, t) in enumerate(base):
        m = pick[i] == k
        if t == 0: p = smooth(.42, .5, abs(((fx / .042) % 1) - .5) * 1.0) + (abs(((fx / .042) % 1) - .16) < .035)
        elif t == 1: p = .5 * (((u / .05) % 1) < .5) + .5 * (((v / .05) % 1) < .5)
        elif t == 2: gx, gy = (u / .062) % 1 - .5, ((v / .062) + np.floor(u / .062) * .5) % 1 - .5; rr = np.hypot(gx, gy); p = (rr < .17 + .07 * np.cos(5 * np.arctan2(gy, gx))) * 1. - (rr < .06) * .5
        else: p = np.zeros((H, W))
        c = np.where(m[..., None], mixc(rgb(*a_) * np.ones((H, W, 3)), rgb(*b_) * np.ones((H, W, 3)), np.clip(p, 0, 1) * .8), c)
    c = c * (1 + wv * .05 + th * .045 + per(.05))[..., None]; c = mixc(c, c.mean(-1, keepdims=True) * np.array([1.05, 1., .9]), np.full((H, W), .30)); sc = rgb(196, 182, 150); c = np.where(sti[..., None], sc * (1 + th * .06)[..., None], c); c = np.where((on & (btn < .017))[..., None], rgb(70, 52, 40) * (1 + th * .08)[..., None], c); c = mixc(c, rgb(206, 200, 188) * (1 + field(708, 1.5, 10, 160) * .07)[..., None], tr)
    a = field(709, 2.6, .5, 14); ring = np.exp(-((a - .95) / .07) ** 2) * .8 + smooth(.95, 1.1, a) * .5; c = mixc(c, c * rgb(150, 112, 66) * 1.05, np.clip(ring, 0, 1) * .8); b = field(710, 2.4, .6, 20); c = mixc(c, c * rgb(88, 74, 60), smooth(1.0, 1.7, b) * .75); c = mixc(c, c * rgb(120, 100, 82), smooth(.96, .5, ao) * .85); mold = smooth(1.5, 2.6, field(711, 2.2, 2, 60) + field(712, 2.4, .5, 3) * .8); c = mixc(c, rgb(52, 58, 44) * np.ones_like(c), mold * .65); return 'padding', c, h, np.clip(.93 + th * .01, .5, 1), R

def steel(out):
    """forged plate: scale, scratches, old rust in the pits"""
    f1 = field(801, 2.5, .6, 6); f2 = field(802, 1.8, 5, 60); f3 = field(803, 1.0, 50, 240); ham = -cells(points(5200, 804, 1), k=1)[0][0] ** 2 * 5 if False else field(805, 2.6, 12, 34) * .0002; r = rng(806); scr = np.zeros((H, W))
    for k in range(7): a = r.uniform(0, np.pi); q = field(810 + k, .5, 60, 240); sx, sy = np.cos(a), np.sin(a); t = field(820 + k, .3, 80, 250, ax=1 if abs(sx) < .5 else .04, ay=1 if abs(sy) < .5 else .04) if k % 3 == 0 else field(820 + k, .6, 40, 250, ax=.05, ay=1.) if k % 3 == 1 else field(820 + k, .6, 40, 250, ax=1., ay=.05); scr += np.clip(t - 2.3, 0, 1.2)
    pt = pits(807, 70, 1.35); rm = field(808, 2.3, 1.2, 120) * .9 + pt * .7 + f1 * .35; rust = smooth(1.1, 1.7, rm); h = ham + f2 * .00012 - pt * .0009 - scr * .00018 + rust * field(809, 1., 25, 230) * .00035 + f3 * .00002; h = blur(h, .0003); ao = occlusion(h, 1.6); base = tone(np.clip(.55 + f1 * .06 + f2 * .05 + f3 * .03 + scr * .22, 0, 1), (108, 106, 104), (142, 140, 138), (176, 175, 174), (205, 205, 205)); sc = smooth(-.2, 1.4, field(830, 2.2, 1, 60)); base = mixc(base, base * rgb(172, 168, 170), sc * .75); rc = tone(np.clip(.5 + field(831, 1.4, 8, 220) * .22, 0, 1), (44, 30, 24), (80, 52, 36), (116, 78, 52)); hl = smooth(.55, .95, rm) * (1 - rust); c = mixc(mixc(base, base * rgb(196, 160, 124), hl), rc, rust); c = c * (1 - pt * .3)[..., None]
    return 'steel', c, h, np.clip(.34 + sc * .14 + f3 * .015 - scr * .05 + hl * .18 + rust * .5, .12, 1), None

def stone(out):
    """the same rock as the walls, without joints, for things built block by block"""
    f1 = field(901, 2.6, .8, 14); f2 = field(902, 2.0, 6, 60); f3 = field(903, 1.2, 40, 230); fc = facets(904, 1800, .09); a = .75; tool = np.sin((X * np.cos(a) + Y * np.sin(a)) * 2 * np.pi * 22.02 + f1 * 1.6 + f2) * smooth(.2, 1.5, field(905, 2, 1, 9)); h = f1 * .0036 + f2 * .0008 + f3 * .00025 + fc * .034 * smooth(-.6, 1.4, field(906, 2, .8, 5)) + tool * .0004 - pits(907, 45, 1.9) * .0016 - pits(908, 110, 1.7) * .0005; ck = cracks(909, 10, .0017, .8); h = h - ck * .005; h = blur(h, .0006); ao = occlusion(h, 1.2); c = tone(np.clip(.55 + f1 * .08 + field(910, 2.2, .5, 4) * .12, 0, 1), (74, 68, 62), (108, 99, 88), (131, 121, 106), (156, 146, 128)); c = c * (1 + f3 * .045 + f2 * .03 - pits(908, 110, 1.7) * .14 - pits(907, 45, 1.9) * .10)[..., None]; sp = field(911, .6, 90, 240); c *= (1 + np.clip(sp - 1.6, 0, 2) * .16 - np.clip(-sp - 1.7, 0, 2) * .22)[..., None]; c = mixc(c, c * rgb(92, 76, 60) * 1.35, smooth(.95, .5, ao) * .8); dm = smooth(.3, 1.6, field(912, 2.5, .4, 6)); c = mixc(c, c * .7, dm * .5); c = c * (1 - ck * .6)[..., None]
    return 'stone', c, h, np.clip(.86 - dm * .22 + f2 * .02, .3, 1), None

def cloth(out):
    """coarse sacking, close up. used for cushions, patches, tags and rope"""
    p = 1 / 176.; wx, wy = field(1001, 2.2, 1, 12) * .0012, field(1002, 2.2, 1, 12) * .0012; a, b = (X + wx) / p, (Y + wy) / p; ia, ib = np.floor(a).astype(int), np.floor(b).astype(int); fa, fb = a - ia - .5, b - ib - .5; over = (ia + ib) % 2 == 0; r = rng(1003); ta, tb = 1 + r.normal(size=4096) * .16, 1 + r.normal(size=4096) * .16; A = np.sqrt(np.clip(1 - (fa * 2.05 / ta[ia % 704]) ** 2, 0, 1)); B = np.sqrt(np.clip(1 - (fb * 2.05 / tb[ib % 352]) ** 2, 0, 1)); hu = np.where(over, A * (.62 + .38 * np.cos(fb * np.pi)), B * (.62 + .38 * np.cos(fa * np.pi))); lo = np.where(over, B, A) * .35; h = np.maximum(hu, lo) * .0017 + field(1004, 2.4, 1, 12) * .0012 + field(1005, 1, 60, 240) * .00016; fz = field(1006, .8, 40, 240); h = blur(h, .0004); ao = occlusion(h, 1.4); c = tone(np.clip(.5 + np.where(over, (ta[ia % 704] - 1), (tb[ib % 352] - 1)) * 1.1 + fz * .07 + field(1007, 2.2, .5, 9) * .06, 0, 1), (128, 110, 84), (168, 150, 120), (198, 182, 152)); c = mixc(c, c * rgb(120, 92, 66), smooth(.95, .4, ao) * .8); st = smooth(.8, 1.7, field(1008, 2.5, .5, 12)); c = mixc(c, c * rgb(150, 118, 84), st * .6); return 'cloth', c, h, np.full((H, W), .95), None

MATS = {'castle': castle, 'flags': flags, 'planks': planks, 'iron': iron, 'rock': rock, 'padding': padding, 'steel': steel, 'stone': stone, 'cloth': cloth}
if __name__ == '__main__':
    import json
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    for k in sys.argv[2:] or MATS:
        name, c, h, ro, R = MATS[k](out); n, ao = save(name, c, h, ro, out); m = smooth(.75, .55, ro) if k == 'steel' else None; preview(c, n, ao, ro, f'{out}/{name}_p.jpg', m, C=(1., .80, .58), L=((.7, 1.5, .8), (3.1, 1.3, 1.)), power=1.3)
        if R is not None: json.dump([[round(float(q), 4) for q in t] for t in R], open(f'{out}/{name}_rects.json', 'w'))
