"""Sculpts the stuffed animals. Shapes are written as distance fields, turned into skin, thinned out, sewn and packed.
python plush.py out_dir [monkey|bear|boss|moth ...]"""
import numpy as np, numba as nb, json, sys, base64, os, math, time
from skimage.measure import marching_cubes
J = nb.njit(fastmath=True, cache=True)
# ------------------------------------------------------------------ shapes
@J
def el(x, y, z, cx, cy, cz, rx, ry, rz):
    a, b, c = (x - cx) / rx, (y - cy) / ry, (z - cz) / rz; k0 = math.sqrt(a * a + b * b + c * c); k1 = math.sqrt((a / rx) ** 2 + (b / ry) ** 2 + (c / rz) ** 2); return k0 * (k0 - 1.) / max(k1, 1e-6) if k0 > .2 else (k0 - 1.) * min(rx, ry, rz)
@J
def smin(a, b, k): h = max(k - abs(a - b), 0.) / k; return min(a, b) - h * h * k * .25
@J
def smax(a, b, k): return -smin(-a, -b, k)
@J
def cap(x, y, z, ax, ay, az, bx, by, bz, ra, rb):
    dx, dy, dz = bx - ax, by - ay, bz - az; t = ((x - ax) * dx + (y - ay) * dy + (z - az) * dz) / (dx * dx + dy * dy + dz * dz); t = min(max(t, 0.), 1.); return math.sqrt((x - ax - dx * t) ** 2 + (y - ay - dy * t) ** 2 + (z - az - dz * t) ** 2) - (ra + (rb - ra) * t)
@J
def e2(x, y, cx, cy, rx, ry): a, b = (x - cx) / rx, (y - cy) / ry; k0 = math.sqrt(a * a + b * b); k1 = math.sqrt((a / rx) ** 2 + (b / ry) ** 2); return k0 * (k0 - 1.) / max(k1, 1e-6)
@J
def ss(a, b, x): t = min(max((x - a) / (b - a), 0.), 1.); return t * t * (3 - 2 * t)
@J
def lumps(x, y, z, f, s): return (math.sin(x * f + s) * math.sin(y * f * 1.13 + s * 2.1) + math.sin(y * f * .83 + s * 1.7) * math.sin(z * f * 1.21 + s) + math.sin(z * f * .91 + s * .7) * math.sin(x * f * 1.31 + s * 3.1)) / 3
def unit(v): v = np.asarray(v, float); return v / np.linalg.norm(v)

# ------------------------------------------------------------------ monkey. eyes at zero, looking along -z. hands hang a little out from the body
NECK = np.array([0, -.14, .09]); LEAN = unit([0, 1, -.28]); TO = NECK - .24 * LEAN; ca, sa = LEAN[1], -LEAN[2]
S0 = np.array([.19, -.22, .09]); U0 = unit([.50, -.80, .18]); F0 = unit([.16, -.86, -.48]); E0 = S0 + .38 * U0; H0 = E0 + .38 * F0
_x = unit(F0 * .75 + np.array([0, .12, -.66])); HX = _x; HY = unit(-F0 + F0.dot(HX) * HX); HZ = np.cross(HX, HY)
@J
def tl(x, y, z):  # world to body, which leans forward
    y0, z0 = y - TO[1], z - TO[2]; return x, y0 * ca - z0 * sa, y0 * sa + z0 * ca
@J
def face(x, y, z):
    a = abs(x); f = smin(e2(a, y, .049, .036, .066, .052), e2(x, y, 0., -.080, .103, .066), .035); return max(f, z - .01)
@J
def mhead(x, y, z0):
    z = z0 - .07; a = abs(x); d = el(x, y, z, 0., .028, .052, .172, .170, .166); d = smin(d, el(x, y, z, 0., .122, .070, .085, .083, .112), .07); d = smin(d, el(a, y, z, .096, -.048, .004, .070, .076, .085), .05); d = smin(d, el(x, y, z, 0., .012, -.060, .120, .086, .068), .04)
    d = smin(d, cap(a, y, z, 0., .083, -.121, .094, .066, -.090, .027, .024), .026); d = smin(d, el(x, y, z, 0., -.068, -.106, .098, .062, .080), .035); d = smin(d, el(x, y, z, 0., -.110, -.088, .066, .032, .060), .022)
    d = smax(d, -el(a, y, z, .053, .030, -.156, .037, .031, .023), .018)
    if z < -.05:
        ym = -.086 + x * x * 1.9; d += .0065 * math.exp(-((y - ym) / .0055) ** 2) * ss(.080, .058, a); d += .0075 * math.exp(-(((a - .022) / .012) ** 2 + ((y + .036) / .0085) ** 2)) * (1. if z < -.13 else 0.)
    # ears: a dish with a rim
    ex, ey, ez = a - .180, y - .032, z - .052; c, s = .87, .49; u, w = ex * c + ez * s, -ex * s + ez * c; ear = el(u, ey, w, .016, 0., 0., .052, .056, .019); ear = smax(ear, -el(u, ey, w, .020, 0., -.024, .036, .040, .020), .010); d = smin(d, ear, .014)
    m = face(x, y, z); d += .0042 * math.exp(-(m / .0062) ** 2); return d + .0022 * lumps(x, y, z, 34., 1.3)
@J
def panel(x, y, z): a = abs(x); return max(smin(e2(a, y, .056, .088, .086, .074), e2(x, y, 0., -.025, .116, .135), .05), z + .01)
@J
def torso(x, y, z):
    a = abs(x); d = el(x, y, z, 0., .055, .0, .203, .212, .160); d = smin(d, cap(a, y, z, 0., .172, .016, .135, .136, .012, .092, .086), .07); d = smin(d, el(a, y, z, .074, .078, -.102, .088, .076, .060), .045); d = smin(d, el(x, y, z, 0., -.165, .006, .166, .180, .146), .08); d = smin(d, el(x, y, z, 0., -.190, -.050, .112, .105, .102), .06)
    d += .0045 * math.exp(-(panel(x, y, z) / .0065) ** 2); return d + .003 * lumps(x, y, z, 27., 4.)
@J
def bulge(x, z, s): return s * max(1. - (x * x + z * z) / .026, 0.)
@J
def mchest(x0, y0, z0): x, y, z = tl(x0, y0, z0); return smax(torso(x, y, z), -(y + .070 + bulge(x, z, .034)), .014)
@J
def mbelly(x0, y0, z0): x, y, z = tl(x0, y0, z0); return smax(torso(x, y, z), y + .070 - bulge(x, z, .034), .014)
@J
def hl(x, y, z): a, b, c = x - H0[0], y - H0[1], z - H0[2]; return a * HX[0] + b * HX[1] + c * HX[2], a * HY[0] + b * HY[1] + c * HY[2], a * HZ[0] + b * HZ[1] + c * HZ[2]
@J
def palm(u, v, w): return smin(v - .010 + .10 * u, .084 - u, .02)
@J
def hand(u, v, w):
    d = el(u, v, w, .050, 0., .0, .078, .040, .068); d = smin(d, el(u, v, w, .094, .004, 0., .040, .034, .068), .03)
    d = smin(d, min(min(cap(u, v, w, .10, .006, -.044, .158, .004, -.054, .0275, .0265), cap(u, v, w, .158, .004, -.054, .194, -.012, -.057, .0265, .0225)), min(min(cap(u, v, w, .104, .007, .002, .172, .006, .003, .0285, .0275), cap(u, v, w, .172, .006, .003, .212, -.012, .003, .0275, .0235)), min(cap(u, v, w, .10, .004, .046, .152, .001, .059, .0270, .0255), cap(u, v, w, .152, .001, .059, .186, -.014, .064, .0255, .0215)))), .012)
    t = min(cap(u, v, w, .025, -.004, -.050, .072, -.010, -.096, .030, .0265), cap(u, v, w, .072, -.010, -.096, .108, -.018, -.112, .0265, .0225)); return smin(d, t, .018)
@J
def marm(x, y, z):
    d = el(x, y, z, S0[0], S0[1], S0[2], .097, .100, .096); d = smin(d, cap(x, y, z, S0[0], S0[1], S0[2], E0[0], E0[1], E0[2], .090, .074), .05); mx, my, mz = E0[0] + F0[0] * .13, E0[1] + F0[1] * .13, E0[2] + F0[2] * .13
    d = smin(d, cap(x, y, z, E0[0], E0[1], E0[2], H0[0], H0[1], H0[2], .078, .058), .04); d = smin(d, cap(x, y, z, E0[0], E0[1], E0[2], mx, my, mz, .080, .087), .05); u, v, w = hl(x, y, z); d = smin(d, hand(u, v, w), .035)
    if u > -.06: d += .0040 * math.exp(-(palm(u, v, w) / .0055) ** 2) * ss(-.06, -.02, u)
    return d + .0024 * lumps(x, y, z, 31., 7.)
@J
def mall(x, y, z): return min(min(mhead(x, y, z), torso(*tl(x, y, z))), marm(abs(x), y, z))

# ------------------------------------------------------------------ teddy. feet at zero, looking along -z. every limb turns on its own joint
BH, BT, BA, BL = np.array([0, 1.13, -.02]), np.array([0, .62, 0]), np.array([.30, .84, 0]), np.array([.15, .38, 0]); BO = np.zeros(1)
@J
def bmask(x, y, z): return max(e2(x, y, 0., -.070, .122, .098), z + .10)
@J
def bhead(x0, y0, z0):
    x, y, z = x0 - BH[0], y0 - BH[1], z0 - BH[2]; a = abs(x); d = el(x, y, z, 0., .010, .012, .238, .220, .212); d = smin(d, el(a, y, z, .110, -.060, -.050, .108, .100, .115), .08); d = smin(d, el(x, y, z, 0., .090, -.080, .150, .100, .110), .08)
    d = smin(d, cap(x, y, z, 0., -.058, -.15, 0., -.066, -.232, .098, .074), .05); d = smin(d, el(x, y, z, 0., -.118, -.195, .062, .034, .060), .025)
    # a frown: two folds that sink towards the nose
    d = smin(d, cap(a, y, z, .040, .072, -.205, .140, .128, -.155, .026, .030), .035); d = smax(d, -el(a, y, z, .094, .040, -.226, .038, .032, .030), .022)
    ex, ey, ez = a - .182, y - .188, z - .020; c, s = .92, .39; u, w = ex * c + ez * s, -ex * s + ez * c; ear = el(u, ey, w, .012, .012, 0., .088, .084, .036); ear = smax(ear, -el(u, ey, w, .012, .012, -.040, .062, .058, .030), .016); d = smin(d, ear, .022)
    if z < -.16: d += .007 * math.exp(-((y + .098 - abs(x) * .30) / .007) ** 2) * ss(.085, .06, a) + .006 * math.exp(-(x / .006) ** 2) * ss(-.028, -.045, y) * ss(-.105, -.095, y)
    d += .005 * math.exp(-(bmask(x, y, z) / .008) ** 2); d += .0045 * math.exp(-(x / .0075) ** 2) * ss(-.02, .06, y); return d + .0035 * lumps(x, y, z, 25., 2.)
@J
def bbody(x0, y0, z0):
    x, y, z = x0 - BT[0], y0 - BT[1], z0 - BT[2]; a = abs(x); d = el(x, y, z, 0., -.050, -.012, .268, .270, .238); d = smin(d, el(x, y, z, 0., .165, .010, .205, .185, .180), .10); d = smin(d, el(x, y, z, 0., .215, .075, .110, .110, .105), .08); d = smin(d, el(x, y, z, 0., -.080, -.090, .195, .190, .165), .06)
    d += .006 * math.exp(-(x / .009) ** 2) * (1. if z < 0. else .7); d += .012 * math.exp(-((x + .115) ** 2 / .0030 + ((y + .03) / .070) ** 2)) * (1. if z < -.1 else 0.); return d + .005 * lumps(x, y, z, 21., 5.)
@J
def barm(x0, y0, z0):
    x, y, z = abs(x0) - BA[0], y0 - BA[1], z0 - BA[2]; d = el(x, y, z, .0, -.025, .0, .092, .105, .100); d = smin(d, cap(x, y, z, 0., -.03, 0., .012, -.24, -.010, .092, .082), .05); d = smin(d, cap(x, y, z, .012, -.24, -.010, .004, -.405, -.050, .080, .083), .05); d = smin(d, el(x, y, z, .0, -.435, -.066, .080, .074, .086), .04)
    d += .0045 * math.exp(-((x + .02) / .008) ** 2) * ss(.02, -.06, y) * (1. if z > 0. else 0.); m = e2(x, y, 0., -.425, .052, .058); d += .0045 * math.exp(-(m / .0075) ** 2) * (1. if z < -.09 else 0.); return d + .003 * lumps(x, y, z, 24., 9.)
@J
def bleg(x0, y0, z0):
    x, y, z = abs(x0) - BL[0], y0 - BL[1], z0 - BL[2]; d = el(x, y, z, .0, -.045, .0, .118, .130, .125); d = smin(d, cap(x, y, z, 0., -.06, 0., 0., -.25, .010, .108, .088), .05); d = smin(d, el(x, y, z, .0, -.300, -.062, .090, .076, .150), .05); d = smin(d, el(x, y, z, .0, -.285, -.150, .088, .090, .062), .04); d = smax(d, -(y + .372), .02)
    m = e2(x, y, 0., -.290, .064, .066); d += .005 * math.exp(-(m / .0075) ** 2) * (1. if z < -.17 else 0.); return d + .003 * lumps(x, y, z, 24., 3.)
@J
def ball(x, y, z): return min(min(bhead(x, y, z), bbody(x, y, z)), min(barm(x, y, z), bleg(x, y, z)))

# ------------------------------------------------------------------ a moth made of the same stuff
@J
def mothb(x, y, z):
    a = abs(x); d = el(x, y, z, 0., .010, -.02, .062, .058, .078); d = smin(d, el(x, y, z, 0., -.008, .110, .050, .047, .115), .03); d = smin(d, el(x, y, z, 0., .006, -.115, .050, .046, .044), .02); d += .004 * math.sin(z * 150.) * ss(.04, .08, z); return smin(d, cap(a, y, z, .02, -.012, -.15, .012, -.03, -.185, .013, .008), .012)

# ------------------------------------------------------------------ skin
def grid(f, lo, hi, h):
    n = np.ceil((np.array(hi) - lo) / h).astype(int) + 1; return _grid(f, np.array(lo, float), n[0], n[1], n[2], h)
@nb.njit(parallel=True, fastmath=True)
def _grid(f, lo, a, b, c, h):
    o = np.empty((a, b, c), np.float32)
    for i in nb.prange(a):
        for j in range(b):
            for k in range(c): o[i, j, k] = f(lo[0] + i * h, lo[1] + j * h, lo[2] + k * h)
    return o
@nb.njit(fastmath=True)
def at(f, P):
    o = np.empty(len(P))
    for i in range(len(P)): o[i] = f(P[i, 0], P[i, 1], P[i, 2])
    return o
def grad(f, P, e=.002):
    g = np.stack([at(f, P + d) - at(f, P - d) for d in np.eye(3) * e], 1); return g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
def onto(f, P, n=4, e=.002):
    for _ in range(n): P = P - grad(f, P, e) * at(f, P)[:, None]
    return P
def thin(P, F, n):
    import bpy
    me = bpy.data.meshes.new('m'); me.from_pydata(P.tolist(), [], F.tolist()); ob = bpy.data.objects.new('m', me); bpy.context.scene.collection.objects.link(ob); bpy.context.view_layer.objects.active = ob; m = ob.modifiers.new('d', 'DECIMATE'); m.ratio = min(1, n / len(F)); m.use_collapse_triangulate = True; ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh(); q = np.empty(len(ev.vertices) * 3, np.float32); ev.vertices.foreach_get('co', q); ev.calc_loop_triangles(); t = np.empty(len(ev.loop_triangles) * 3, np.int32); ev.loop_triangles.foreach_get('vertices', t); bpy.data.objects.remove(ob); return q.reshape(-1, 3).astype(float), t.reshape(-1, 3)
def relax(f, P, F, n=6):
    """slide points sideways until the triangles are even, then put them back on the skin"""
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); e = np.concatenate([e, e[:, ::-1]]); c = np.bincount(e[:, 0], minlength=len(P))[:, None]
    for _ in range(n):
        s = np.stack([np.bincount(e[:, 0], P[e[:, 1], k], len(P)) for k in range(3)], 1) / np.maximum(c, 1); N = grad(f, P); d = s - P; d -= N * (d * N).sum(1, keepdims=True); P = onto(f, P + d * .5, 1)
    return onto(f, P, 3)
def skin(f, lo, hi, n, h=.005):
    v = grid(f, lo, hi, h); P, F, _, _ = marching_cubes(v, 0., spacing=(h,) * 3); P = P + np.array(lo); F = F[:, ::-1] if _outward(P, F, f) < 0 else F; P, F = thin(P, F, n); P = relax(f, P, F); return P, F
def _outward(P, F, f): a, b, c = P[F[::50, 0]], P[F[::50, 1]], P[F[::50, 2]]; n = np.cross(b - a, c - a); return np.sign((n * grad(f, (a + b + c) / 3)).sum())
def occ(f, P, N, r=.11):
    o = np.zeros(len(P))
    for i, h in enumerate([.12, .25, .45, .7, 1.]): o += np.clip(h * r - at(f, P + N * h * r), 0, None) / (h * r) * [.3, .25, .2, .15, .1][i]
    return np.clip(1 - o * 1.35, .06, 1)

FUR, COTTON, THREAD, GLOSS, METAL, CLOTH = range(6)
class Toy:
    def __init__(self, f): self.f = f; self.p, self.n, self.i, self.len, self.typ, self.flow, self.ao, self.b, self.seam, self.col, self.cw, self.bw = ([] for _ in range(12)); self.k = 0
    def add(self, P, N, F, length=0., typ=FUR, flow=None, bones=None, seam=0, col=None, pale=0., ao=None, own=None):
        n = len(P); A = lambda v, d=1: np.broadcast_to(np.asarray(v, float).reshape((-1, d) if np.ndim(v) else (1, d)), (n, d)) if d > 1 or np.ndim(v) == 0 else np.asarray(v, float).reshape(n, 1)
        self.p.append(P); self.n.append(N); self.i.append(F + self.k); self.k += n; self.len.append(A(length)); self.typ.append(A(typ)); self.flow.append(np.zeros((n, 3)) if flow is None else flow); self.ao.append((occ(self.f, P, N) if ao is None else np.broadcast_to(np.asarray(ao, float), (n,))).reshape(n, 1)); self.b.append(np.zeros((n, 3)) if bones is None else np.broadcast_to(np.asarray(bones, float), (n, 3))); self.seam.append(A(seam)); has = col is not None
        c = np.zeros((n, 3)) if not has else np.broadcast_to(np.asarray(col, float), (n, 3)); self.col.append(c); self.cw.append(A(1. if has and own is None else (own if own is not None else 0.))); self.bw.append(A(pale)); return self
    def out(self, scale=1.3):
        c = lambda a: np.concatenate(a); P, N = c(self.p), c(self.n); N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9); n = len(P); assert n < 65536; r = lambda a, lo, hi: np.clip(np.round(a), lo, hi); ty = c(self.typ)[:, 0]
        # soft skin and hard bits are drawn apart: only skin has fur
        F = c(self.i); soft = ty[F[:, 0]] < 1; fur, hard = F[soft].astype('<u2'), F[~soft].astype('<u2'); b = c(self.b); B = [np.c_[r(P / scale * 32767, -32767, 32767), r(c(self.len)[:, 0] / .05 * 32767, 0, 32767)].astype('<i2'), np.c_[r(N * 127, -127, 127), ty].astype('i1'), np.c_[r(c(self.flow) * 127, -127, 127), r(c(self.ao)[:, 0] * 127, 0, 127)].astype('i1'), np.c_[b[:, 0], b[:, 1], r(b[:, 2] * 255, 0, 255), c(self.seam)[:, 0]].astype('u1'), np.c_[r(np.sqrt(np.clip(c(self.col), 0, 1)) * 255, 0, 255), r(c(self.cw)[:, 0] * 255, 0, 255)].astype('u1'), np.c_[r(c(self.bw)[:, 0] * 255, 0, 255), r(c(self.len)[:, 0] / .05 * 255, 0, 255), np.zeros((n, 2))].astype('u1')]
        return dict(v=n, a=len(fur), b=len(hard), scale=scale, d=base64.b64encode(b''.join(q.tobytes() for q in B + [fur, hard])).decode())

# ------------------------------------------------------------------ thread, buttons, steel
def frame(n): n = unit(n); a = unit(np.cross([0, 1, 0] if abs(n[1]) < .9 else [1, 0, 0], n)); return a, np.cross(n, a), n
def tube(pts, rad, sides, closed=False):
    pts = np.asarray(pts, float); rad = np.broadcast_to(rad, len(pts)); T = np.gradient(pts, axis=0); a, b, _ = frame(T[0]); P, N, F = [], [], []
    for i, (p, t) in enumerate(zip(pts, T)):
        t = unit(t); a = unit(a - t * a.dot(t)); b = np.cross(t, a)
        for k in range(sides): w = k / sides * 2 * math.pi; n = a * math.cos(w) + b * math.sin(w); P.append(p + n * rad[i]); N.append(n)
        if i:
            for k in range(sides): q = (k + 1) % sides; A, B = (i - 1) * sides, i * sides; F += [[A + k, A + q, B + k], [A + q, B + q, B + k]]
    return np.array(P), np.array(N), np.array(F)
def lathe(prof, sides, o, n, r=1.):
    """prof: list of (radius, height) from the middle out"""
    a, b, c = frame(n); pr = np.array(prof, float) * r; P, N, F = [], [], []; t = np.gradient(pr, axis=0); nr = np.stack([-t[:, 1], t[:, 0]], 1); nr /= np.linalg.norm(nr, axis=1, keepdims=True); m = len(pr)
    for k in range(sides):
        w = k / sides * 2 * math.pi; d = a * math.cos(w) + b * math.sin(w)
        for i in range(m): P.append(o + d * pr[i, 0] + c * pr[i, 1]); N.append(d * nr[i, 0] + c * nr[i, 1])
    for k in range(sides):
        q = (k + 1) % sides
        for i in range(m - 1): A, B = k * m + i, q * m + i; F += [[A, A + 1, B], [A + 1, B + 1, B]] if i else [[A, A + 1, B + 1]]
    return np.array(P), np.array(N), np.array(F)
def stitch(T, f, at_, along, L, r, col, bones, seam=0, sides=5, lift=.0, rough=0., ao=None):
    """one loop of thread that dives in at both ends"""
    along = np.asarray(along, float); u = np.array([-.5, -.36, 0, .36, .5]) if sides > 3 else np.array([-.5, 0, .5]); P = np.asarray(at_) + along[None] * (u * L)[:, None]; Q = onto(f, P); N = grad(f, Q, .004); h = (np.array([-1.1, .35, .75, .35, -1.1]) if sides > 3 else np.array([-.9, .8, -.9])) * r + lift; Q = Q + N * h[:, None]; p, n, F = tube(Q, r, sides); T.add(p, n, F, typ=THREAD, col=col, bones=bones, seam=seam, ao=.9 if ao is None else ao)
def line(P, F, m):
    """where a value on the skin crosses zero, as loops of points"""
    seg = {}; k = lambda a, b: (min(a, b), max(a, b)); s = m > 0
    for t in F[np.logical_and(s[F].any(1), ~s[F].all(1))]:
        c = [k(t[i], t[(i + 1) % 3]) for i in range(3) if s[t[i]] != s[t[(i + 1) % 3]]]
        if len(c) == 2: seg.setdefault(c[0], []).append(c[1]); seg.setdefault(c[1], []).append(c[0])
    pt = lambda e: P[e[0]] + (P[e[1]] - P[e[0]]) * (m[e[0]] / (m[e[0]] - m[e[1]])); out = []; left = set(seg)
    while left:
        ends = [e for e in left if len(seg[e]) == 1]; c = ends[0] if ends else next(iter(left)); L = [c]; left.discard(c)
        while True:
            nx = [e for e in seg[c] if e in left]
            if not nx: break
            c = nx[0]; left.discard(c); L.append(c)
        out.append((np.array([pt(e) for e in L]), not ends))
    return sorted(out, key=lambda q: -len(q[0]))
def even(L, step, closed):
    if closed: L = np.concatenate([L, L[:1]])
    for _ in range(3): L[1:-1] = L[1:-1] * .5 + (L[:-2] + L[2:]) * .25
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))]; n = max(2, int(d[-1] / step)); t = np.linspace(0, d[-1], n + 1)[:-1] if closed else np.linspace(0, d[-1], n); g = lambda s: np.stack([np.interp(s, d, L[:, k]) for k in range(3)], 1); e = step * .2; p = g(t); q = g(np.minimum(t + e, d[-1])) - g(np.maximum(t - e, 0)); return p, q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9)
def button(T, o, n, r, col, bones, hi, seam=0, thread=(.05, .035, .03), typ=GLOSS, four=True):
    pr = [(0, .16), (.50, .16), (.60, .20), (.72, .30), (.86, .30), (.97, .20), (1., .04), (.97, -.16)] if hi else [(0, .16), (.60, .20), (.78, .30), (.97, .18), (.98, -.14)]; p, q, F = lathe(pr, 24 if hi else 16, np.asarray(o, float), n, r); T.add(p, q, F, typ=typ, col=col, bones=bones, seam=seam, ao=.95); a, b, c = frame(n); w = .5; a, b = a * math.cos(w) + b * math.sin(w), b * math.cos(w) - a * math.sin(w)
    H = [(-1, -1), (1, -1), (1, 1), (-1, 1)] if four else [(-1, 0), (1, 0)]
    for u, v in H: p, q, F = lathe([(0, .012), (.10, .012)], 7 if hi else 5, o + (a * u + b * v) * r * (.20 if four else .22) + c * r * .16, n, r); T.add(p, q, F, typ=THREAD, col=(.004, .003, .003), bones=bones, seam=seam, ao=.2)
    for (u, v), (s, t) in ([(H[0], H[2]), (H[1], H[3])] if four else [(H[0], H[1])]):
        A, B = o + (a * u + b * v) * r * .2 + c * r * .15, o + (a * s + b * t) * r * .2 + c * r * .15; M = (A + B) / 2 + c * r * (.14 if s == 1 else .19); p, q, F = tube(np.array([A, A * .5 + M * .5 + c * r * .035, M, B * .5 + M * .5 + c * r * .035, B]), r * .058, 5 if hi else 3); T.add(p, q, F, typ=THREAD, col=thread, bones=bones, seam=seam, ao=.9)
def satin(T, f, quad, n, r, col, bones, sides=4, lift=.0022):
    """a patch filled with threads that lie side by side. quad(u) gives both ends"""
    for i in range(n):
        A, B = quad((i + .5) / n); A, B = np.array(A, float), np.array(B, float); P = np.stack([A, A * .7 + B * .3, A * .3 + B * .7, B]); Q = onto(f, P); N = grad(f, Q, .006); Q = Q + N * (np.array([-.4, .75, .75, -.4]) * r + lift * np.array([.3, 1, 1, .3]))[:, None]; p, q, F = tube(Q, r, sides); T.add(p, q, F, typ=THREAD, col=np.array(col) * (.85 + .3 * ((i * 7919) % 13) / 13), bones=bones, ao=.95)
def cushion(T, f, quad, n, r, col, bones, m=7, puff=.008, seed=3):
    """satin stitch: one closed cushion of thread. quad(u) gives both ends of the thread at u"""
    R = np.random.default_rng(seed); c = 2 * n + 1; U_ = np.linspace(0, 1, c); V_ = .5 - .5 * np.cos(np.linspace(0, math.pi, m)); P = np.array([[np.array(quad(u)[0], float) * (1 - v) + np.array(quad(u)[1], float) * v for v in V_] for u in U_]); Q = onto(f, P.reshape(-1, 3), 6); N = grad(f, Q, .012); u, v = [a.reshape(-1) for a in np.meshgrid(U_, V_, indexing='ij')]; mid = np.arange(c).repeat(m) % 2; ed = np.clip(np.minimum(np.minimum(u, 1 - u) * 5, np.minimum(v, 1 - v) * 4.5), 0, 1) ** .55
    Q = Q + N * (puff * ed + r * (.55 * mid - .35) * (ed > .3) - .0025 * (1 - ed))[:, None]; G = Q.reshape(c, m, 3); du = np.gradient(G, axis=0); dv = np.gradient(G, axis=1); nn = np.cross(du, dv).reshape(-1, 3); nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9); sgn = np.sign((nn * N).sum(1, keepdims=True)); nn = nn * np.where(sgn == 0, 1, sgn) + N * .55; nn /= np.linalg.norm(nn, axis=1, keepdims=True); F = []
    for i in range(c - 1):
        for j in range(m - 1): a, b, d, e = i * m + j, i * m + j + 1, (i + 1) * m + j, (i + 1) * m + j + 1; F += [[a, b, d], [b, e, d]]
    F = np.array(F); F = F if np.cross(Q[F[0, 1]] - Q[F[0, 0]], Q[F[0, 2]] - Q[F[0, 0]]) @ N[0] > 0 or np.median([(np.cross(Q[t[1]] - Q[t[0]], Q[t[2]] - Q[t[0]]) @ N[t[0]]) for t in F]) > 0 else F[:, ::-1]; if_ = np.repeat(.7 + .7 * R.random(c), m); T.add(Q, nn, F, typ=THREAD, col=np.array(col)[None] * (if_ * np.where(mid, 1.25, .35))[:, None], bones=bones, ao=.55 + .45 * ed)
def block(T, o, a, b, c, typ, col, bones, ao=.9, bev=.72):
    """a small block with its edges filed down. a, b, c: half sizes as vectors, c points outwards"""
    P, N, F = [], [], []; f6 = [((0, 1), (2, 1), 1), ((0, -1), (2, 1), -1), ((1, 1), (2, 1), -1), ((1, -1), (2, 1), 1), ((2, 1), (0, 1), 1), ]; ax = [np.asarray(q, float) for q in (a, b, c)]
    top = [o + ax[0] * x * bev + ax[1] * y * bev + ax[2] for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]; low = [o + ax[0] * x + ax[1] * y + ax[2] * .35 for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]; bot = [o + ax[0] * x + ax[1] * y - ax[2] for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    def quad4(v): v = np.array(v); n = np.cross(v[1] - v[0], v[2] - v[0]); n = unit(n); k = n @ (v.mean(0) - o) > 0; F.extend((np.array([[0, 1, 2], [0, 2, 3]] if k else [[0, 2, 1], [0, 3, 2]]) + sum(len(p) for p in P)).tolist()); P.append(v); N.append(np.tile(n if k else -n, (4, 1)))
    quad4(top)
    for i in range(4): j = (i + 1) % 4; quad4([top[i], top[j], low[j], low[i]]); quad4([low[i], low[j], bot[j], bot[i]])
    T.add(np.concatenate(P), np.concatenate(N), np.array(F), typ=typ, col=col, bones=bones, ao=ao)
def zipper(T, f, line_, hi, bones, gap, metal=(.50, .40, .20), tape=(.022, .019, .022)):
    """two strips of tape, two rows of teeth that bite into each other, and the thing you pull"""
    L = onto(f, np.asarray(line_, float), 6); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))]; tot = d[-1]; at_s = lambda s: np.stack([np.interp(s, d, L[:, k]) for k in range(3)], 1); st = .0056 if hi else .0088; k = int(tot / st); s = np.linspace(0, tot, k); p = at_s(s)
    for _ in range(4): p[1:-1] = p[1:-1] * .5 + (p[:-2] + p[2:]) * .25
    n = grad(f, p, .016)
    for _ in range(6): n[1:-1] = n[1:-1] * .5 + (n[:-2] + n[2:]) * .25
    n /= np.linalg.norm(n, axis=1, keepdims=True); t = np.gradient(p, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True); u = np.cross(n, t); u *= np.sign(u[:, 1:2]); u /= np.linalg.norm(u, axis=1, keepdims=True); g = np.array([gap(x / tot) for x in s]); rows = lambda e, W, H: np.stack([onto(f, p + u * (e * (g + w))[:, None], 3) * (1 if w > .006 else 0) + (p + u * (e * (g + w))[:, None]) * (0 if w > .006 else 1) + n * h for w, h in zip(W, H)], 1)
    def sheet(Q, col, typ, up=1): c, m = Q.shape[:2]; du, dv = np.gradient(Q, axis=0), np.gradient(Q, axis=1); q = np.cross(du, dv); q /= np.maximum(np.linalg.norm(q, axis=2, keepdims=True), 1e-9); q *= np.sign((q * n[:, None]).sum(2, keepdims=True)); F = np.array([w for i in range(c - 1) for j in range(m - 1) for a in [i * m + j] for w in ([a, a + 1, a + m], [a + 1, a + m + 1, a + m])]); V = Q.reshape(-1, 3); ok = np.median([np.cross(V[w[1]] - V[w[0]], V[w[2]] - V[w[0]]) @ n[w[0] // m] for w in F]) > 0; T.add(V, q.reshape(-1, 3), F if ok else F[:, ::-1], typ=typ, col=col, bones=bones, ao=.8)
    for e in (1, -1): sheet(rows(e, (.0005, .010, .020, .0225), (.0062, .0072, .0062, -.001)), tape, CLOTH)
    if g.max() > .002: sheet(np.stack([p - u * (g + .002)[:, None] + n * .0052, p - n * .004, p + u * (g + .002)[:, None] + n * .0052], 1), (.010, .002, .003), CLOTH)
    for i in range(k):
        e = 1 if i % 2 else -1; o = p[i] + u[i] * e * (g[i] + .0030) + n[i] * .0088; block(T, o, t[i] * st * .40, u[i] * .0068, n[i] * .0040, METAL, np.array(metal) * (.8 + .4 * ((i * 7919) % 17) / 17), bones)
        if g[i] > .003: o = p[i] - u[i] * e * (g[i] + .0030) + n[i] * .0088; block(T, o, t[i] * st * .40, u[i] * .0068, n[i] * .0040, METAL, np.array(metal) * .9, bones)
    # little stitches hold the tape down
    for i in range(1, k - 1, 4 if hi else 4):
        for e in (1, -1): o = onto(f, (p[i] + u[i] * e * (g[i] + .0205))[None])[0]; stitch(T, f, o, u[i], .0135, .0021 if hi else .0028, (.60, .45, .12), bones, sides=4 if hi else 3, lift=.0062)
    # the slider, its bridge, and a tab long enough for a paw
    i = int(k * .90); a, b, c = t[i], u[i], n[i]; o = p[i] + c * .0115; block(T, o, a * .0125, b * .0150, c * .0062, METAL, metal, bones, bev=.80); block(T, o + c * .0075, a * .0085, b * .0035, c * .0040, METAL, metal, bones); r0 = o + c * .0125; q, m, F = tube(np.array([r0 + b * .006, r0 + b * .001 + c * .005, r0 - b * .008 + c * .005, r0 - b * .013 + c * .001]), .0022, 5 if hi else 4); T.add(q, m, F, typ=METAL, col=metal, bones=bones, ao=.9); dn = unit(np.array([0, -1, 0]) + c * .10 + a * .12); w = unit(np.cross(dn, c)); o2 = r0 - b * .012 + dn * .026 + c * .003; block(T, o2, w * .0105, dn * .026, unit(np.cross(w, dn)) * (1 if np.cross(w, dn) @ c > 0 else -1) * .0026, METAL, np.array(metal) * 1.1, bones, bev=.86); block(T, o2 + dn * .012 + c * .0022, w * .0052, dn * .0075, c * .0012, METAL, np.array(metal) * .35, bones, ao=.5)
def rope(T, f, pts, r, col, bones, sides=4, lift=1.3, seam=0):
    Q = onto(f, np.asarray(pts, float)); Q = Q + grad(f, Q, .004) * r * lift; p, q, F = tube(Q, r, sides); T.add(p, q, F, typ=THREAD, col=col, bones=bones, seam=seam, ao=.9)
def tag(T, o, n, up, bones, w=.030, l=.052):
    """the washing label"""
    n, up = unit(n), unit(up); s = np.cross(up, n); P, N, F = [], [], []; m = 7
    for i in range(m):
        t = i / (m - 1); b = o + n * (l * t) - up * (.010 * t * t) + s * .004 * math.sin(t * 4)
        for e in (-1, 1): P.append(b + s * e * w / 2); N.append(up)
    for i in range(m - 1): A = i * 2; F += [[A, A + 1, A + 2], [A + 1, A + 3, A + 2]]
    P, N, F = np.array(P), np.array(N), np.array(F); T.add(P, N, F, typ=CLOTH, col=(.72, .69, .62), bones=bones, ao=.9); T.add(P - up * .0008, -N, F[:, ::-1], typ=CLOTH, col=(.66, .63, .56), bones=bones, ao=.8)
    for i, (a, b) in enumerate([(-.36, .30), (-.36, .36), (-.36, .1), (-.36, .34), (-.36, -.05)]):
        t = .30 + i * .13; k = lambda q, e: o + n * (l * q) - up * (.010 * q * q) + s * (.004 * math.sin(q * 4) + e * w) + up * .0007; Q = np.array([k(t, a), k(t, b), k(t + .045, a), k(t + .045, b)]); T.add(Q, np.tile(up, (4, 1)), np.array([[0, 1, 2], [1, 3, 2]]), typ=CLOTH, col=(.05, .04, .06) if i else (.35, .03, .03), bones=bones, ao=.9)

THR, DK = (.42, .35, .25), (.020, .013, .012)
def monkey(hi, mine=False):
    """bones: 0 head 1 chest 2 belly 3 upper 4 fore 5 hand (right), 6 7 8 (left). seams: 1 neck 2 right shoulder 3 left shoulder 4 waist. mine: the light one, with better arms, because you look at your own all day"""
    T = Toy(mall); K = .66 if hi else .24; sd = 4 if hi else 3; R = np.random.default_rng(5)
    # head
    P, F = skin(mhead, [-.26, -.17, -.17], [.26, .24, .32], int(2500 * K), .004); N = grad(mhead, P); Z = P[:, 2] - .07; m = np.array([face(*p) for p in np.c_[P[:, :2], Z]]); ear = np.clip((np.abs(P[:, 0]) - .172) / .02, 0, 1) * (Z < .12); furry = np.clip(m / .012, 0, 1); ln = .0022 + furry * (.0048 + .009 * np.clip(m / .06, 0, 1)); ln = ln * (1 - ear) + .0035 * ear; pale = np.maximum(1 - np.clip(m / .003, 0, 1), ear * (np.abs(P[:, 0]) > .188) * (N[:, 2] < -.25) * .9); neck = (np.hypot(P[:, 0], P[:, 2] - .095) < .070) & (P[:, 1] < -.10); flow = np.stack([P[:, 0] * 2.2, P[:, 1] * 1.4 - .15, np.full(len(P), .55)], 1); flow /= np.linalg.norm(flow, axis=1, keepdims=True)
    # someone mended this one before
    pc = onto(mhead, np.array([[.098, .150, .080]]))[0]; pn = grad(mhead, pc[None])[0]; a, b, _ = frame(pn); a, b = a * .9 + b * .43, b * .9 - a * .43; q = P - pc; pu, pv = q @ a, q @ b; pd = np.maximum(np.abs(pu) - .040, np.abs(pv) - .034); patch = (pd < 0) & (N @ pn > .2); ln = np.where(patch, .0009, np.where((pd < .012) & (N @ pn > .2), ln * .6, ln)); chk = .5 + .25 * (np.sin(pu * 420) > 0) + .25 * (np.sin(pv * 420) > 0); T.add(P, N, F, ln, flow=flow, bones=(0, 0, 0), seam=neck * 1., pale=np.where(patch, 0, pale), col=np.stack([.30 * chk + .02, .055 * chk + .012, .035 * chk + .01], 1), own=patch * 1.)
    for (L, cl), st, n in [(line(P, F, m)[0], .021, 0)]:
        p, t = even(L, st if hi else st * 1.6, cl)
        for x, d in zip(p, t):
            if x[1] < -.13: continue
            s = np.cross(grad(mhead, x[None])[0], d); stitch(T, mhead, x, unit(s + d * .25), .0135, .00125 if hi else .0017, THR, (0, 0, 0), sides=sd, lift=.0026)
    for i in range(20 if hi else 12):
        w = i / (20 if hi else 12) * 4; e, t = int(w), w % 1 - .5; x = pc + [a * t * .08 + b * .034, a * .04 - b * t * .068, -a * t * .08 - b * .034, -a * .04 + b * t * .068][e]; d = [b, a, -b, -a][e]; stitch(T, mhead, x, d, .013, .0013 if hi else .0017, (.55, .47, .33), (0, 0, 0), sides=sd, lift=.0014)
    for s in (-1, 1):
        o = onto(mhead, np.array([[s * .054, .031, -.095]]))[0]; button(T, o + np.array([0, 0, -.003]), [s * .16, .06, -1], .0305, (.006, .005, .006), (0, 0, 0), hi)
        satin(T, mhead, lambda u: ([s * (.013 + .019 * u), -.036 + .0075 * math.sin(math.pi * u) + .001, -.12], [s * (.013 + .019 * u), -.036 - .0075 * math.sin(math.pi * u) - .001, -.12]), 9 if hi else 5, .0013 if hi else .0022, DK, (0, 0, 0), 4 if hi else 3)
    xs = np.linspace(-.072, .072, 29 if hi else 13); rope(T, mhead, np.stack([xs, -.086 + xs * xs * 1.9, np.full(len(xs), -.115)], 1), .0023, DK, (0, 0, 0), 5 if hi else 3)
    for s in (-1, 1): rope(T, mhead, [[s * .066, -.088, -.09], [s * .073, -.076, -.085], [s * .076, -.066, -.08]], .0021, DK, (0, 0, 0), 5 if hi else 3)
    # body, in two halves that are sewn together at the waist
    W = lambda q: np.stack([q[:, 0], TO[1] + q[:, 1] * ca + q[:, 2] * sa, TO[2] - q[:, 1] * sa + q[:, 2] * ca], 1); Li = lambda q: np.stack([q[:, 0], (q[:, 1] - TO[1]) * ca - (q[:, 2] - TO[2]) * sa, (q[:, 1] - TO[1]) * sa + (q[:, 2] - TO[2]) * ca], 1)
    for f, bone, n, lo, hh in [(mchest, 1, 2100, [-.29, -.52, -.12], [.29, .02, .42]), (mbelly, 2, 1300, [-.24, -.82, -.10], [.24, -.32, .46])]:
        P, F = skin(f, lo, hh, int(n * K), .005); N = grad(f, P); q = Li(P); m = np.array([panel(*p) for p in q]); inner = at(lambda *_: 0., P) if False else (np.array([torso(*p) for p in q]) < -.006); furry = np.clip(m / .012, 0, 1); ln = .0024 + furry * (.006 + .0095 * np.clip(m / .05, 0, 1)); wa = np.exp(-((q[:, 1] + .07) / .014) ** 2); ln = ln * (1 - .55 * wa); seam = np.where(inner, 4, 0); k = .5 * np.exp(-np.abs(q[:, 1] + .07) / .045); fl = np.tile([0., -.9, .25], (len(P), 1)) + np.stack([q[:, 0] * 1.2, np.zeros(len(P)), np.zeros(len(P))], 1); fl /= np.linalg.norm(fl, axis=1, keepdims=True)
        if bone == 1: seam = np.where((np.hypot(q[:, 0], q[:, 2]) < .068) & (q[:, 1] > .18), 1, seam); seam = np.where((np.hypot(q[:, 1] - .155, q[:, 2] - .008) < .066) & (np.abs(q[:, 0]) > .15), np.where(q[:, 0] > 0, 2, 3), seam)
        T.add(P, N, F, ln, flow=fl, bones=np.stack([np.full(len(P), bone), np.full(len(P), 3 - bone), k], 1), seam=seam, pale=1 - np.clip(m / .003, 0, 1), ao=np.where(inner, .8, occ(mall, P, N)))
        for L, cl in line(P, F, np.where(inner, 1., m))[:1]:
            p, t = even(L, .025 if hi else .042, cl)
            for x, d in zip(p, t):
                y = Li(x[None])[0]
                if abs(y[1] + .07) < .014: continue
                s = np.cross(grad(f, x[None])[0], d); w = .5 * math.exp(-abs(y[1] + .07) / .045); stitch(T, f, x, unit(s + d * .25), .015, .0014 if hi else .0019, THR, (bone, 3 - bone, w), sides=sd, lift=.0026)
    g = nb.njit(lambda x, y, z: torso(*tl(x, y, z)), fastmath=True); n = 34 if hi else 18
    for i in range(n):
        w = i / n * 2 * math.pi; x = W(np.array([[math.cos(w) * .19, -.07, math.sin(w) * .16]])); x = onto(g, x)[0]; y = Li(x[None])[0]; x = W(np.array([[y[0], -.07, y[2]]]))[0]; e = 1 if i % 2 else -1; stitch(T, g, x, unit(np.array([0, ca, -sa]) + e * .45 * np.array([-math.sin(w), 0, math.cos(w)])), .034, .0019 if hi else .0025, THR, (1, 2, .5), seam=4, sides=sd, lift=.0065)
    tag(T, onto(g, W(np.array([[-.155, -.13, .06]])))[0], [-.95, -.2, .3], [0, 1, 0], (2, 2, 0))
    # arms
    if mine: hi, K, sd = True, .54, 4
    P, F = skin(marm, np.minimum(S0, H0) - [.12, .13, .24], np.maximum(S0, E0) + [.16, .12, .14], int(4300 * K), .0045); N = grad(marm, P); h = np.array([hl(*p) for p in P]); m = np.array([palm(*p) for p in h]); m = np.where(h[:, 0] < -.035, np.maximum(m, .02 + (-.035 - h[:, 0])), m); t1 = (P - E0) @ unit(U0 + F0); w1 = np.array([ss(-.055, .055, v) for v in t1]); w2 = np.array([ss(-.090, .052, v) for v in h[:, 0] * .55 + ((P - H0) @ F0) * .45]); onh = ((P - E0) @ F0) > .22
    bones = np.where(onh[:, None], np.stack([np.full(len(P), 4), np.full(len(P), 5), w2], 1), np.stack([np.full(len(P), 3), np.full(len(P), 4), w1], 1)); furry = np.clip(m / .012, 0, 1); far = np.clip(-h[:, 0] / .10, 0, 1); ln = .0022 + furry * (.0055 + .0095 * far); root = (P - S0) @ unit([-1, .15, 0]); seam = np.where(root > .052, 2, 0); fl = np.where((t1 > 0)[:, None], F0, U0) * .9; fl = np.where((h[:, 0] > -.03)[:, None], HX * .9, fl); A = [(P, N, F, ln, fl, bones, seam, 1 - np.clip(m / .003, 0, 1), occ(mall, P, N))]
    ST = []
    for L, cl in line(P, F, m)[:1]:
        p, t = even(L, .021 if hi else .034, cl)
        for x, d in zip(p, t): s = np.cross(grad(marm, x[None])[0], d); ST.append((x, unit(s + d * .25)))
    for s in (1, -1):
        X = np.array([s, 1, 1.]); o = 0 if s > 0 else 3
        for P, N, F, ln, fl, bn, sm, pl, ao in A: T.add(P * X, N * X, F if s > 0 else F[:, ::-1], ln, flow=fl * X, bones=bn + np.array([o, o, 0]), seam=np.where(sm > 0, 2 if s > 0 else 3, 0), pale=pl, ao=ao)
        T2 = Toy(mall)
        for x, d in ST: stitch(T2, marm, x, d, .0130, .00125 if hi else .0017, THR, (5, 5, 0), sides=sd, lift=.0026)
        for i in range(len(T2.p)): F2 = T2.i[i] - (sum(len(q) for q in T2.p[:i])); T.add(T2.p[i] * X, T2.n[i] * X, F2 if s > 0 else F2[:, ::-1], typ=THREAD, col=THR, bones=(5 + o, 5 + o, 0), ao=.9)
    return T
RIG = lambda: dict(neck=NECK.tolist(), S=S0.tolist(), E=E0.tolist(), H=H0.tolist(), hx=HX.tolist(), hy=HY.tolist(), hz=HZ.tolist(), torso=TO.tolist(), lean=LEAN.tolist())


def curve(P, n): P = np.asarray(P, float); t = np.linspace(0, len(P) - 1, n); i = np.clip(t.astype(int), 0, len(P) - 2); f = (t - i)[:, None]; g = lambda k: P[np.clip(i + k, 0, len(P) - 1)]; return .5 * (2 * g(0) + (g(1) - g(-1)) * f + (2 * g(-1) - 5 * g(0) + 4 * g(1) - g(2)) * f ** 2 + (3 * g(0) - g(-1) - 3 * g(1) + g(2)) * f ** 3)
def bear(hi, big=False):
    """bones: 0 head 1 body 2 right arm 3 left arm 4 right leg 5 left leg. seams: 1 neck 2 right arm 3 left arm 4 legs 5 a hole that is always open"""
    T = Toy(ball); K = .62 if hi else .24; sd = 4 if hi else 3; thr = (.62, .47, .12) if big else (.05, .032, .026); X3 = lambda s: np.array([s, 1, 1.]); r0 = (.0030 if hi else .0040) if big else (.0021 if hi else .0028)
    def put(P, N, F, s, ln, fl, bone, seam, pale, ao, col=None, own=None): T.add(P * X3(s), N * X3(s), F if s > 0 else F[:, ::-1], ln, flow=fl * X3(s), bones=(bone, bone, 0), seam=seam, pale=pale, ao=ao, col=col, own=own)
    def sew(f, L, step, bone, w=.022, col=None, across=True, keep=lambda x: True, r=None, lift=.004, mir=(1,)):
        p, t = even(L[0].copy(), step if hi else step * 1.7, L[1])
        for x, d in zip(p, t):
            if not keep(x): continue
            c = np.cross(grad(f, x[None])[0], d); q = unit(c + d * .3) if across else d
            for s in mir:
                U = Toy(ball); stitch(U, f, x, q, w, r or r0, col or thr, (bone, bone, 0), sides=sd, lift=lift); T.add(U.p[0] * X3(s), U.n[0] * X3(s), U.i[0] if s > 0 else U.i[0][:, ::-1], typ=THREAD, col=col or thr, bones=(bone + (1 if s < 0 else 0),) * 2 + (0,), ao=.9)
    # patches of other cloth, on the big one
    def quilt(P, zone):
        c, w = np.zeros((len(P), 3)), np.zeros(len(P))
        if big:
            for m, col, pl in zone:
                k = np.clip(-m / .006, 0, 1); c = c * (1 - k[:, None]) + np.array(col) * (np.where(((np.floor(P[:, 0] * 34) + np.floor(P[:, 1] * 34)) % 2 == 0)[:, None], .55, 1.) if pl else 1.) * k[:, None]; w = np.maximum(w, k)
        return c, w
    # head
    P, F = skin(bhead, [-.31, .82, -.42], [.31, 1.52, .30], int(4200 * K), .006); N = grad(bhead, P); q = P - BH; A = np.abs(q[:, 0]); m = np.array([bmask(*p) for p in q]); ear = np.clip((q[:, 1] - .15) / .02, 0, 1) * np.clip((A - .115) / .02, 0, 1); far = np.clip(m / .014, 0, 1); ln = .0045 + far * (.005 + .0085 * np.clip(m / .08, 0, 1)); ln = np.where(ear > .5, .0075, ln); inear = ear * np.clip((-.2 - N[:, 2]) / .3, 0, 1); ln = ln * (1 - .55 * inear); neck = (np.hypot(q[:, 0], q[:, 2] - .03) < .085) & (q[:, 1] < -.13); fl = np.stack([q[:, 0] * 2, q[:, 1] * .8 - .35, np.full(len(P), .6)], 1); fl /= np.linalg.norm(fl, axis=1, keepdims=True)
    ao = occ(ball, P, N, .13); brow = np.exp(-((q[:, 1] - .102 - (A - .09) * .52) / .016) ** 2) * (A > .03) * (A < .165) * (q[:, 2] < -.10); ao *= 1 - .62 * brow
    zh = [(np.maximum(-(q[:, 0] - .035 - .06 * q[:, 1]), .015 - q[:, 1] + .2 * q[:, 0]), (.055, .075, .085), 0)]; c, w = quilt(q, zh); put(P, N, F, 1, ln, fl, 0, np.where(neck, 1, 0), np.maximum(1 - np.clip(m / .004, 0, 1), inear * .9), ao, c, w * (1 - (1 - np.clip(m / .004, 0, 1))))
    if big: sew(bhead, line(P, F, zh[0][0])[0], .034, 0, .040, keep=lambda x: not (x[1] < 1.17 and x[2] < -.17))
    sew(bhead, line(P, F, np.where(q[:, 1] > -.02, q[:, 0], 1.))[0], .030, 0, .020, keep=lambda x: x[2] > -.17)
    L = line(P, F, m)[0]; sew(bhead, L, .030, 0, .017, keep=lambda x: x[1] > 1.0)
    e = [(-1, .050, (.35, .012, .012) if big else (.012, .009, .009), (.05, .035, .03))] + ([] if big else [(1, .041, (.30, .17, .035), (.02, .015, .015))])
    for s, r, col, tc in e: o = onto(bhead, BH + np.array([[s * .096, .042, -.16]]))[0]; button(T, o + np.array([0, 0, -.008]), [s * .22, .10, -1], r, col, (0, 0, 0), hi, thread=tc)
    if big:
        for d in (-1, 1):
            t = np.linspace(-1, 1, 15 if hi else 9); p = onto(bhead, np.stack([.096 + t * .050, .044 + d * t * .050, np.full(len(t), -.20)], 1) + BH)
            for _ in range(5): p[1:-1] = p[1:-1] * .5 + (p[:-2] + p[2:]) * .25
            n = grad(bhead, p, .012); q = np.maximum(-at(bhead, p), 0); p = p + n * (q + .0062 * np.where(np.abs(t) > .97, -1.2, np.where(np.abs(t) > .8, .5, 1.05 + (.95 * np.exp(-(t / .22) ** 2) if d > 0 else 0))))[:, None]; a, b, F2 = tube(p, .0066, 7 if hi else 4); T.add(a, b, F2, typ=THREAD, col=(.42, .02, .02), bones=(0, 0, 0), ao=.95)
    else: rope(T, bhead, curve(BH + np.array([[.10, .01, -.20], [.112, -.03, -.19], [.108, -.075, -.2]]), 7), .0016, (.02, .015, .015), (0, 0, 0), sd, 5)
    # the nose: a cushion of thread, a rounded triangle laid over the end of the snout
    MZ = BH + np.array([0, -.066, -.232]); on = lambda ax, el_: MZ + .082 * np.array([math.sin(ax) * math.cos(el_), math.sin(el_), -math.cos(ax) * math.cos(el_)])
    def nose(u): q = -math.cos(math.pi * (.015 + .97 * u)); t = .92 - .20 * q * q; return on(q * .86, t), on(q * .66, t - .06 - .80 * max(1 - abs(q) ** 2.2, 0.) ** .72)
    cushion(T, bhead, nose, 17 if hi else 9, .0030 if hi else .0044, (.020, .014, .014), (0, 0, 0), 9 if hi else 6, .0135)
    rope(T, bhead, BH + np.array([[0, y, -.32] for y in np.linspace(-.060, -.100, 4)]), .0036, (.012, .009, .009), (0, 0, 0), 5 if hi else 3, 1.9)
    xs = np.linspace(-.098, .098, 31 if hi else 15); mo = lambda x: -.100 + abs(x) * .30 - (.012 if abs(x) < .01 else 0) * 0
    if big:
        # a zip where the mouth was, and it does not quite close
        w = np.linspace(-1.38, 1.38, 60); zipper(T, bhead, np.stack([np.sin(w) * .125, -.176 + 1.0385 + .135 - .012 + .034 * np.abs(np.sin(w)) ** 1.6, BH[2] - .185 - np.cos(w) * .125], 1), hi, (0, 0, 0), lambda q: .0135 * math.exp(-((q - .40) / .17) ** 2))
    else:
        rope(T, bhead, BH + np.array([[x, mo(x), -.28 + abs(x) * .6] for x in xs]), .0034, (.012, .009, .009), (0, 0, 0), 5 if hi else 3, 1.9)
        for x in np.linspace(-.088, .088, 9 if hi else 6): o = onto(bhead, BH + np.array([[x, mo(x), -.28 + abs(x) * .6]]))[0]; stitch(T, bhead, o, unit([.12 * (1 if x > 0 else -1), 1, 0]), .026, r0, (.03, .02, .02), (0, 0, 0), sides=sd, lift=.007)
    # body
    P, F = skin(bbody, [-.32, .24, -.34], [.32, 1.04, .30], int(4000 * K), .0065); N = grad(bbody, P); q = P - BT; ln = .0135 - .004 * np.clip(-N[:, 2], 0, 1); hole = np.exp(-((q[:, 0] + .115) ** 2 / .0022 + ((q[:, 1] + .03) / .070) ** 2) ** 2) * (q[:, 2] < -.05); seam = np.where(hole > .5, 5, 0); seam = np.where((np.hypot(q[:, 0], q[:, 2]) < .082) & (q[:, 1] > .24), 1, seam)
    for s, k in ((1, 2), (-1, 3)): seam = np.where((np.hypot(q[:, 1] - .20, q[:, 2]) < .070) & (q[:, 0] * s > .12), k, seam); seam = np.where((np.hypot(q[:, 1] + .275, q[:, 2]) < .085) & (np.abs(q[:, 0] - s * .15) < .09) & (q[:, 1] < -.2), 4, seam)
    fl = np.tile([0., -.85, .2], (len(P), 1)); fl[:, 0] = np.sign(q[:, 0]) * .25; zb = [(np.maximum(-(q[:, 0] - .0), -(q[:, 1] - .02 - .3 * q[:, 0])), (.075, .035, .085), 0), (np.maximum(np.abs(q[:, 0] - .085) - .085, np.abs(q[:, 1] + .13) - .080), (.24, .17, .085), 1)]; c, w = quilt(q, zb); ln = np.where((zb[1][0] < 0) & big, .0025, ln); pal = 1 - np.clip(np.array([e2(x, y, 0, -.06, .155, .175) for x, y in q[:, :2]]) / .05 + 1, 0, 1); pal = np.where(q[:, 2] < 0, pal * .55, 0)
    put(P, N, F, 1, ln, fl, 1, seam, pal, occ(ball, P, N, .15), c, w)
    sew(bbody, line(P, F, np.where((q[:, 2] < 0) & (q[:, 1] < .2), q[:, 0], 1.))[0], .034, 1, .026, keep=lambda x: x[2] < -.1); sew(bbody, line(P, F, np.where((q[:, 2] > 0) & (q[:, 1] < .22), q[:, 0], 1.))[0], .045, 1, .026, keep=lambda x: x[2] > .08)
    if big:
        for z in zb: sew(bbody, line(P, F, z[0])[0], .036, 1, .044, keep=lambda x: x[2] < .12)
    # the hole, half sewn, with its thread hanging out
    for i, y in enumerate(np.linspace(-.080, .020, 6)):
        o = onto(bbody, BT + np.array([[-.115, y, -.25]]))[0]
        if i in (0, 1, 4, 5): stitch(T, bbody, o, unit([1, .25 * (-1) ** i, 0]), .062, r0 * 1.1, thr, (1, 1, 0), sides=sd, lift=.013)
    o = onto(bbody, BT + np.array([[-.115, -.045, -.25]]))[0]; a, b, F2 = tube(curve([o + [.01, .01, 0], o + [.012, -.01, -.022], o + [-.006, -.050, -.020], o + [.006, -.095, -.012], o + [-.004, -.13, -.016]], 13 if hi else 7), r0 * .9, sd); T.add(a, b, F2, typ=THREAD, col=thr, bones=(1, 1, 0), ao=.95)
    tag(T, onto(bbody, BT + np.array([[.25, -.16, .06]]))[0], [.9, -.3, .3], [0, 1, 0], (1, 1, 0), .042, .070)
    # limbs, one of each, mirrored
    for f, B, k, lo, hh, pad, pz in [(barm, BA, 2, [.18, .30, -.20], [.42, .98, .14], (0., -.425, .052, .058), -.09), (bleg, BL, 4, [0., -.02, -.25], [.30, .50, .15], (0., -.290, .064, .066), -.17)]:
        P, F = skin(f, lo, hh, int(2100 * K), .006); N = grad(f, P); q = P - B; m = np.where(q[:, 2] < pz, np.array([e2(x, y, *pad) for x, y in q[:, :2]]), .05); fur = np.clip(m / .012, 0, 1); ln = .0022 + fur * (.005 + .0065 * np.clip(m / .05, 0, 1)); fl = np.tile([0., -.9, 0.], (len(P), 1)); seam = np.where(q[:, 0] < -.052, 1, 0) if k == 2 else np.where((q[:, 1] > .035) | ((q[:, 0] < -.06) & (q[:, 1] > -.12)), 1, 0); ao = occ(ball, P, N, .13); c, w = quilt(q, [(np.maximum(q[:, 1] + .19, -(q[:, 1] + .36)), (.05, .055, .07), 0)] if k == 2 else [])
        for s in (1, -1): put(P, N, F, s, ln, fl, k + (0 if s > 0 else 1), np.where(seam > 0, (2 if s > 0 else 3) if k == 2 else 4, 0), 1 - np.clip(m / .004, 0, 1), ao, c, w)
        sew(f, line(P, F, m)[0], .030, k, .018, mir=(1, -1), r=r0 * .85)
        if big and k == 2: sew(f, line(P, F, q[:, 1] + .19)[0], .036, k, .040, mir=(1, -1))
        if k == 2:
            for x in np.linspace(-.052, .052, 4):
                o = np.array([.30 + .004 + x, .84 - .480 + abs(x) * .25, -.105]); C = curve([o + [0, .03, .02], o + [x * .1, -.008, -.014], o + [x * .22, -.046, -.024], o + [x * .3, -.082, -.012]], 8 if hi else 5); a, b, F2 = tube(C, np.linspace(1, .10, len(C)) ** .8 * .0085, 7 if hi else 5)
                for s in (1, -1): T.add(a * X3(s), b * X3(s), F2 if s > 0 else F2[:, ::-1], typ=METAL, col=(.40, .39, .37), bones=(2 if s > 0 else 3,) * 2 + (0,), ao=.95)
    if big:
        # the crown was hammered out of a pan
        n = 40 if hi else 24; P2, N2, F2 = [], [], []; w = np.arange(n) / n * 2 * math.pi; c0 = BH + np.array([0, .205, .012]); R = .150
        for side in (1, -1):
            b0 = sum(len(p) for p in P2)
            for i in range(n):
                z = i / n * 8 % 1; pk = 1 - abs(z * 2 - 1); d = np.array([math.cos(w[i]), 0, math.sin(w[i])]); k = 1 + .03 * math.sin(w[i] * 3 + 1); rows = np.array([c0 + d * R * k * (1 + g * .10) + [0, y, 0] for g, y in ((0, 0), (.2, .016), (.25, .055), (1, .070 + .075 * pk ** 1.1))]) - d * (0 if side > 0 else .005); P2.append(rows); N2.append(np.tile(d * side, (4, 1)))
            for i in range(n):
                j = (i + 1) % n
                for h in range(3): A, B = b0 + i * 4 + h, b0 + j * 4 + h; t = [[A, A + 1, B], [A + 1, B + 1, B]]; F2 += t if side > 0 else [q2[::-1] for q2 in t]
        T.add(np.concatenate(P2), np.concatenate(N2), np.array(F2), typ=METAL, col=(.62, .40, .11), bones=(0, 0, 0), ao=.95)
        for i in range(8): z = (i + .5) / 8 * 2 * math.pi; d = np.array([math.cos(z), 0, math.sin(z)]); a, b, F3 = lathe([(0, .7), (.45, .6), (.85, .3), (1, 0)], 8, c0 + d * R * 1.02 + [0, .036, 0], d, .013); T.add(a, b, F3, typ=GLOSS if i % 2 else METAL, col=[(.35, .02, .03), (.6, .42, .12)][i % 2 == 0], bones=(0, 0, 0), ao=.95)
    return T
def boss(hi): return bear(hi, True)

def moth(hi):
    """bones: 0 body 1 right wings 2 left wings"""
    T = Toy(mothb); P, F = skin(mothb, [-.10, -.09, -.23], [.10, .11, .27], 900 if hi else 380, .004); N = grad(mothb, P); z = P[:, 2]; front = np.clip((.045 - z) / .03, 0, 1); ln = .004 + .012 * front * np.clip((z + .15) / .04, .25, 1); band = .5 + .5 * np.sin(z * 150.); c = np.outer(front, (.34, .26, .16)) + np.outer((1 - front) * (.45 + .55 * band), (.30, .19, .10)); c = np.where((z < -.10)[:, None], np.array([.40, .33, .23]), c); fl = np.tile([0., .1, .85], (len(P), 1)); T.add(P, N, F, ln, flow=fl, col=c, own=1., bones=(0, 0, 0))
    for s in (1, -1): o = onto(mothb, np.array([[s * .040, .014, -.140]]))[0]; a, b, f = lathe([(0, 1.), (.4, .92), (.75, .66), (1, .1), (.9, -.2)], 12 if hi else 8, o - np.array([s, .2, -.6]) * .004, [s * .8, .25, -.6], .0175); T.add(a, b, f, typ=GLOSS, col=(.05, .012, .012), bones=(0, 0, 0), ao=.9)
    for s in (1, -1):
        C = curve([[s * .014, .034, -.135], [s * .030, .075, -.165], [s * .070, .110, -.185], [s * .120, .125, -.190]], 9 if hi else 6); a, b, f = tube(C, np.linspace(.0030, .0012, len(C)), 3); T.add(a, b, f, typ=THREAD, col=(.20, .13, .07), bones=(0, 0, 0), ao=.9); t = np.gradient(C, axis=0)
        if hi:
            for i in range(1, len(C)):
                for e in (1, -1): d = unit(np.cross(t[i], [0, 0, 1])) * e; g = .020 * (1 - .5 * i / len(C)); a, b, f = tube(np.array([C[i], C[i] + d * g * .6 + unit(t[i]) * g * .3, C[i] + d * g + unit(t[i]) * g * .8]), [.0011, .0009, .0005], 3); T.add(a, b, f, typ=THREAD, col=(.28, .19, .11), bones=(0, 0, 0), ao=.9)
    # wings: dust, bands and an eye that is not an eye
    W = [(np.array([[0, -.045], [.10, -.150], [.24, -.215], [.345, -.200], [.375, -.130], [.330, -.040], [.230, .015], [.10, .030], [0, .015]]), .004), (np.array([[0, .000], [.11, -.015], [.215, .010], [.245, .085], [.205, .165], [.130, .190], [.060, .150], [.015, .070]]), -.004)]
    for ol, y0 in W:
        nr, ns = (6, 26) if hi else (4, 18); m = ol.mean(0); r = np.r_[ol, ol[:1]]; d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(r, axis=0), axis=1))]; t = np.linspace(0, d[-1], ns + 1)[:-1]; rim = np.stack([np.interp(t, d, r[:, k]) for k in range(2)], 1); rim = (rim * 2 + np.roll(rim, 1, 0) + np.roll(rim, -1, 0)) / 4; Q = [m]
        for i in range(1, nr + 1): Q += list(m + (rim - m) * (i / nr) ** .85)
        Q = np.array(Q); e = np.r_[0, np.repeat((np.arange(1, nr + 1) / nr) ** .85, ns)]; F2 = [[0, 1 + i, 1 + (i + 1) % ns] for i in range(ns)]
        for i in range(nr - 1):
            for k in range(ns): A, B = 1 + i * ns + k, 1 + i * ns + (k + 1) % ns; F2 += [[A, A + ns, B], [B, A + ns, B + ns]]
        x, zz = Q[:, 0], Q[:, 1]
        y = y0 + .018 * np.sin(np.clip(x / .35, 0, 1) * 2.6) + .004 * np.sin(x * 60 + zz * 25); P3 = np.stack([x + .02, y + .012, zz], 1); a, b2_, _ = P3[1] - P3[0], P3[2] - P3[0], 0; up = np.stack([-np.gradient(y) * 0 - .12 * np.cos(np.clip(x / .35, 0, 1) * 2.6), np.ones(len(x)), .1 * np.cos(x * 60 + zz * 25)], 1); up /= np.linalg.norm(up, axis=1, keepdims=True); F2 = np.array(F2); fn = np.cross(P3[F2[0, 1]] - P3[F2[0, 0]], P3[F2[0, 2]] - P3[F2[0, 0]]); F2 = F2 if fn[1] > 0 else F2[:, ::-1]
        for s, bn in ((1, 1), (-1, 2)):
            X = np.array([s, 1, 1.])
            for sg in (1, -1): f = F2 if sg * s > 0 else F2[:, ::-1]; T.add(P3 * X + np.array([0, sg * .0012, 0]), up * X * sg, f, typ=6, col=np.zeros((len(P3), 3)) + (1. if sg > 0 else .6), bones=(bn, bn, 0), ao=.92)
    return T

if __name__ == '__main__':
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    for k in sys.argv[2:] or ['monkey']:
        t0 = time.time(); d = {'rig': RIG()} if k == 'monkey' else {}
        for q in ('hi', 'lo') + (('own',) if k == 'monkey' else ()): T = globals()[k](q == 'hi', *([True] if q == 'own' else [])); d[q] = T.out(1.3 if k == 'monkey' else 1.65); print(k, q, d[q]['v'], 'points', d[q]['a'], 'soft', d[q]['b'], 'hard triangles', round(time.time() - t0, 1), 's', flush=True)
        json.dump(d, open(f'{out}/{k}.json', 'w'), separators=(',', ':')); print(os.path.getsize(f'{out}/{k}.json') // 1024, 'KB')
