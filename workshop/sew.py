"""Fur, cotton, yarn, buttons and blades, made here and photographed by Blender's Cycles. Used by title.py and icons.py."""
import sys, math, time, numpy as np, bpy
from fontTools.ttLib import TTFont
from fontTools.varLib import instancer
from fontTools.pens.recordingPen import DecomposingRecordingPen
from scipy import ndimage as nd, sparse as sp
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from skimage import measure
from PIL import Image, ImageDraw
RES = 170; h = 1 / RES; T0 = time.time(); R = np.random.default_rng(5)
say = lambda *a: print(f'{time.time() - T0:6.1f}', *a, flush=True)
sm = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
def font(path):
    global GS, CM, UPM; f = instancer.instantiateVariableFont(TTFont(path), {'wght': 900}); GS = f.getGlyphSet(); CM = f.getBestCmap(); UPM = f['head'].unitsPerEm

def outline(ch):
    pen = DecomposingRecordingPen(GS); g = GS[CM[ord(ch)]]; g.draw(pen); loops = []; cur = []
    for op, a in pen.value:
        if op == 'moveTo': cur = [a[0]]
        elif op == 'lineTo': cur.append(a[0])
        elif op == 'qCurveTo':
            off, end = a[:-1], a[-1]; p0 = cur[-1]
            for i, c in enumerate(off):
                p2 = end if i == len(off) - 1 else ((c[0] + off[i + 1][0]) / 2, (c[1] + off[i + 1][1]) / 2)
                for t in np.linspace(0, 1, 9)[1:]: cur.append(((1 - t) ** 2 * p0[0] + 2 * t * (1 - t) * c[0] + t * t * p2[0], (1 - t) ** 2 * p0[1] + 2 * t * (1 - t) * c[1] + t * t * p2[1]))
                p0 = p2
        elif op == 'curveTo':
            p0, (b, c, d) = cur[-1], a
            for t in np.linspace(0, 1, 13)[1:]: cur.append(tuple((1 - t) ** 3 * p0[k] + 3 * t * (1 - t) ** 2 * b[k] + 3 * t * t * (1 - t) * c[k] + t ** 3 * d[k] for k in (0, 1)))
        else: loops.append(np.array(cur, float) / UPM)
    return loops, g.width / UPM

def cloud(shape, s, seed): a = nd.gaussian_filter(np.random.default_rng(seed).normal(size=shape), s * RES, mode='wrap'); return a / a.std()
class Letter: pass
def letter(ch, seed):
    L = Letter(); L.ch = ch; loops, L.adv = outline(ch); P = np.concatenate(loops); m = .13; L.o = P.min(0) - m; W, H = np.ceil((P.max(0) + m - L.o) * RES).astype(int); K = 4; w = np.zeros((H * K, W * K), int)
    for q in loops:
        im = Image.new('1', (W * K, H * K)); ImageDraw.Draw(im).polygon([tuple(p) for p in (q - L.o) * RES * K], fill=1); x, y = q.T; w += np.asarray(im).astype(int) * (1 if (x * np.roll(y, -1) - y * np.roll(x, -1)).sum() > 0 else -1)
    M = (w != 0).astype(float).reshape(H, K, W, K).mean((1, 3)); M = nd.gaussian_filter(M, .010 * RES) > .47; L.dot = None
    if ch == 'i': lab, n = nd.label(M); k = max(range(1, n + 1), key=lambda i: np.nonzero(lab == i)[0].mean()); c = np.array(nd.center_of_mass(lab == k)); L.dot = c[::-1] * h; M = M & (lab != k)
    # pump it up: the height of a stuffed bag is the root of what a stretched skin would do
    n = M.sum(); idx = np.full(M.shape, -1); idx[M] = np.arange(n); y, x = np.nonzero(M); r, c = [np.arange(n)], [np.arange(n)]; d = [np.full(n, 4.)]
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)): j = idx[y + dy, x + dx]; k = j >= 0; r.append(np.nonzero(k)[0]); c.append(j[k]); d.append(np.full(k.sum(), -1.))
    u = np.zeros(M.shape); u[M] = spsolve(sp.csc_matrix((np.concatenate(d), (np.concatenate(r), np.concatenate(c))), (n, n)), np.full(n, h * h))
    din, ii = nd.distance_transform_edt(M, return_indices=True); dout = nd.distance_transform_edt(~M) * h; din = din * h; L.loops = []; arc = np.zeros(M.shape)
    for q in measure.find_contours(nd.gaussian_filter(M.astype(float), .8), .5): L.loops.append(q[:, ::-1] * h)
    Q = np.concatenate(L.loops); A = np.concatenate([np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))] + 7 * i for i, q in enumerate(L.loops)]); yy, xx = np.mgrid[0:H, 0:W] * h; arc = A[cKDTree(Q).query(np.c_[xx.ravel(), yy.ravel()])[1]].reshape(H, W)
    puck = np.sin(arc * 2 * np.pi / .058 + 2.2 * cloud(M.shape, .05, seed + 1)) * np.exp(-((din - .022) / .022) ** 2); U = 2 * u * 1.25 * (1 + .10 * cloud(M.shape, .035, seed) + .09 * cloud(M.shape, .012, seed + 2) * sm(.06, .0, din)) * (1 + .20 * puck); U = np.where(M, np.maximum(U, 1e-6), -dout * .16)
    L.U, L.M, L.din, L.shape, L.seed = nd.gaussian_filter(U, .6), M, din, (H, W), seed; L.cut = []; return L

def solid(L):
    H, W = L.shape; Z = .15; nz = int(2 * Z * RES); z = (np.arange(nz) - nz / 2 + .5) * h; G = L.U[..., None] - z ** 2; hole = np.zeros(L.shape)
    yy, xx = np.mgrid[0:H, 0:W] * h
    for (a, b, w) in L.cut:
        a, b = np.array(a), np.array(b); d = b - a; l = np.hypot(*d); d = d / l; t = ((xx - a[0]) * d[0] + (yy - a[1]) * d[1]) / l; s = (xx - a[0]) * -d[1] + (yy - a[1]) * d[0]; s = s + .012 * np.sin(t * 17 + L.seed) + .006 * np.sin(t * 41); q = np.abs(s) - w * np.clip(np.sin(np.pi * np.clip(t, 0, 1)), 0, 1) ** .7; q = np.where((t < 0) | (t > 1), np.maximum(q, np.maximum(-t, t - 1) * l), q); hole = np.maximum(hole, sm(.012, -.004, q)); fl = np.sqrt(np.maximum(L.U, 0)) * .30; G = np.minimum(G, .16 * np.maximum(q[..., None], fl[..., None] - z))
    if getattr(L, 'slab', None):
        c, n, r = L.slab; p = np.stack(np.broadcast_arrays(xx[..., None] - c[0], yy[..., None] - c[1], z - c[2]), -1); s = np.abs(p @ n); rad = np.linalg.norm(p, axis=-1); q = np.maximum(s - .022, rad - r); G = np.minimum(G, .16 * q); L.near = q
    v, fc, nn, _ = measure.marching_cubes(G.astype(np.float32), 0, spacing=(h, h, h)); L.v = np.c_[v[:, 1], v[:, 0], v[:, 2] + z[0]]; L.f = fc[:, ::-1]; L.n = -unit(np.c_[nn[:, 1], nn[:, 0], nn[:, 2]]); L.hole = hole
    if np.einsum('ij,ij->i', L.n, L.v - L.v.mean(0)).mean() < 0: L.n = -L.n
    L.dent = nd.gaussian_filter(L.U, .03 * RES) - L.U

at2 = lambda A, x, y: nd.map_coordinates(A, [y * RES, x * RES], order=1, mode='nearest')
# ---------------------------------------------------------------- everything that is a hair: fur, cotton, thread
class Hair:
    def __init__(s): s.P, s.r, s.c, s.k = [], [], [], []
    def add(s, P, r, c): n, k, _ = P.shape; s.P.append(P.reshape(-1, 3).astype(np.float32)); s.r.append(np.broadcast_to(r, (n, k)).reshape(-1).astype(np.float32)); s.c.append(np.broadcast_to(c, (n, 3)).astype(np.float32)); s.k.append(np.full(n, k))
    def build(s, name, mat):
        cu = bpy.data.hair_curves.new(name); k = np.concatenate(s.k); cu.add_curves(k.tolist()); P = np.concatenate(s.P); cu.points.foreach_set('position', P.ravel()); r = cu.attributes.get('radius') or cu.attributes.new('radius', 'FLOAT', 'POINT'); r.data.foreach_set('value', np.concatenate(s.r)); c = cu.attributes.new('col', 'FLOAT_COLOR', 'CURVE'); C = np.concatenate(s.c); c.data.foreach_set('color', np.c_[C, np.ones(len(C), np.float32)].ravel()); cu.materials.append(mat); o = bpy.data.objects.new(name, cu); bpy.context.scene.collection.objects.link(o); say(name, len(k), 'strands', len(P), 'points'); return o
fur, wool, yarn = Hair(), Hair(), Hair()
lin = lambda *c: np.where((q := np.array(c, float) / 255) <= .04045, q / 12.92, ((q + .055) / 1.055) ** 2.4)

def coat(L, n, M4):
    a, b, c = (L.v[L.f[:, i]] for i in range(3)); ar = np.linalg.norm(np.cross(b - a, c - a), axis=1); ar *= (L.n[L.f[:, 0]][:, 2] > -.45); i = R.choice(len(ar), n, p=ar / ar.sum()); u, v = R.random((2, n)); k = u + v > 1; u[k], v[k] = 1 - u[k], 1 - v[k]; w = np.c_[1 - u - v, u, v]
    p = (np.stack([a[i], b[i], c[i]], 1) * w[..., None]).sum(1); nr = unit((np.stack([L.n[L.f[i, j]] for j in range(3)], 1) * w[..., None]).sum(1)); x, y = p[:, 0], p[:, 1]; keep = at2(L.hole, x, y) * (p[:, 2] > 0) < .35
    if getattr(L, 'slab', None): cc, nn, rr = L.slab; q = p - cc; keep &= ~((np.abs(q @ nn) < .024) & (np.linalg.norm(q, axis=1) < rr + .004))
    p, nr, x, y = p[keep], nr[keep], x[keep], y[keep]; n = len(p); worn = at2(cloud(L.shape, .06, L.seed + 9), x, y); fl1, fl2 = at2(cloud(L.shape, .05, L.seed + 11), x, y), at2(cloud(L.shape, .05, L.seed + 12), x, y)
    ln = .030 * R.uniform(.65, 1.2, n) * (1 - .30 * sm(.4, 1.8, worn)) * (1 - .55 * at2(nd.gaussian_filter(L.hole, .012 * RES), x, y))
    if len(L.st): ln *= 1 - .72 * np.exp(-(cKDTree(L.st).query(p)[0] / .011) ** 2)
    comb = np.c_[.25 + .55 * fl1, -.75 + .45 * fl2, np.zeros(n)]; comb -= nr * (comb * nr).sum(1, keepdims=True); d = unit(nr + .55 * comb + R.normal(size=(n, 3)) * .20)
    q = R.choice(n, max(1, n // 26), replace=False); _, j = cKDTree(p[q]).query(p); j = q[j]; tip = p[j] + d[j] * ln[j, None]; S = 5; t = np.linspace(0, 1, S)[None, :, None]; bend = unit(R.normal(size=(n, 3)))
    P = p[:, None] - nr[:, None] * .004 + (d * ln[:, None])[:, None] * t + (comb * ln[:, None] * .45)[:, None] * t ** 2 + (bend * ln[:, None] * .16)[:, None] * np.sin(t * 3.0); P += (tip[:, None] - (p + d * ln[:, None])[:, None]) * t ** 1.6 * .34
    red, pale, dirt = lin(168, 22, 26), lin(188, 84, 72), lin(62, 22, 18); col = red + (pale - red) * (.65 * sm(.5, 2., worn) + .10 * R.random(n))[:, None]; low = sm(.15, -.75, nr[:, 1]) * .35 + sm(.8, 2.4, at2(cloud(L.shape, .045, L.seed + 21), x, y)) * .6; col = col + (dirt - col) * np.clip(low, 0, .75)[:, None]; col = col * R.uniform(.72, 1.22, (n, 1)); fur.add(place(P, M4), .00105 * (1 - .75 * t[..., 0] ** 2) + 0, col)

def place(P, M): return P @ M[:3, :3].T + M[:3, 3]
def thread(path, r, col, M=None, ply=3, turns=95., fuzz=0):
    """a twisted yarn along a path of points"""
    path = np.asarray(path, float); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]; n = max(8, int(l[-1] / (r * .55))); s = np.linspace(0, l[-1], n); p = np.stack([np.interp(s, l, path[:, k]) for k in range(3)], 1)
    if len(path) > 4: p = nd.gaussian_filter1d(p, 1.5, axis=0, mode='nearest')
    d = unit(np.gradient(p, axis=0)); a = unit(np.cross(d, [.31, .2, .93])); b = np.cross(d, a)
    for k in range(ply): w = s * turns + k * 2 * np.pi / ply; q = p + (a * np.cos(w)[:, None] + b * np.sin(w)[:, None]) * r * .52; yarn.add((q if M is None else place(q, M))[None], r * .60, col * R.uniform(.85, 1.08))
    m = int(l[-1] * (fuzz or 260)); i = R.integers(n, size=m); e = unit(R.normal(size=(m, 3))) * r; Q = p[i][:, None] + e[:, None] * np.linspace(.6, 2.6, 4)[None, :, None] * R.uniform(.5, 1, (m, 1, 1)) + (d[i] * r * 1.6)[:, None] * np.linspace(0, 1, 4)[None, :, None] ** 2; yarn.add(Q if M is None else place(Q, M), .00055, col)

def cotton(seeds, n, length=.16, M=None):
    """curly fibres that stay near their lumps"""
    s = R.choice(len(seeds), n, p=seeds[:, 3] ** 2 / (seeds[:, 3] ** 2).sum()); C, rr = seeds[s, :3], seeds[s, 3:4]; g = R.normal(size=(n, 3)); p = C + g * rr * .42; d = unit(R.normal(size=(n, 3))); ax = unit(R.normal(size=(n, 3))); S = 18; L = length * R.uniform(.4, 1.4, n) / S; k = R.uniform(.12, .62, n); out = [p.copy()]
    for _ in range(S - 1):
        c, si = np.cos(k)[:, None], np.sin(k)[:, None]; d = d * c + np.cross(ax, d) * si + ax * (ax * d).sum(1, keepdims=True) * (1 - c); ax = unit(ax + R.normal(size=(n, 3)) * .18); q = C - p; r = np.linalg.norm(q, axis=1, keepdims=True); d = unit(d + q / np.maximum(r, 1e-6) * np.clip(r / rr - .85, 0, 1.4) * .22); p = p + d * L[:, None]; out.append(p.copy())
    P = np.stack(out, 1); wool.add(P if M is None else place(P, M), .00062, lin(246, 240, 226) * R.uniform(.9, 1., (n, 1)))

# ---------------------------------------------------------------- plain meshes
def put(name, v, f, mat, smooth=True):
    m = bpy.data.meshes.new(name); m.from_pydata(v.tolist() if len(v) < 5e4 else [], [], f.tolist() if len(v) < 5e4 else [])
    if len(v) >= 5e4:
        m.vertices.add(len(v)); m.vertices.foreach_set('co', v.astype(np.float32).ravel()); m.loops.add(f.size); m.loops.foreach_set('vertex_index', f.astype(np.int32).ravel()); m.polygons.add(len(f)); m.polygons.foreach_set('loop_start', np.arange(0, f.size, f.shape[1], dtype=np.int32)); m.update(calc_edges=True)
    m.polygons.foreach_set('use_smooth', np.full(len(m.polygons), smooth)); m.materials.append(mat); m.validate(); o = bpy.data.objects.new(name, m); bpy.context.scene.collection.objects.link(o); return o
def nodes(name):
    m = bpy.data.materials.new(name); m.use_nodes = True; t = m.node_tree; t.nodes.clear(); out = t.nodes.new('ShaderNodeOutputMaterial'); return m, t, out
def plain(name, col, rough=.5, metal=0., coat=0.):
    m, t, out = nodes(name); b = t.nodes.new('ShaderNodeBsdfPrincipled'); b.inputs['Base Color'].default_value = (*col, 1); b.inputs['Roughness'].default_value = rough; b.inputs['Metallic'].default_value = metal; b.inputs['Coat Weight'].default_value = coat; b.inputs['Coat Roughness'].default_value = .12; t.links.new(b.outputs[0], out.inputs[0]); return m
def hairy(name, rough, radial, coat):
    m, t, out = nodes(name); b = t.nodes.new('ShaderNodeBsdfHairPrincipled'); b.model = 'CHIANG'; b.parametrization = 'COLOR'; a = t.nodes.new('ShaderNodeAttribute'); a.attribute_name = 'col'; t.links.new(a.outputs['Color'], b.inputs['Color'])
    for k, v in (('Roughness', rough), ('Radial Roughness', radial), ('Coat', coat), ('IOR', 1.5)): b.inputs[k].default_value = v
    t.links.new(b.outputs[0], out.inputs[0]); return m
def steel():
    m, t, out = nodes('steel'); N = t.nodes.new; b = N('ShaderNodeBsdfPrincipled'); tc = N('ShaderNodeTexCoord'); ln = N('ShaderNodeVectorMath'); ln.operation = 'LENGTH'; t.links.new(tc.outputs['Object'], ln.inputs[0]); g = N('ShaderNodeTexNoise'); g.noise_dimensions = '1D'; g.inputs['Scale'].default_value = 190; g.inputs['Detail'].default_value = 4; t.links.new(ln.outputs['Value'], g.inputs['W']); r = N('ShaderNodeTexNoise'); r.inputs['Scale'].default_value = 9; r.inputs['Detail'].default_value = 8; r.inputs['Roughness'].default_value = .62; t.links.new(tc.outputs['Object'], r.inputs['Vector']); ra = N('ShaderNodeValToRGB'); ra.color_ramp.elements[0].position = .56; ra.color_ramp.elements[1].position = .66; t.links.new(r.outputs['Fac'], ra.inputs[0])
    st = N('ShaderNodeMix'); st.data_type = 'RGBA'; st.inputs[6].default_value = (.34, .325, .31, 1); st.inputs[7].default_value = (.74, .72, .70, 1); t.links.new(g.outputs['Fac'], st.inputs[0]); mx = N('ShaderNodeMix'); mx.data_type = 'RGBA'; mx.inputs[7].default_value = (.085, .026, .010, 1); t.links.new(ra.outputs[0], mx.inputs[0]); t.links.new(st.outputs[2], mx.inputs[6]); t.links.new(mx.outputs[2], b.inputs['Base Color'])
    iv = N('ShaderNodeMapRange'); iv.inputs['To Min'].default_value = 1; iv.inputs['To Max'].default_value = 0; t.links.new(ra.outputs[0], iv.inputs[0]); t.links.new(iv.outputs[0], b.inputs['Metallic']); ro = N('ShaderNodeMapRange'); ro.inputs['To Min'].default_value = .27; ro.inputs['To Max'].default_value = 1.; sp_ = N('ShaderNodeMapRange'); sp_.inputs['To Min'].default_value = .5; sp_.inputs['To Max'].default_value = .02; t.links.new(ra.outputs[0], sp_.inputs[0]); t.links.new(sp_.outputs[0], b.inputs['Specular IOR Level']); t.links.new(ra.outputs[0], ro.inputs[0]); t.links.new(ro.outputs[0], b.inputs['Roughness']); b.inputs['Anisotropic'].default_value = .82; tg = N('ShaderNodeTangent'); tg.direction_type = 'RADIAL'; tg.axis = 'Z'; t.links.new(tg.outputs[0], b.inputs['Tangent']); bp = N('ShaderNodeBump'); bp.inputs['Strength'].default_value = .10; bp.inputs['Distance'].default_value = .004; t.links.new(g.outputs['Fac'], bp.inputs['Height']); t.links.new(bp.outputs[0], b.inputs['Normal']); t.links.new(b.outputs[0], out.inputs[0]); return m
def blade(rad, mat):
    prof = [[0, 1], [.15, .981], [.30, .962], [.56, .915], [.74, .872], [.86, .868], [.96, .92]]; N = 30; an = np.array([(i + a) * 2 * np.pi / N for i in range(N) for a, _ in prof]); ro = np.array([r for i in range(N) for _, r in prof]); n = len(an); rows = []
    for s in (1, -1): rows.append([np.c_[np.cos(an) * np.maximum(ro * k, .11) if k else np.cos(an) * .11, np.sin(an) * np.maximum(ro * k, .11) if k else np.sin(an) * .11, np.full(n, s * t)] for k, t in ((1, .006), (.985, .011), (.8, .011), (.5, .011), (0, .011))])
    v = np.concatenate([np.concatenate(r) for r in rows]) * [rad, rad, 1]; F = []; j = (np.arange(n) + 1) % n; i = np.arange(n); m = 5 * n
    for s in (0, 1):
        for k in range(4): a, b = s * m + k * n, s * m + (k + 1) * n; q = np.c_[a + i, a + j, b + j, b + i]; F.append(q if s else q[:, ::-1])
    F.append(np.c_[i, j, m + j, m + i]); F.append(np.c_[4 * n + i, 4 * n + j, m + 4 * n + j, m + 4 * n + i][:, ::-1]); o = put('blade', v, np.concatenate(F), mat, False); return o
def button(r, th, mat, holes=4):
    n = 150; q = np.linspace(-1.25, 1.25, n); X, Y = np.meshgrid(q, q); z = np.linspace(-.5, .5, 56); rr = np.hypot(X, Y); top = .13 + .14 * np.exp(-((rr - .84) / .10) ** 2) + .02 * sm(.6, .75, rr); a = np.stack(np.broadcast_arrays((1 - rr)[..., None], top[..., None] - z, z + .20), -1); G = -np.log(np.exp(-a * 26).sum(-1)) / 26
    for k in range(holes): t = (k + .5) * 2 * np.pi / holes; G = np.minimum(G, (np.hypot(X - np.cos(t) * .30, Y - np.sin(t) * .30) - .125)[..., None])
    v, fc, *_ = measure.marching_cubes(G, 0); v = np.c_[v[:, 1] / (n - 1) * 2.5 - 1.25, v[:, 0] / (n - 1) * 2.5 - 1.25, (v[:, 2] / 55 - .5)] * [r, r, th]; return put('button', v, fc, mat)

# ---------------------------------------------------------------- light, camera
S = bpy.context.scene; [bpy.data.objects.remove(o, do_unlink=True) for o in list(S.objects)]
from mathutils import Matrix, Euler, Vector
def lamp(p, to, size, col, e): l = bpy.data.lights.new('l', 'AREA'); l.shape = 'DISK'; l.size = size; l.color = col; l.energy = e; o = bpy.data.objects.new('l', l); o.matrix_world = Matrix.Translation(p) @ (Vector(to) - Vector(p)).to_track_quat('-Z', 'Y').to_matrix().to_4x4(); S.collection.objects.link(o)
def shoot(out, at, w, h_, ppe, spp, exposure=.35, D=11.):
    W = bpy.data.worlds.new('w'); S.world = W; W.use_nodes = True; W.node_tree.nodes['Background'].inputs[0].default_value = (.022, .016, .013, 1)
    cam = bpy.data.cameras.new('c'); co = bpy.data.objects.new('c', cam); S.collection.objects.link(co); S.camera = co; cam.lens = 100; co.location = (at[0], at[1], D); cam.sensor_fit = 'HORIZONTAL'; cam.sensor_width = w / D * cam.lens; cam.clip_start = .01
    S.render.resolution_x, S.render.resolution_y = int(w * ppe), int(h_ * ppe); S.render.resolution_percentage = 100; S.render.film_transparent = True; S.render.engine = 'CYCLES'; C = S.cycles; C.device = 'CPU'; C.samples = spp; C.use_adaptive_sampling = True; C.adaptive_threshold = .015; C.max_bounces = 10; C.transmission_bounces = 6; C.transparent_max_bounces = 16; S.cycles_curves.shape = 'RIBBONS'; S.cycles_curves.subdivisions = 2
    try: C.use_denoising = True; C.denoiser = 'OPENIMAGEDENOISE'
    except Exception as e: C.use_denoising = False; say('no denoiser', e)
    S.view_settings.view_transform = 'AgX'; S.view_settings.look = 'AgX - Medium High Contrast'; S.view_settings.exposure = exposure; S.render.image_settings.file_format = 'PNG'; S.render.image_settings.color_mode = 'RGBA'; S.render.filepath = out; say('render', S.render.resolution_x, S.render.resolution_y); bpy.ops.render.render(write_still=True); say('done')
