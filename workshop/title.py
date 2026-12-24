"""The title, sewn: letters cut from a font, stuffed, furred and stitched, with a saw blade stuck in the last one.
python title.py GrenzeGotisch.ttf out.png [pixels per em] [samples] [fur strands per letter]"""
import sys
from sew import *
FONT, OUT = sys.argv[1:3]; PPE = int(sys.argv[3]) if len(sys.argv) > 3 else 100; SPP = int(sys.argv[4]) if len(sys.argv) > 4 else 16; FUR = int(sys.argv[5]) if len(sys.argv) > 5 else 20000; font(FONT)

# ---------------------------------------------------------------- set the type
rot = lambda a: np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.]])
CREAM = lin(226, 206, 164); skin = plain('skin', lin(92, 14, 17), 1.); lining = skin; ivory = plain('bone', lin(190, 138, 70), .26, 0, .6); mfur, mwool, myarn = hairy('fur', .34, .42, .25), hairy('cotton', .55, .6, 0), hairy('yarn', .45, .5, .1); STEEL = steel(); BR = .60
J = R.normal(size=(20, 3)); k = 0; LET = []; lines = [('Stuffing', 0., 0.), ('Dungeon', -.02, -.80)]; ends = []
for word, x0, y0 in lines:
    x = x0
    for c in word: L = letter(c, 100 + k * 40); a = J[k, 0] * .030; M = np.eye(4); M[:3, :3] = rot(a); M[:3, 3] = [x, y0 + J[k, 1] * .013, J[k, 2] * .012]; L.x, L.y, L.M4 = x, y0, M; x += L.adv * 1.005; LET.append(L); k += 1
    ends.append(x)
for L in LET: L.M4[0, 3] -= (ends[0 if L.y == 0 else 1] - max(ends)) / 2 * 0; O = np.eye(4); O[:2, 3] = L.o; L.M4 = L.M4 @ O
name = lambda w, i: LET[i + (8 if w else 0)]
# rips: letter, from, to, how wide (in the letter's own box, 0..1)
for w, i, a, b, wd in ((0, 0, (.30, .60), (.74, .42), .034), (0, 7, (.34, .76), (.66, .52), .026), (1, 0, (.60, .74), (.80, .30), .036), (1, 3, (.40, .70), (.70, .55), .024)):
    L = name(w, i); s = np.array(L.shape[::-1]) * h; L.cut.append((np.array(a) * s, np.array(b) * s, wd))
# the saw blade that got stuck in the last letter
L = LET[-1]; s = np.array(L.shape[::-1]) * h; c = place(np.array([[s[0] - .13 + .25, s[1] * .56 + .13, -.012]]), L.M4)[0]
E = np.array(Euler((math.radians(-17), math.radians(-24), math.radians(-24)), 'XYZ').to_matrix()); nrm = E @ [0, 0, 1.]; inv = np.linalg.inv(L.M4); L.slab = ((inv @ np.r_[c, 1])[:3], unit(np.linalg.inv(L.M4[:3, :3]) @ nrm), BR * .93)
B = blade(BR, STEEL); mw = np.eye(4); mw[:3, :3] = E; mw[:3, 3] = c; B.matrix_world = Matrix(mw)
for L in LET:
    solid(L); L.st = []
    # whip stitches over the edge, all the way round
    Hh = np.sqrt(np.maximum(nd.gaussian_filter(L.U, .7), 0))
    for q in L.loops:
        l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        if l[-1] < .12: continue
        n = int(l[-1] / .058); s = (np.arange(n) + R.uniform(-.16, .16, n)) * l[-1] / n; p = np.stack([np.interp(s, l, q[:, j]) for j in (0, 1)], 1); e = np.stack([np.interp(s + .004, l, q[:, j]) - np.interp(s - .004, l, q[:, j]) for j in (0, 1)], 1); e = unit(e); nn = np.c_[-e[:, 1], e[:, 0]]; g = at2(L.din, *(p + nn * .02).T) > at2(L.din, *(p - nn * .02).T); nn[~g] *= -1
        for a, b, d in zip(p, nn, e):
            r = min(.046, at2(nd.gaussian_filter(L.din, .8), *(a + b * .05)[:, None])[0] * .95); 
            if r < .018 or R.random() < .035 or at2(L.hole, *(a + b * r * .6)[:, None])[0] > .3: continue
            t = np.linspace(0, 1, 9); w = a + b * (r * (1 - t) ** 1.0 - .004)[:, None] + d * (.020 * (t - .4))[:, None]; z = at2(Hh, *w.T); z = np.maximum(z, 0) + .0085; z[-1] = -.02; z[-2] = min(z[-2], .012); z[0] -= .016; path = np.c_[w, z]
            if getattr(L, 'slab', None): cc, sn, rr = L.slab; u = path - cc; 
            if getattr(L, 'slab', None) and ((np.abs(u @ sn) < .035) & (np.linalg.norm(u, axis=1) < rr + .02)).any(): continue
            thread(path, .0074, CREAM, L.M4); L.st.append(path[:-1])
    L.st = np.concatenate(L.st) if L.st else np.zeros((0, 3)); put(L.ch, place(L.v, L.M4), L.f, skin); coat(L, int(FUR * min(1.6, L.M.sum() / 9000)), L.M4)
    for a, b, wd in L.cut:
        n = 12; t = R.uniform(.08, .92, n); p = a + (b - a) * t[:, None] + R.normal(size=(n, 2)) * wd * .34; z = at2(Hh, *p.T); r = R.uniform(.017, .042, n) * (.6 + .6 * np.sin(np.pi * t)) * wd / .032; seeds = np.c_[p, z * .86 + r * R.uniform(.5, 1.25, n), r]; m = 5; e = a + (b - a) * R.uniform(.55, .95, (m, 1)); e = e + np.c_[R.normal(size=m) * .02, -R.uniform(.02, .10, m)]; seeds = np.r_[seeds, np.c_[e, at2(Hh, *e.T) + .022, R.uniform(.012, .024, m)]]; cotton(seeds, int(FUR * .30), .13, L.M4)
        d = unit((b - a)[None])[0]; nn = np.array([-d[1], d[0]])
        # snapped threads along the lips of the rip
        for _ in range(9): u = R.uniform(.05, .95); s = R.choice([-1, 1]); q = a + (b - a) * u + nn * s * wd * np.sin(np.pi * u) ** .7; z0 = at2(Hh, *q[:, None])[0]; w = np.array([[*q, z0], *(np.array([*q, z0]) + np.cumsum(np.c_[R.normal(size=(5, 2)) * .010 - np.outer(np.ones(5), nn * s) * .004, np.abs(R.normal(size=5)) * .008], 0))]); thread(w, .0028, lin(120, 20, 22) if R.random() < .6 else CREAM, L.M4, 2, 220)
    if L.dot is not None:
        c = place(np.r_[L.dot + [.012, .012], .02][None], L.M4)[0]; o = button(.078, .075, ivory); e = Euler((math.radians(-16), math.radians(20), .35)); o.matrix_world = Matrix.Translation(Vector(c)) @ e.to_matrix().to_4x4(); m = np.array(o.matrix_world); hs = [np.array([math.cos((k + .5) * math.pi / 2) * .0234, math.sin((k + .5) * math.pi / 2) * .0234]) for k in range(4)]
        for p, q in ((hs[0], hs[2]), (hs[1], hs[3])): t = np.linspace(0, 1, 11)[:, None]; thread(np.c_[p + (q - p) * t, -.012 + .034 * np.sin(np.pi * t[:, 0]) ** .35], .0062, lin(120, 22, 24), m)
        w = np.array([[.004, -.012, 0], [.020, -.055, .010], [.052, -.115, .020], [.060, -.185, .055], [.036, -.235, .075], [.055, -.29, .07]]); thread(np.stack([np.interp(np.linspace(0, 5, 40), range(6), w[:, j]) for j in range(3)], 1) + c, .0055, CREAM)
    say(L.ch, len(L.v))
# cotton where the blade went in, and flying off it
L = LET[-1]; cc, sn, rr = L.slab; Hh = np.sqrt(np.maximum(L.U, 0)); s0 = np.array(L.shape[::-1]) * h; seeds = []
for _ in range(6000):
    p = np.array([R.uniform(0, s0[0]), R.uniform(0, s0[1])]); d = at2(L.din, *p[:, None])[0]; zb = cc[2] - ((p - cc[:2]) @ sn[:2]) / sn[2]
    if .004 < d < .030 and np.hypot(*(p - cc[:2])) < rr * .97 and p[0] > s0[0] * .45 and len(seeds) < 30: r = R.uniform(.016, .034); g = np.array([at2(L.din, *(p + e)[:, None])[0] for e in ([-.01, 0], [.01, 0], [0, -.01], [0, .01])]); o = unit(np.array([g[0] - g[1], g[2] - g[3]])[None])[0]; seeds.append([*(p + o * R.uniform(.008, .034)), zb + r * R.uniform(.7, 1.3), r])
print(len(seeds), 'lumps at the cut')
cotton(np.array(seeds), int(FUR * .55), .13, L.M4)
for _ in range(9): p = np.array(B.matrix_world.translation) + [R.uniform(-.42, .30), R.uniform(.05, .82), R.uniform(.06, .40)]; r = R.uniform(.012, .026); cotton(np.c_[p + R.normal(size=(4, 3)) * r * 1.1, np.full(4, r)], int(FUR * .06), .08)
fur.build('fur', mfur); wool.build('cotton', mwool); yarn.build('yarn', myarn)

# ---------------------------------------------------------------- light, camera
X = max(ends); mid = (X / 2, -.10, 0); lamp((-1.6, 2.7, 3.0), mid, .9, (1, .66, .36), 170); lamp((X + 1.6, 1.4, -1.7), (X * .6, -.1, 0), .8, (1, .50, .20), 190); lamp((X / 2 - .3, 2.6, -2.2), mid, 1.4, (1, .62, .34), 90); lamp((X * .8, -2.4, 3.4), mid, 2.5, (.62, .62, .74), 26); lamp((X + .9, .9, 3.4), (X, -.2, 0), 1.1, (1, .80, .60), 34)
shoot(OUT, (X / 2 + .405, -.045), X + 1.0, 2.0, PPE, SPP, .5)
