"""Pictures for the screen: a tuft of cotton, a coat button, the brass key.
python icons.py cotton|creep|button|key out.png [pixels] [samples]"""
import sys
from sew import *
what, OUT = sys.argv[1:3]; PX = int(sys.argv[3]) if len(sys.argv) > 3 else 200; SPP = int(sys.argv[4]) if len(sys.argv) > 4 else 64
H = 0
if what == 'cotton':
    n = 13; s = np.c_[R.normal(size=(n, 3)) * [.20, .13, .12], R.uniform(.08, .16, n)]; s[0] = (0, 0, 0, .2); cotton(s, 26000, .42); wool.build('cotton', hairy('cotton', .55, .6, 0)); W = 1.66
elif what == 'creep':
    # what you see when the stuffing comes out: cotton right in front of your eyes
    s = []; W, H = 1.6, 1.
    for _ in range(230): t, d, e = R.random(), abs(R.normal()) * .085 - .03, R.integers(4); x, y = ((t, d * W / H), (t, 1 - d * W / H), (d, t), (1 - d, t))[e]; r = R.uniform(.03, .095) * (1.15 - max(d, 0) * 3); s.append([(x - .5) * W, (y - .5) * H, R.normal() * .05, max(r, .02)])
    s = np.array(s); cotton(s, 260000, .20); wool.build('cotton', hairy('cotton', .55, .6, 0))
elif what == 'button':
    o = button(.42, .42, plain('red', lin(176, 26, 24), .24, 0, .7)); o.matrix_world = Euler((math.radians(-24), math.radians(-18), .5)).to_matrix().to_4x4(); m = np.array(o.matrix_world); hs = [np.array([math.cos((k + .5) * math.pi / 2), math.sin((k + .5) * math.pi / 2)]) * .126 for k in range(4)]; W = .96
    for p, q in ((hs[0], hs[2]), (hs[1], hs[3])): t = np.linspace(0, 1, 15)[:, None]; thread(np.c_[p + (q - p) * t, -.05 + .15 * np.sin(np.pi * t[:, 0]) ** .35], .028, lin(226, 206, 164), m, 3, 24, 60)
    yarn.build('yarn', hairy('yarn', .45, .5, .1))
else:
    # a key is a few rounded solids melted together
    n = (150, 300, 60); g = [np.linspace(-a, a, k) for a, k in zip((.24, .50, .10), n)]; X, Y, Z = np.meshgrid(*g, indexing='ij'); u = lambda *d: -np.log(sum(np.exp(-q * 90) for q in d)) / 90
    ring = np.hypot(np.hypot(X, (Y - .29) * 1.12) - .135, Z) - .034; knob = np.sqrt(X ** 2 + (Y - .468) ** 2 + Z ** 2) - .030; shaft = np.maximum(np.hypot(X, Z) - .036, np.abs(Y + .14) - .30); c1 = np.hypot(np.hypot(X, Z) - .036, Y - .13) - .024; c2 = np.hypot(np.hypot(X, Z) - .034, Y - .075) - .016; c3 = np.hypot(np.hypot(X, Z) - .034, Y + .42) - .014
    box = lambda cx, cy, hx, hy, hz: np.maximum.reduce([np.abs(X - cx) - hx, np.abs(Y - cy) - hy, np.abs(Z) - hz]); bit = np.maximum(box(.105, -.325, .085, .075, .017), -np.minimum(box(.150, -.325, .045, .013, 1), box(.115, -.262, .014, .030, 1))); bit = np.maximum(bit, -box(.105, -.40, .016, .028, 1)); G = -u(ring, knob, shaft, c1, c2, c3, bit)
    v, f, *_ = measure.marching_cubes(G, 0, spacing=[a[1] - a[0] for a in g]); v += [a[0] for a in g]; m, t, out = nodes('brass'); N = t.nodes.new; b = N('ShaderNodeBsdfPrincipled'); z = N('ShaderNodeTexNoise'); z.inputs['Scale'].default_value = 7; z.inputs['Detail'].default_value = 9; r = N('ShaderNodeValToRGB'); r.color_ramp.elements[0].color = (.50, .30, .10, 1); r.color_ramp.elements[1].color = (.055, .030, .012, 1); r.color_ramp.elements[0].position = .46; r.color_ramp.elements[1].position = .70; q = N('ShaderNodeMapRange'); q.inputs['To Min'].default_value = .22; q.inputs['To Max'].default_value = .75; bp = N('ShaderNodeBump'); bp.inputs['Strength'].default_value = .25; bp.inputs['Distance'].default_value = .02
    tc = N('ShaderNodeTexCoord'); [t.links.new(a, b_) for a, b_ in ((tc.outputs['Object'], z.inputs['Vector']), (z.outputs['Fac'], r.inputs[0]), (r.outputs[0], b.inputs['Base Color']), (z.outputs['Fac'], q.inputs[0]), (q.outputs[0], b.inputs['Roughness']), (z.outputs['Fac'], bp.inputs['Height']), (bp.outputs[0], b.inputs['Normal']), (b.outputs[0], out.inputs[0]))]; b.inputs['Metallic'].default_value = 1; o = put('key', v, f[:, ::-1], m); o.matrix_world = Euler((-.18, .42, -.62)).to_matrix().to_4x4(); W = 1.06
lamp((-1.6, 2.4, 3.0), (0, 0, 0), 1.4, (1, .80, .56), 150); lamp((2.0, 1.2, -1.2), (0, 0, 0), 1.2, (1, .60, .30), 110); lamp((1.4, -1.6, 3.0), (0, 0, 0), 2.5, (.75, .74, .80), 42); shoot(OUT, (0, 0), W, H or W, int(PX / W), SPP, .5)
