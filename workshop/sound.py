"""Every sound in the dungeon, worked out from how it is made: struck iron rings in its own modes, cloth tears one fibre at a time,
hinges stick and slip, bears have a throat. No recordings.
python sound.py outfolder     writes sfx.mp3 + sfx.json (all takes in one file), saw/fire/wind.mp3 (loops) and hall.mp3 (the echo)"""
import sys, json, subprocess, numpy as np, numba as nb
from scipy import signal as sg
SR = 44100; R = np.random.default_rng(7); TAU = 2 * np.pi
U = lambda a, b, n=None: R.uniform(a, b, n)
LU = lambda a, b, n=None: np.exp(R.uniform(np.log(a), np.log(b), n))
N = lambda d: int(round(d * SR))
tt = lambda d: np.arange(N(d)) / SR
white = lambda n: R.normal(size=int(n))
db = lambda x: 10 ** (x / 20)
def add(x, y, at=0., g=1.):
    i = N(at); n = min(len(y), len(x) - i)
    if n > 0 and i >= 0: x[i:i + n] += y[:n] * g
    return x
def filt(x, lo=None, hi=None, o=2):
    if lo and hi: s = sg.butter(o, [lo, min(hi, SR * .49)], 'band', fs=SR, output='sos')
    elif lo: s = sg.butter(o, lo, 'high', fs=SR, output='sos')
    else: s = sg.butter(o, min(hi, SR * .49), 'low', fs=SR, output='sos')
    return sg.sosfilt(s, x)
def bell(t, a, d, p=1.): return np.where(t < a, np.sin(np.clip(t / a, 0, 1) * np.pi / 2) ** 2, np.exp(-np.maximum(t - a, 0) / d) ** p)
def norm(x): return x / (np.abs(x).max() + 1e-9)
def drift(n, hz): x = filt(white(n + SR), None, hz, 2)[SR:]; return x / (x.std() + 1e-9)     # a slow wander
@nb.njit(cache=True)
def svf(x, f, q, mode, sr):
    """a filter whose pitch can move at every sample. mode 0 low, 1 band, 2 high"""
    a = b = 0.; y = np.empty_like(x)
    for i in range(len(x)):
        g = np.tan(np.pi * min(f[i], sr * .47) / sr); k = 1. / q[i]; h = 1. / (1. + g * (g + k)); v3 = x[i] - b; v1 = h * a + g * h * v3; v2 = b + g * h * a + g * g * h * v3; a = 2 * v1 - a; b = 2 * v2 - b
        y[i] = v2 if mode == 0 else (k * v1 if mode == 1 else x[i] - k * v1 - v2)
    return y
def sweep(x, f, q=1., mode=1): n = len(x); return svf(x, np.broadcast_to(np.asarray(f, float), n).copy(), np.broadcast_to(np.asarray(q, float), n).copy(), mode, SR)
def modal(f, d, a, dur):
    """what rings after a tap: frequencies, decay times, strengths"""
    t = tt(dur); o = np.zeros(len(t))
    for i, (ff, dd, aa) in enumerate(zip(f, d, a)):
        if ff < SR * .46: o += aa * np.exp(-t / dd) * np.sin(TAU * ff * t + U(0, .6))
    return o
def tap(ir, ms, dirt=0.):
    """hit it with something that stays in touch for ms: soft things stay longer and sound duller"""
    n = max(2, int(ms * SR / 1000)); p = np.sin(np.linspace(0, np.pi, n)) ** 2
    if dirt: p = p * (1 + dirt * white(n))
    return sg.fftconvolve(ir, p / np.sqrt(n))[:len(ir)]
def iron(f0, n, dur, long=.5, spread=1.9, hi=9000):
    """a bar or plate of iron: its modes climb as squares, high ones die first"""
    k = np.arange(n); f = f0 * ((k + 1.5) / 1.5) ** spread * LU(.97, 1.03, n); f = f[f < hi]; return modal(f, long * (f0 / f) ** .55 * U(.6, 1.3, len(f)), U(.3, 1, len(f)) * (f0 / f) ** .25, dur)
def wood(f0, dur, long=.035): f = f0 * np.array([1, 2.41, 3.9, 5.6, 7.7, 10.1]) * LU(.95, 1.05, 6); return modal(f, long * (f0 / f) ** .8 * U(.7, 1.2, 6), np.array([1, .7, .5, .34, .22, .12]) * U(.6, 1.3, 6), dur)
def stone(f0, dur, long=.014): f = f0 * np.sort(LU(1, 14, 14)); return modal(f, long * (f0 / f) ** .4 * U(.5, 1.4, 14), U(.3, 1, 14), dur)
def grit(dur, times, lo, hi, amp, long=.0016):
    """a scatter of tiny knocks"""
    x = np.zeros(N(dur) + 2000)
    for t0, a in zip(times, np.broadcast_to(amp, len(times))): f = LU(lo, hi); d = long * LU(.5, 2.); s = tt(d * 7); add(x, np.exp(-s / d) * np.sin(TAU * f * s + U(0, 6)) * (1 + .5 * white(len(s))), t0, a)
    return x[:N(dur)]
def poisson(rate, dur):
    """moments when something happens, given how often it happens at each time"""
    out = []; t = 0
    while t < dur:
        t += R.exponential(1 / max(rate(t), 1e-3)); out.append(t)
    return np.array(out[:-1])
def cloth(dur, env, lo=700, hi=6500):
    """rustle: thousands of soft little rubs"""
    n = N(dur); g = np.zeros(n)
    for t0 in poisson(lambda t: 420, dur): m = N(LU(.003, .016)); add(g, np.hanning(m) * U(.1, 1) ** 2, t0)
    return filt(white(n) * g, lo, hi, 1) * env
def thump(f0, f1, dur, d): t = tt(dur); f = f1 + (f0 - f1) * np.exp(-t / .018); return np.sin(TAU * np.cumsum(f) / SR) * np.exp(-t / d) * np.clip(t / .003, 0, 1)
def puff(dur, a, d, f0, f1, q=.7): t = tt(dur); return sweep(white(len(t)), f1 + (f0 - f1) * np.exp(-t / (d * .8)), q, 0) * bell(t, a, d)

BANK = {}
def takes(name, n, level):
    """level: how loud, in dB, the loudest twentieth of a second should be"""
    def deco(f): BANK[name] = [(f, i) for i in range(n)], level; return f
    return deco

# ---------------------------------------------------------------- you: a cloth bag of cotton with leather-soft palms
@takes('step', 8, -27)
def step(i): x = np.zeros(N(.22)); add(x, thump(U(120, 150), U(62, 84), .2, .030), 0, .9); add(x, puff(.2, .004, .022, U(900, 1500), 260), 0, .5); add(x, cloth(.16, bell(tt(.16), .006, .035)), U(.0, .006), .55); return filt(x, 45, 6500, 1)
@takes('slap', 6, -21)
def slap(i):
    x = np.zeros(N(.3)); t0 = 0
    for k in range(R.integers(3, 6)): add(x, filt(white(900) * np.exp(-tt(900 / SR) / LU(.002, .006)), U(500, 900), U(3200, 5200), 1), t0, U(.3, 1)); t0 += U(.0015, .006)
    add(x, thump(U(170, 220), U(80, 105), .25, .036), .002, 1.1); add(x, puff(.25, .003, .035, 1700, 330), 0, .8); add(x, stone(U(240, 340), .1), .001, .10); return x
@takes('leap', 4, -27)
def leap(i): t = tt(.42); x = cloth(.42, bell(t, .10, .09), 500, 7000) * 1.6; return add(x, sweep(white(len(t)), 260 + 520 * np.sin(np.clip(t / .3, 0, 1) * np.pi) ** 2, 1.2) * bell(t, .12, .08), 0, .9)
@takes('land', 4, -19)
def land(i): x = np.zeros(N(.5)); g = U(.030, .055); add(x, thump(U(130, 160), U(54, 70), .4, .060), 0, 1.); add(x, thump(U(110, 140), U(50, 62), .4, .075), g, .9); add(x, puff(.4, .005, .050, 1100, 220), 0, .9); add(x, puff(.4, .006, .060, 800, 180), g, .8); add(x, cloth(.4, bell(tt(.4), .02, .09)), .01, .7); return x
@takes('flop', 5, -25)
def flop(i): x = np.zeros(N(.45)); g = 0; [(add(x, thump(U(100, 140), U(52, 76), .3, U(.03, .05)), g0, a), add(x, puff(.3, .006, .04, 760, 200), g0, a * .8)) for g0, a in ((0, 1), (U(.05, .12), .55), (U(.14, .22), .25))]; return add(x, cloth(.4, bell(tt(.4), .03, .1), 600, 5200), 0, .55)
def tear(dur, seed_rate=700, pulls=3):
    """a rip is thousands of threads giving way one after another, in jerks"""
    n = N(dur); t = tt(dur); c = np.sort(U(.02, dur * .75, pulls)); c[0] = .015; pull = np.zeros(n) + .12
    for q in c: w = U(.05, .16) * dur / .5; pull += U(.6, 1.2) * np.exp(-np.maximum(t - q, 0) / w) * (t > q) * np.clip((t - q) / .010, 0, 1)
    pull *= np.clip((dur - t) / .05, 0, 1); ev = poisson(lambda s: 120 + seed_rate * 1.7 * pull[min(N(s), n - 1)], dur - .02); x = np.zeros(n)
    for e in ev:
        p = pull[N(e)]; f = LU(1100, 5200) * (.8 + .35 * p); d = LU(.00025, .0011); s = tt(d * 8 + .0005); a = min(R.pareto(2.2) + .25, 4) * p; add(x, a * np.exp(-s / d) * (np.sin(TAU * f * s) + .7 * white(len(s))), e)
    y = filt(x, 500, 9500, 1); y += filt(x, 350, 1300, 2) * .7 + filt(white(n), 90, 420, 1) * pull * .10; return y
@takes('rip', 6, -17)
def rip(i): return tear(U(.36, .68), U(600, 1000), R.integers(2, 5))
def snap(): s = tt(.03); return np.exp(-s / .0006) * white(len(s)) * 1.4 + np.exp(-s / U(.004, .009)) * np.sin(TAU * U(420, 980) * s * (1 - 2 * s)) * .5 + np.exp(-s / .0016) * np.sin(TAU * U(2200, 4600) * s) * .8
@takes('pop', 5, -15)
def pop(i):
    x = np.zeros(N(.6)); t0 = 0
    for k in range(R.integers(3, 6)): add(x, snap(), t0, U(.4, 1)); t0 += U(.006, .024)
    add(x, thump(U(190, 240), U(66, 84), .4, .060), t0, 1.3); add(x, puff(.5, .003, .075, 2600, 260), t0, 1.4); add(x, cloth(.4, bell(tt(.4), .03, .12), 500, 5000), t0 + .02, .7)
    for k in range(R.integers(2, 6)): add(x, snap(), t0 + U(.03, .30), U(.08, .3))
    return x
@takes('pof', 5, -21)
def pof(i): x = np.zeros(N(.35)); add(x, thump(U(140, 180), U(70, 92), .3, .042), 0, 1.); add(x, puff(.3, .005, .045, U(800, 1200), 240), 0, 1.1); return add(x, cloth(.3, bell(tt(.3), .01, .05)), .004, .6)
@takes('punch', 6, -15)
def punch(i): x = np.zeros(N(.42)); add(x, filt(white(1500) * np.exp(-tt(1500 / SR) / U(.004, .008)), 350, 3800, 1), 0, 1.1); add(x, thump(U(190, 240), U(62, 80), .4, .065), .001, 1.7); add(x, puff(.4, .003, .055, 1500, 210), .001, 1.2); return add(x, cloth(.35, bell(tt(.35), .012, .07)), .006, .8)
@takes('swipe', 5, -25)
def swipe(i): d = U(.26, .36); t = tt(d); v = np.sin(np.clip(t / d, 0, 1) ** .8 * np.pi) ** 2; return (sweep(white(len(t)), 180 + U(620, 900) * v, 1.5) * v ** 1.6 + cloth(d, v ** 2, 900, 6000) * .5) * (1 + .25 * np.sin(TAU * U(24, 38) * t))
def squeaker(dur, f0, f1, f2, press=1., air=.10):
    """the thing inside a dog toy: a reed that jumps up in pitch when you press and sinks as the air runs out"""
    t = tt(dur); f = np.interp(t / dur, [0, .10, .24, .62, 1], [f0 * .62, f0, f1, (f1 + f2) / 2, f2]) * (1 + .010 * drift(len(t), 28) + .004 * np.sin(TAU * 31 * t)); ph = np.cumsum(f) / SR; w = ph % 1; duty = .24 + .05 * drift(len(t), 9); reed = np.where(w < duty, np.sin(np.pi * w / duty) ** 2, 0) - .5 * duty; e = np.interp(t / dur, [0, .05, .3, .8, 1], [0, 1, .85, .5, 0]) ** 1.2 * press; x = reed * e + white(len(t)) * air * e; k = U(.92, 1.08); return filt(sweep(x, 1500 * k, 3.) * 1.0 + sweep(x, 2700 * k, 5.) * .8 + sweep(x, 4300 * k, 6.) * .35 + x * .12, 420, 9000, 2)
@takes('squeak', 7, -23)
def squeak(i): a = U(620, 900); x = np.zeros(N(.42)); add(x, squeaker(U(.12, .20), a, a * U(1.25, 1.7), a * U(.8, 1.1)), 0); return add(x, squeaker(U(.07, .13), a * .9, a * U(.8, 1.0), a * .6, .5, .3), U(.18, .24), .55)
@takes('die', 3, -15)
def die(i): x = np.zeros(N(1.9)); add(x, tear(.6, 1000, 4), 0, 1.1); add(x, pop(0), .10, .5); a = U(700, 860); add(x, squeaker(1.05, a, a * 1.25, a * .36, 1., .22) * (1 + .3 * np.sin(TAU * 13 * tt(1.05))), .30, .62); add(x, flop(0), .52, .8); return add(x, flop(0), .80, .45)

# ---------------------------------------------------------------- them: a throat, muffled by plush
@nb.njit(cache=True)
def throat(n, f0, F, B, breath, rough, r, sr):
    """vocal folds that open, slam shut and never quite agree on when, into a row of resonances that move with the mouth"""
    y = np.zeros(n); g = 0.; prev = 0.; i = 0; amp = 1.; m = F.shape[0]; s1 = np.zeros(m); s2 = np.zeros(m); k = 0; T = 1.; pos = 0.; flip = 1.
    while i < n:
        if pos >= T:
            pos -= T; k += 1; flip = -flip; amp = 1 + rough * (.5 * flip + .55 * r[(k * 7) % n]); amp = max(amp, .1); T = sr / f0[i] * (1 + rough * (.06 * r[(k * 13 + 5) % n] + .05 * flip))
        w = pos / T
        g = (.5 - .5 * np.cos(np.pi * w / .42)) if w < .42 else (np.cos(np.pi * (w - .42) / .32) if w < .58 else 0.)
        x = (g - prev) * amp * 26. + breath[i] * r[i] * (.25 + .75 * g); prev = g
        for j in range(m):
            q = np.exp(-np.pi * B[j, i] / sr); a1 = 2 * q * np.cos(2 * np.pi * F[j, i] / sr); a2 = -q * q; v = (1 - a1 - a2) * x + a1 * s1[j] + a2 * s2[j]; s2[j] = s1[j]; s1[j] = v; x = v
        y[i] = x; i += 1; pos += 1.
    return y
def voice(dur, pitch, mouth, rough=.5, breath=.10, scale=1., flutter=(26, .45)):
    n = N(dur); t = np.linspace(0, 1, n); f0 = np.interp(t, *pitch) * (1 + .03 * drift(n, 7)); o = np.interp(t, *mouth); F = np.stack([(260 + 420 * o), (760 + 520 * o), (1750 + 350 * o), (2700 + 0 * o), (3600 + 0 * o)]) * scale; B = np.stack([90 + 60 * o, 130 + 60 * o, 200 + 0 * o, 280 + 0 * o, 380 + 0 * o]); y = throat(n, f0, F, B, (breath * (.5 + o)), rough, R.normal(size=n), SR); fl = 1 + flutter[1] * np.sin(TAU * np.cumsum(flutter[0] * (1 + .15 * drift(n, 5))) / SR); y = y * np.maximum(fl, .1); return np.diff(y, prepend=0) * .5 + y * .06
@takes('growl', 5, -20)
def growl(i): d = U(.65, 1.05); f = U(66, 88); y = voice(d, ([0, .2, .7, 1], [f * .9, f * 1.12, f, f * .72]), ([0, .25, .6, 1], [.05, U(.3, .6), U(.2, .5), 0]), U(.5, .8), .05, U(.86, 1.02), (U(22, 32), .5)); t = tt(d)[:len(y)]; y = np.tanh(norm(y) * 2.2) * np.interp(t / d, [0, .08, .7, 1], [0, 1, .8, 0]); return filt(y, 55, 2300, 1)
@takes('roar', 3, -11)
def roar(i):
    d = U(1.7, 2.1); f = U(50, 58); a = voice(d, ([0, .12, .55, 1], [f * .8, f * 1.5, f * 1.2, f * .6]), ([0, .18, .6, 1], [.1, 1.1, .9, .1]), .95, .30, .72, (U(17, 23), .55)); b = voice(d, ([0, .15, .5, 1], [f * 1.7, f * 2.9, f * 2.2, f * 1.1]), ([0, .2, .6, 1], [.2, 1.2, .9, .1]), 1., .5, .85, (29, .4)); t = tt(d); e = np.interp(t / d, [0, .06, .6, 1], [0, 1, .85, 0]); y = np.tanh((norm(a) + .55 * norm(b)) * 3.2) * e; y = filt(y, 38, 4200, 1); x = np.zeros(N((d + .3))); add(x, y, .12)
    # his mouth is a zip
    for t0, dd, up in ((0, .26, 1), (d - .10, .3, 0)): k = np.linspace(0, 1, 60 if up else 48); ts = t0 + dd * (k ** 1.5 if not up else k ** .7); add(x, grit(d + .3, ts, 2400, 6800, .5 + .4 * np.sin(k * np.pi), .0012), 0, .5)
    return x

# ---------------------------------------------------------------- the house: iron, stone, wood, rope
def rock(big=1.): x = np.zeros(N(.9)); add(x, tap(stone(U(120, 170) / big, .4, .030), 1.4, .8), 0, .9); add(x, puff(.6, .002, .075 * big, 900, 110), 0, 1.2); return add(x, thump(U(82, 100), U(33, 40), .9, .17 * big), 0, 1.5)
def rubble(dur, n, lo=700, hi=3800, late=.35): ts = np.sort(R.exponential(late, n)); ts = ts[ts < dur - .02]; return grit(dur, ts, lo, hi, U(.1, 1, len(ts)) ** 2 * np.exp(-ts * 1.1), .0035)
@takes('slam', 3, -9)
def slam(i): x = np.zeros(N(2.0)); add(x, rock(1.25), 0, 1.); add(x, rock(1.), U(.085, .13), .28); add(x, rubble(1.6, 60), .02, .30); add(x, tap(iron(U(210, 290), 10, .9, .22), .8, .5), .002, .10); return add(x, filt(white(N(1.2)), 40, 300, 1) * bell(tt(1.2), .01, .22), 0, .35)
@takes('spike', 4, -17)
def spike(i):
    x = np.zeros(N(1.1)); add(x, tap(iron(U(480, 620), 7, .2, .035), .25, .6), 0, .5); t = tt(.10); add(x, sweep(white(len(t)), 2600 + 4800 * t / .10, 1.6) * np.sin(np.pi * t / .10) ** 1.5, .012, .8)
    for k in range(9): add(x, tap(iron(U(950, 1500), 7, 1., U(.10, .30), 1.85, 15000), .16, .4), .055 + U(0, .022), .085)
    add(x, thump(210, 95, .3, .040), .066, .8); return add(x, tap(stone(230, .2), .8, .5), .066, .35)
@takes('whoosh', 4, -17)
def whoosh(i): d = U(.75, .95); t = tt(d); v = np.exp(-((t - d * .46) / (d * .17)) ** 2); n = white(len(t)); x = sweep(n, 90 + 520 * v, 1.1) * v ** 1.7 * 1.6 + sweep(white(len(t)), 700 + 2300 * v, .9) * v ** 3 * .45 + filt(white(len(t)), 35, 110, 1) * v ** 1.5 * 1.3; return add(x, creaking(d, 3, 26, 420, .03), 0, .05)
def creaking(dur, r0, r1, f0, long=.03, swing=1.):
    """stick, slip, stick, slip: every slip knocks on the wood"""
    x = np.zeros(N((dur + .2))); irs = [tap(wood(f0 * LU(.93, 1.07), .16, long), .45, .3) for _ in range(5)]; t = .02
    while t < dur: u = t / dur; r = r0 + (r1 - r0) * np.sin(np.pi * u ** .8) ** 2 * (1 + .3 * np.sin(u * 21) * swing); add(x, irs[R.integers(5)], t, U(.4, 1) * (.35 + np.sin(np.pi * u) ** .7)); t += (1 / r) * (1 + R.normal() * .06)
    return x
@takes('dart', 4, -21)
def dart(i): x = np.zeros(N(.4)); t = tt(.2); p = white(len(t)) * bell(t, .0015, .020); add(x, sweep(p, U(620, 860), 5., 1) * 3 + filt(p, 300, 5000, 1) * .5, 0, 1.); add(x, thump(260, 120, .15, .018), 0, .6); t = tt(.26); return add(x, sweep(white(len(t)), 8200 - 14000 * t, 2.5) * bell(t, .012, .055), .01, .5)
@takes('click', 3, -25)
def click(i): x = np.zeros(N(.16)); add(x, tap(wood(U(620, 760), .15, .012), .35, .4), 0, 1); return add(x, tap(wood(U(900, 1050), .1, .007), .25, .4), U(.028, .040), .45)
@takes('woof', 3, -13)
def woof(i): t = tt(1.3); e = bell(t, .07, .32); x = sweep(white(len(t)), 90 + 620 * bell(t, .10, .22), .8, 0) * e * 1.8; x += filt(white(len(t)), 900, 5200, 1) * bell(t, .06, .22) * .16 * (1 + .5 * drift(len(t), 18)); return x + grit(1.3, poisson(lambda s: 26 * np.exp(-s * 2), 1.2), 900, 5000, U(.1, .5), .002)
@takes('crack', 4, -13)
def crack(i):
    x = np.zeros(N(1.3)); t0 = 0
    for k in range(R.integers(2, 5)): add(x, tap(stone(U(300, 520), .3, .016), .20, .9), t0, U(.5, 1)); add(x, filt(white(3000) * np.exp(-tt(3000 / SR) / .009), 700, 7000, 1), t0, U(.4, .8)); add(x, thump(150, 60, .3, .05), t0, .5); t0 += U(.035, .16)
    return add(x, rubble(1.0, 46, 600, 4200, .25), t0, .55)
@takes('rumble', 2, -14)
def rumble(i):
    """a boulder lets go: it grinds, then it rolls, and every flat side of it lands"""
    d = 3.6; t = tt(d); n = len(t); e = np.interp(t, [0, .25, .9, 2.6, d], [0, .8, 1, .7, 0]); x = filt(white(n), 28, 170, 1) * e * (1 + .35 * drift(n, 6)) * 1.5; ph = np.cumsum(1.2 + 3.6 * (t / d)) / SR; x += filt(white(n), 60, 520, 1) * e * (.35 + .9 * np.clip(np.sin(TAU * ph), 0, 1) ** 3)
    for s in poisson(lambda s: 9, d - .3): add(x, thump(U(90, 130), U(38, 60), .4, U(.05, .12)), s, U(.2, 1.) * e[N(s)]); add(x, tap(stone(U(170, 420), .2, .02), 1.2, .8), s, .16 * e[N(s)])
    return x + grit(d, poisson(lambda s: 90 * np.interp(s, [0, .3, 2.6, d], [.4, 1, .7, 0]), d - .1), 500, 3000, U(.05, .3), .003) * .8
@takes('clunk', 3, -14)
def clunk(i): x = np.zeros(N(.8)); add(x, tap(iron(U(150, 190), 11, .7, .16), 1.1, .5), 0, .55); add(x, thump(170, 62, .5, .070), 0, 1.3); add(x, tap(iron(U(300, 380), 9, .5, .08), .5, .5), U(.05, .07), .30); t = tt(.35); return add(x, np.sin(TAU * (300 * t + 14 * np.sin(TAU * 21 * t) * np.exp(-t * 9))) * np.exp(-t / .07), .012, .08)
def link(): f = LU(1900, 4200); m = f * np.array([1, 1.52, 2.33, 3.1]) * LU(.96, 1.04, 4); return tap(modal(m, U(.02, .07, 4), U(.3, 1, 4), .25), .12, .3)
def chain(dur, rate, env): x = np.zeros(N((dur + .3))); L = [link() for _ in range(12)]; [add(x, L[R.integers(12)], s, U(.1, 1) ** 2 * env(s / dur)) for s in poisson(lambda s: rate * (.15 + env(s / dur)), dur)]; return x
@takes('chain', 4, -31)
def chains(i): d = U(.6, 1.1); return chain(d, U(24, 46), lambda u: np.sin(np.pi * min(u, 1)) ** 1.4)
@takes('gate', 2, -14)
def gate(i):
    d = 1.75; x = np.zeros(N((d + .7))); add(x, tap(iron(120, 12, .9, .3), 1., .5), 0, .7); add(x, thump(120, 52, .5, .10), 0, .8); t0 = .10
    while t0 < d: add(x, tap(iron(U(330, 380), 9, .5, .09), .35, .5), t0, U(.35, .6)); add(x, tap(iron(U(820, 900), 6, .3, .04), .2, .5), t0 + .018, .2); t0 += .118 * (1 + R.normal() * .04)
    add(x, chain(d, 60, lambda u: .9), .05, .22); add(x, creaking(d, 40, 95, 210, .05), .05, .20); add(x, filt(white(N(d)), 50, 260, 1) * bell(tt(d), .2, 2.), .05, .22); return add(x, add(np.zeros(N(.7)), rock(.9), 0), d, .7)
@takes('chest', 3, -19)
def chest(i): d = U(.45, .65); x = np.zeros(N((d + .5))); add(x, tap(iron(U(620, 760), 7, .2, .05), .3, .5), 0, .6); add(x, tap(iron(U(900, 1000), 6, .2, .04), .2, .5), .05, .35); add(x, creaking(d, 24, U(70, 130), U(380, 520), .028), .08, .55); add(x, thump(170, 88, .3, .045), d + .08, 1.); return add(x, tap(wood(U(180, 230), .4, .05), 1., .4), d + .08, .7)
@takes('no', 1, -21)
def no(i): x = np.zeros(N(.5)); [(add(x, tap(wood(f, .3, .04), 1.1, .3), t0, 1), add(x, thump(140, 82, .2, .03), t0, .6)) for t0, f in ((0, 235), (.15, 190))]; return x
def disc(f): m = f * np.array([1, 1.73, 2.33, 3.91, 4.6]) * LU(.97, 1.03, 5); return tap(modal(m, np.array([.012, .008, .006, .004, .003]) * U(.7, 1.3, 5), np.array([1, .8, .6, .5, .3]), .1), .10, .3)
@takes('coin', 5, -27)
def coin(i): x = np.zeros(N(.22)); f = U(1900, 2350); add(x, disc(f), 0); add(x, disc(f * U(1.05, 1.25)), U(.038, .055), .8); add(x, disc(f * .9), U(.075, .10), .35); return add(x, cloth(.12, bell(tt(.12), .01, .03)), .01, .12)
@takes('key', 1, -23)
def key(i):
    x = np.zeros(N(1.5)); m = [modal(LU(2300, 3000) * np.array([1, 1.47, 2.09, 2.56, 3.4, 4.2]) * LU(.97, 1.03, 6), U(.10, .38, 6), U(.3, 1, 6), .9) for _ in range(4)]
    for s, a in ((0, 1), (.045, .5), (.10, .8), (.17, .5), (.21, .35), (.30, .6), (.36, .25), (.47, .3), (.60, .16)): add(x, tap(m[R.integers(4)], .12, .3), s + U(0, .01), a * U(.7, 1.1))
    return x
def bellring(f, dur, strike=1.):
    """a cast bell: hum, prime, minor third, fifth, octave. every partial is really two, a hair apart, so it breathes"""
    r = np.array([.5, 1, 1.19, 1.5, 2, 2.52, 2.67, 3.02, 4.12, 5.43, 6.8, 8.2]); d = np.array([5.5, 2.6, 3.2, 1.5, 2., .9, .85, .7, .45, .28, .2, .13]) * (110 / f) ** .5; a = np.array([.55, .5, .62, .28, .75, .3, .24, .3, .26, .18, .12, .08]); x = 0
    for s in (-1, 1): x = x + modal(f * r * (1 + s * np.array([.0004, .0011, .0014, .001, .0009, .0012, .001, .001, .001, .001, .001, .001])), d, a * U(.7, 1.2, 12), dur)
    return add(x, tap(iron(f * 9, 6, .1, .02), .3, .6), 0, .4 * strike)
@takes('floor', 1, -19)
def floor(i): x = bellring(98, 6.2); return add(x, rock(1.), 0, .05) * np.clip((6.2 - tt(6.2)) / 1.2, 0, 1)
@takes('win', 1, -15)
def win(i):
    x = np.zeros(N(6.5))
    for k, (s, f) in enumerate(((0, 294), (.42, 262), (.84, 220), (1.26, 196), (1.9, 294), (2.32, 220), (2.74, 262), (3.16, 196))): add(x, bellring(f, 3.2), s + U(0, .03), .6)
    return x * np.clip((6.5 - tt(6.5)) / 1.5, 0, 1)
def tine(f, dur=2.6): return tap(modal(np.array([1, 1.0015, 6.27, 17.55]) * f, np.array([1.1, .7, .10, .02]) * (880 / f) ** .5, [1, .5, .22, .10], dur), .10, .3) + add(np.zeros(N(dur)), tap(wood(520, .12, .012), .3, .5), 0, .10)
@takes('tine', 3, -25)
def tines(i): return tine([440, 880, 1760][i]) * np.clip((2.6 - tt(2.6)) / .5, 0, 1)
@takes('heal', 1, -23)
def heal(i): x = np.zeros(N(1.8)); [(add(x, cloth(.3, bell(tt(.3), .05, .06), 250, 3400), s, 1.2), add(x, puff(.25, .03, .05, 700, 260), s, .7)) for s in (0, .17, .31)]; [add(x, tine(f, 1.4), s, .10) for s, f in ((.05, 1046.5), (.17, 1318.5), (.30, 1568))]; return x * np.clip((1.8 - tt(1.8)) / .5, 0, 1)
@takes('buy', 1, -21)
def buy(i): x = np.zeros(N(1.6)); [add(x, disc(U(1800, 2700)), s, U(.3, 1)) for s in np.sort(U(0, .24, 9))]; f = 2090; return add(x, tap(modal(f * np.array([1, 1.004, 2.74, 5.2, 6.1]), [.55, .4, .22, .1, .06], [1, .5, .5, .3, .2], 1.2), .08, .3), .30, .45)

# ---------------------------------------------------------------- the dark has its own small noises
@takes('drip', 7, -27)
def drip(i):
    """a drop drags a bubble under; the bubble rings, higher and higher as it nears the surface"""
    x = np.zeros(N(.35)); f = LU(700, 1900); s = tt(.2); d = .13 * 3 / f * 1 + 2.4 / f; ph = np.cumsum(f * (1 + 9 * s)) / SR; add(x, np.sin(TAU * ph) * np.exp(-s / (d * 5)) * np.clip(s / .001, 0, 1), U(.008, .03)); add(x, filt(white(300) * np.exp(-tt(300 / SR) / .0012), 2500, None, 1), 0, .35)
    if R.random() < .5: f *= U(1.2, 1.7); ph = np.cumsum(f * (1 + 12 * s)) / SR; add(x, np.sin(TAU * ph) * np.exp(-s / (d * 3)), U(.07, .12), .3)
    return x
@takes('creak', 4, -29)
def creak(i): d = U(.8, 1.5); return creaking(d, 9, U(34, 80), U(240, 420), .045, 1.6)
@takes('groan', 3, -27)
def groan(i): d = U(1.6, 2.4); t = tt(d); f = U(70, 120) * (1 + .12 * np.sin(np.pi * t / d) + .01 * drift(len(t), 6)); saw = (np.cumsum(f) / SR) % 1 - .5; e = np.sin(np.pi * t / d) ** 1.5; x = np.zeros(len(t)); [np.add(x, sweep(saw * e, q, 22.) * a, out=x) for q, a in zip(U(180, 1500, 7), U(.4, 1, 7))]; return filt(x + filt(white(len(t)), 120, 900, 1) * e * .02, 90, 2500, 1)
@takes('blub', 5, -27)
def blub(i): f = LU(110, 260); s = tt(.4); ph = np.cumsum(f * (1 + 2.2 * s)) / SR; x = np.sin(TAU * ph) * np.exp(-s / .06) * np.clip(s / .006, 0, 1); return add(x, filt(white(len(s)), 200, 1200, 1) * bell(s, .004, .012), .05, .12)

# ---------------------------------------------------------------- what comes loose when something heavy lands. these have their own dice, so nothing above or below changes when one is added
@takes('tick', 8, -27)
def tick(i):
    x = np.zeros(N(.5)); f = LU(800, 2300); s = 0; a = 1.
    for k in range(int(R.integers(1, 4))): add(x, tap(stone(f * U(.92, 1.08), .07, .0045), .35, .5), s, a); s += U(.055, .13) * .8 ** k; a *= U(.28, .55)
    return x
@takes('grit', 4, -24)
def gritfall(i):
    d = U(1.2, 1.8); t = tt(d); x = rubble(d, 110, 900, 5200, .32); x = x / (np.abs(x).max() + 1e-9) * .5; x += filt(white(len(t)), 1500, 7500, 1) * bell(t, .05, .26) * .10 * (1 + .6 * np.clip(drift(len(t), 24), -1, 2))
    [add(x, tap(stone(LU(600, 1800), .08, .006), .5, .5), s, U(.10, .45) * np.exp(-s * 1.4)) for s in R.exponential(.36, 10) if s < d - .1]; return x
@takes('thunk', 4, -19)
def thunk(i): x = np.zeros(N(.6)); add(x, tap(iron(U(900, 1250), 9, .4, .07), .35, .5), 0, .5); add(x, tap(stone(U(420, 620), .14, .011), .5, .6), 0, 1.); add(x, thump(210, 95, .2, .022), 0, .8); y = rubble(.4, 9, 1300, 5200, .11); return add(x, y / (np.abs(y).max() + 1e-9), .02, .22)
@takes('spark', 5, -26)
def scrape(i): d = U(.15, .40); t = tt(d); n = white(len(t)); e = bell(t, .008, d * .34) * (1 + .55 * np.sin(TAU * U(46, 88) * t)); x = sweep(n, LU(3000, 4700), 2.6) * e + filt(n, 5000, 11500, 1) * e * .35; return add(x, tap(iron(U(1500, 2300), 7, d, .05), .3, .4), 0, .16)
LATE = {'tick': 101, 'grit': 102, 'thunk': 103, 'spark': 104}

# ---------------------------------------------------------------- loops: made in a circle, so there is no seam
def ring(n, lo, hi, slope=0.): f = np.fft.rfftfreq(n, 1 / SR); a = (1 / (1 + (lo / np.maximum(f, 1e-3)) ** 4)) * (1 / (1 + (f / hi) ** 4)) * np.maximum(f, 1) ** slope; x = np.fft.irfft((R.normal(size=len(f)) + 1j * R.normal(size=len(f))) * np.sqrt(a), n); return x / x.std()
def reson(x, f0, q): n = len(x); f = np.fft.rfftfreq(n, 1 / SR); return np.fft.irfft(np.fft.rfft(x) / (1 + 1j * q * (f / f0 - f0 / np.maximum(f, 1e-3))), n)
def saw_loop(d=5.):
    n = N(d); t = np.arange(n) / SR; rps = 23.; z = 30; wob = 1 + .28 * np.cos(TAU * rps * t) + .10 * np.cos(TAU * 2 * rps * t + 1); slow = ring(n, .2, 2.4) * .08; ph = TAU * rps * t + .02 * np.sin(TAU * rps * t); x = np.zeros(n)
    for k in range(1, 9): x += np.cos(z * k * ph + U(0, 6)) * .34 / k ** 1.15 * (1 + slow) * wob           # teeth passing
    for k, a in ((1, .5), (2, .8), (3, .35), (4, .5), (6, .25), (8, .18), (12, .1)): x += a * .30 * np.cos(TAU * 50 * k * t + U(0, 6))     # the motor
    air = ring(n, 900, 7500) * (1 + .8 * np.cos(z * ph)) * wob; x += air * .22; m = ring(n, 1200, 9000)
    for f, a in ((1840, .9), (3130, .7), (4720, .55), (6350, .35)): x += reson(m, f, 70) * a * (1 + .5 * ring(n, .5, 6)) * 1.6     # the blade sings
    return x + ring(n, 30, 160) * .22 * (1 + .4 * np.cos(TAU * rps * t))
def fire_loop(d=9.):
    n = N(d); lap = np.clip(1 + .55 * ring(n, .4, 9), .15, None); x = ring(n, 35, 330) * lap * .8 + ring(n, 300, 1600) * lap ** 1.5 * .16 + ring(n, 2500, 9500) * np.clip(1 + .6 * ring(n, .5, 14), 0, None) * .055; pad = np.zeros(n + SR)
    for s in poisson(lambda s: 13 * (1 + 2.5 * (np.sin(s * 1.7) > .6)), d):
        f = LU(700, 5200); q = tt(LU(.004, .02)); a = min(R.pareto(1.5) * .22, 3.2); add(pad, np.exp(-q / (len(q) / SR / 5)) * (np.sin(TAU * f * q) * .7 + white(len(q)) * .8), s, a)
    x += pad[:n]; x[:SR] += pad[n:n + SR]; return x
def wind_loop(d=17.):
    n = N(d); t = np.arange(n) / SR; low = ring(n, 28, 75) * .55; out = []
    for ch in range(2):
        x = low + ring(n, 28, 75) * .35; src = ring(n, 60, 2200, -.6)
        for f, k in ((118, 2), (187, 3), (262, 1), (415, 2)): g = np.clip(.5 + .6 * np.sin(TAU * k * t / d + U(0, 6)) + .25 * ring(n, .1, 1.2), 0, None); x += reson(src, f * (1 + .01 * ch), 9) * g * (118 / f) ** .3 * 1.25
        out.append(x + ring(n, 400, 2600, -.5) * .045 * (1 + .5 * ring(n, .1, 1.5)))
    return np.stack(out, 1)
def hall():
    """what a vaulted stone hall gives back. first the walls one by one, then all of them at once"""
    L = np.array([7., 4.4, 17.]); src = np.array([3.9, 1.5, 6.2]); ear = np.array([3.2, 1.6, 9.5]); n = N(2.6); out = np.zeros((n, 2)); c = 343.; bands = [(None, 180), (180, 360), (360, 720), (720, 1440), (1440, 2900), (2900, 5800), (5800, 11500)]; rt = np.array([2.7, 2.6, 2.3, 2.0, 1.55, 1.0, .5]); lose = 1 - np.exp(-.161 * L.prod() / (2 * (L[0] * L[1] + L[1] * L[2] + L[0] * L[2])) / rt); refl = np.sqrt(1 - np.clip(lose, 0, .9)); early = np.zeros((7, n, 2))
    for ix in range(-3, 4):
        for iy in range(-4, 5):
            for iz in range(-2, 3):
                k = abs(ix) + abs(iy) + abs(iz)
                if not 0 < k < 7: continue
                p = np.array([(ix * L[0] + (src[0] if ix % 2 == 0 else L[0] - src[0])), (iy * L[1] + (src[1] if iy % 2 == 0 else L[1] - src[1])), (iz * L[2] + (src[2] if iz % 2 == 0 else L[2] - src[2]))]); v = p - ear; r = np.linalg.norm(v); s = v[0] / r
                for e in (0, 1):
                    m = r / c + (-1 if e else 1) * s * .00035 * -1; i = N(m)
                    if i < n - 1: early[:, i, e] += refl ** k / r * (1 + (.55 if e else -.55) * s) * (1 if R.random() < .8 else -1) * U(.8, 1.1)
    t = np.arange(n) / SR; direct = 3.4 / c
    for b, (lo, hi) in enumerate(bands):
        for e in (0, 1): tail = R.normal(size=n) * 10 ** (-3 * t / rt[b]) * np.clip((t - direct) / .045, 0, 1) ** 1.5 * .017; y = early[b, :, e] + tail; out[:, e] += filt(y, lo, hi, 2)
    i = N((direct + .0005)); out = out[i:]; return out * np.clip((len(out) / SR - np.arange(len(out)) / SR) / .3, 0, 1)[:, None]

# ---------------------------------------------------------------- loudness, and out
_k = sg.butter(2, 60, 'high', fs=SR, output='sos')
def loud(x, win=.05):
    """the loudest moment, the way an ear weighs it"""
    y = sg.sosfilt(_k, x); y = y + .6 * filt(y, 1500, None, 1); w = N(win); return 10 * np.log10(np.convolve(y * y, np.ones(w) / w, 'same').max() + 1e-12)
def trim(x, lo=-62):
    a = np.abs(x); k = np.nonzero(a > a.max() * db(lo))[0]; x = x[max(k[0] - 8, 0):k[-1] + 200].copy(); m = min(400, len(x)); x[-m:] *= np.linspace(1, 0, m); x[:16] *= np.linspace(0, 1, 16); return x
def mp3(path, x, rate): 
    x = np.asarray(x, np.float32); ch = 1 if x.ndim == 1 else x.shape[1]; p = subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'f32le', '-ar', str(SR), '-ac', str(ch), '-i', '-', '-c:a', 'libmp3lame', '-b:a', f'{rate}k', '-map_metadata', '-1', path], input=x.tobytes(), check=True)
if __name__ == '__main__':
    out = sys.argv[1]; only = sys.argv[2].split(',') if len(sys.argv) > 2 else None; GAP = N(.06); parts = [np.zeros(N(.2))]; parts[0][N(.1)] = .9; pos = len(parts[0]); table = {}; rep = []
    for name, (L, level) in BANK.items():
        if only and name not in only: continue
        table[name] = []; was = R.bit_generator.state
        if name in LATE: R.bit_generator.state = np.random.default_rng(LATE[name]).bit_generator.state
        for f, i in L:
            x = trim(f(i)); g = db(level - loud(x)); x = x * g; pk = np.abs(x).max()
            if pk > .97: x = np.tanh(x / pk * 1.35) / np.tanh(1.35) * .97
            rep.append((name, i, round(len(x) / SR, 2), round(20 * np.log10(pk), 1), round(float((np.abs(np.fft.rfft(x)) ** 2 @ np.fft.rfftfreq(len(x), 1 / SR)) / (np.abs(np.fft.rfft(x)) ** 2).sum())))); table[name].append([round(pos / SR, 4), round(len(x) / SR, 4)]); parts += [x, np.zeros(GAP)]; pos += len(x) + GAP
        if name in LATE: R.bit_generator.state = was
    allx = np.concatenate(parts + [np.zeros(N(.2))]); np.save(f'{out}/sfx.npy', allx.astype(np.float32)); mp3(f'{out}/sfx.mp3', allx, 96)
    if not only:
        for name, x, lv, br in (('saw', saw_loop(), -20, 96), ('fire', fire_loop(), -22, 96), ('wind', wind_loop(), -26, 128)):
            m = x if x.ndim == 1 else x.mean(1); x = x * db(lv - (10 * np.log10((sg.sosfilt(_k, m) ** 2).mean()))); x = np.clip(x, -.97, .97); n = len(x); mark = np.zeros((N(.2),) + x.shape[1:]); mark[N(.1)] = .9; mp3(f'{out}/{name}.mp3', np.concatenate([mark, x[-N(.3):], x, x[:N(.6)]]), br); table['~' + name] = [.5, round(n / SR, 5)]; np.save(f'{out}/{name}.npy', x.astype(np.float32))
        h = hall(); h = h / np.sqrt((h ** 2).sum(0).mean()); np.save(f'{out}/hall.npy', h.astype(np.float32)); mp3(f'{out}/hall.mp3', h / np.abs(h).max() * .9, 128)
    json.dump(table, open(f'{out}/sfx.json', 'w'), separators=(',', ':')); print(round(len(allx) / SR, 1), 'seconds of takes'); [print(*r) for r in rep]
