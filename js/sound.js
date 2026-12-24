// Plays the takes that workshop/sound.py worked out: from where they happen, dulled by distance, in a hall that answers.
import { LOW } from './common.js';
import { get } from './surface.js';
const rnd = (a, b) => a + Math.random() * (b - a), turn = (q, x, y, z) => { const a = 2 * (q.y * z - q.z * y), b = 2 * (q.z * x - q.x * z), c = 2 * (q.x * y - q.y * x); return [x + q.w * a + q.y * c - q.z * b, y + q.w * b + q.z * a - q.x * c, z + q.w * c + q.x * b - q.y * a]; };
// what each kind of floor sounds like: how much of an echo and how bright, how much draught, and the small noises that belong there
const PLACE = [
  { wet: 1, air: 5200, wind: 1, bits: ['drip', 'drip', 'drip', 'drip', 'chain', 'creak'] },
  { wet: .85, air: 7500, wind: .55, bits: ['blub', 'blub', 'drip', 'groan', 'chain', 'groan'] },
  { wet: .40, air: 3600, wind: .75, bits: ['creak', 'creak', 'creak', 'chain'] },
  { wet: .90, air: 3000, wind: .85, bits: ['groan', 'chain', 'drip', 'groan'] },
  { wet: .15, air: 1700, wind: .35, bits: ['creak', 'creak', 'squeak', 'creak'] }], TUNED = new Set(['floor', 'win', 'heal', 'buy', 'key', 'no']), LOUD = 1.35,
  // heavy things carry further
  REACH = { slam: .5, roar: .5, gate: .6, crack: .7, woof: .75, whoosh: .8, land: .8, die: .5 };
export class Sound {
  constructor() { this.vol = .8; this.music = true; this.last = {}; this.turn = {}; this.loops = {}; this.live = 0; this.E = [0, 0, 0]; this.at = 0; this.B = null; }
  // fetched and unpacked early, so the first knock is on time
  async load(base) {
    const C = self.OfflineAudioContext || self.webkitOfflineAudioContext; if (!C) return; const o = new C(1, 1, 48000), names = ['sfx', 'saw', 'fire', 'wind', 'hall'];
    try { const [T, ...b] = await Promise.all([get(`${base}/snd/sfx.json`, 'json'), ...names.map(async k => { const raw = await get(`${base}/snd/${k}.mp3`, 'arrayBuffer'); return await new Promise((ok, no) => { const p = o.decodeAudioData(raw, ok, no); p?.catch?.(() => { }); }); })]); this.T = T; this.B = Object.fromEntries(names.map((k, i) => [k, b[i]]));
      // every file starts with a tick at a tenth of a second. where it ended up tells how much this browser's decoder shifted things
      this.lag = {}; for (const k of names.slice(0, 4)) { const x = this.B[k].getChannelData(0), r = this.B[k].sampleRate; let m = 0, at = r * .1; for (let i = 0; i < r * .19; i++) { const a = Math.abs(x[i]); if (a > m) { m = a; at = i; } } this.lag[k] = at / r - .1; } this.B.torch = this.B.fire; this.lag.torch = this.lag.fire; T['~torch'] = T['~fire']; if (this.c) this.wire(); } catch (e) { console.warn('playing without sound:', e); this.B = null; } }
  unlock() { if (this.c) { if (this.c.state === 'suspended') this.c.resume(); return; } const C = self.AudioContext || self.webkitAudioContext; if (!C) return; try { this.c = new C({ sampleRate: 48000 }); } catch { this.c = new C(); } if (this.B) this.wire(); }
  wire() {
    const c = this.c; if (this.out) return; const k = c.createDynamicsCompressor(); k.threshold.value = -14; k.ratio.value = 8; k.attack.value = .003; k.release.value = .22; this.out = c.createGain(); this.out.gain.value = this.vol * LOUD; this.out.connect(k); k.connect(c.destination);
    let h = this.B.hall; if (h.sampleRate !== c.sampleRate) { const q = h.sampleRate / c.sampleRate, n = c.createBuffer(h.numberOfChannels, Math.floor(h.length / q) - 1, c.sampleRate); for (let ch = 0; ch < h.numberOfChannels; ch++) { const x = h.getChannelData(ch), y = n.getChannelData(ch); for (let i = 0; i < y.length; i++) { const f = i * q, j = f | 0; y[i] = x[j] + (x[j + 1] - x[j]) * (f - j); } } h = n; }
    this.verb = c.createConvolver(); this.verb.buffer = h; this.vf = c.createBiquadFilter(); this.vf.type = 'lowpass'; this.vf.Q.value = .3; this.vg = c.createGain(); this.verb.connect(this.vf); this.vf.connect(this.vg); this.vg.connect(this.out); for (const n of ['saw', 'fire', 'torch']) this.loops[n] = this.loop(n, true); this.loops.wind = this.loop('wind', false); this.nextNote = c.currentTime + 4; this.nextBit = c.currentTime + 3; this.step = 0; this.ears = this.ears; this.room(this.at); }
  // which floor, and how much air is in this room: a great hall answers longer and louder than a passage
  room(i, m3 = this.m3 || 160) { this.at = i; this.m3 = m3; if (!this.out) return; const p = PLACE[i % 5], t = this.c.currentTime, big = Math.max(.55, Math.min(1.5, 1 + .28 * Math.log2(m3 / 200))); this.vg.gain.setTargetAtTime(p.wet * 1.5 * big, t, .3); this.vf.frequency.setTargetAtTime(p.air, t, .3); this.loops.wind.g.gain.setTargetAtTime(p.wind * .8, t, 1.2); }
  // with a headset on, every sound goes through a pair of modelled ears
  set ears(v) { this.hrtf = v; for (const l of Object.values(this.loops)) if (l.p) l.p.panningModel = v || !LOW ? 'HRTF' : 'equalpower'; }
  get ears() { return this.hrtf; }
  panner() { const p = this.c.createPanner(); p.panningModel = this.hrtf || !LOW ? 'HRTF' : 'equalpower'; p.distanceModel = 'linear'; p.rolloffFactor = 0; return p; }
  loop(k, here) { const c = this.c, s = c.createBufferSource(), g = c.createGain(), [a, d] = this.T['~' + k], o = this.lag[k]; s.buffer = this.B[k]; s.loop = true; s.loopStart = a + o; s.loopEnd = a + o + d; g.gain.value = 0; s.connect(g); let p = null, f = null; if (here) { f = c.createBiquadFilter(); f.type = 'lowpass'; f.Q.value = .3; f.frequency.value = 18000; p = this.panner(); g.connect(f); f.connect(p); p.connect(this.out); const w = c.createGain(); w.gain.value = .22; f.connect(w); w.connect(this.verb); } else g.connect(this.out); s.start(0, a + o + Math.random() * d); return { s, g, p, f, n: 0, shut: false }; }
  put(n, x, y, z, slow) { if (n.positionX) { const t = this.c.currentTime; if (slow) { n.positionX.setTargetAtTime(x, t, .04); n.positionY.setTargetAtTime(y, t, .04); n.positionZ.setTargetAtTime(z, t, .04); } else { n.positionX.value = x; n.positionY.value = y; n.positionZ.value = z; } } else n.setPosition(x, y, z); }
  set volume(v) { this.vol = v; this.level(); }
  // a menu is up: everything goes on, behind a door
  quiet(on) { if (on !== this.hush) { this.hush = on; this.level(); } }
  level() { if (this.out) this.out.gain.setTargetAtTime(this.vol * LOUD * (this.hush ? .22 : 1), this.c.currentTime, .08); }
  sleep(on) { if (this.c && this.c.state !== 'closed') on ? this.c.suspend() : this.c.resume(); }
  listen(p, yaw, q) { this.E = [p.x, p.y, p.z]; if (!this.out) return; const l = this.c.listener, F = q ? turn(q, 0, 0, -1) : [-Math.sin(yaw), 0, -Math.cos(yaw)], N = q ? turn(q, 0, 1, 0) : [0, 1, 0]; this.put(l, p.x, p.y, p.z); if (l.forwardX) { l.forwardX.value = F[0]; l.forwardY.value = F[1]; l.forwardZ.value = F[2]; l.upX.value = N[0]; l.upY.value = N[1]; l.upZ.value = N[2]; } else l.setOrientation(...F, ...N); }
  // stone in the way? then only the low part comes through, and what leaks round the corner
  shut(p, d) { return d > 1.7 && this.ray ? this.ray(p, d) : false; }
  far(p) { return p ? Math.hypot(p.x - this.E[0], p.y - this.E[1], p.z - this.E[2]) : 0; }
  mix(k, p, v) { const l = this.loops[k]; if (!l) return; const d = this.far(p), t = this.c.currentTime; if (p && l.n-- <= 0) { l.n = 7; l.shut = this.shut(p, d); } l.g.gain.setTargetAtTime(p ? v * (l.shut ? .55 : 1) / (1 + d * .16 + d * d * .05) : 0, t, .09); if (p) { this.put(l.p, p.x, p.y, p.z, true); l.f.frequency.setTargetAtTime(l.shut ? 620 : Math.max(900, 20000 * Math.exp(-d / 9)), t, .1); } }
  // name, where, how hard, and how high
  play(name, p, k = 1, high = 1) { const c = this.c; if (!this.out || c.state !== 'running') return; const t = c.currentTime; if (t - (this.last[name] ?? -9) < .035) return; const d = this.far(p), e = d * (REACH[name] || 1); let g = 1 / (1 + e * .12 + e * e * .03); if (g < .03) return; this.last[name] = t; const shut = p ? this.shut(p, d) : false; if (shut) g *= .55;
    // toys talk in squeaks
    if (name === 'babble') { let at = t; for (let i = 0, n = 3 + Math.random() * 4 | 0; i < n; i++) { this.take('squeak', at, g * k * rnd(.35, .8), p, d, high * rnd(.8, 1.45), g, shut); at += rnd(.09, .19); } return; }
    this.take(name, t, g * k * rnd(.86, 1.12), p, d, TUNED.has(name) ? high : high * rnd(.95, 1.05), g, shut, name === 'floor' || name === 'win' ? .16 : .42); }
  take(name, at, vol, p, d, rate, g, shut, wet = .42) { const T = this.T[name], c = this.c; if (!T || this.live > (LOW ? 18 : 34) && vol < .5) return; let i = Math.random() * T.length | 0; if (T.length > 1 && i === this.turn[name]) i = (i + 1) % T.length; this.turn[name] = i; const [a, len] = T[i], s = c.createBufferSource(), v = c.createGain(), w = c.createGain(), used = [s, v, w]; s.buffer = this.B.sfx; s.playbackRate.value = rate; v.gain.value = vol; s.connect(v); let o = v; if (d > 4 || shut) { const f = c.createBiquadFilter(); f.type = 'lowpass'; f.Q.value = .3; f.frequency.value = Math.max(700, 20000 * Math.exp(-d / 9)) * (shut ? .12 : 1) + (shut ? 300 : 0); o.connect(f); used.push(o = f); }
    // the echo fades with distance more slowly than the sound itself: that is how you hear how far off something is
    w.gain.value = Math.min(2.4, wet / Math.sqrt(g)); o.connect(w); w.connect(this.verb); if (p && d > .4) { const n = this.panner(); this.put(n, p.x, p.y, p.z); o.connect(n); n.connect(this.out); used.push(n); } else o.connect(this.out); this.live++; s.onended = () => { this.live--; for (const n of used) n.disconnect(); }; s.start(at, a + this.lag.sfx, len + .02); }
  // water, chains, old wood, and a music box that somebody left on. slow, minor, with holes in it
  tick(calm) { const c = this.c; if (!this.out || c.state !== 'running') return; const t = c.currentTime; if (t > this.nextBit) { const P = PLACE[this.at % 5], k = P.bits[Math.random() * P.bits.length | 0], a = rnd(0, 6.283), r = rnd(4, 13), p = { x: this.E[0] + Math.sin(a) * r, y: this.E[1] + rnd(-1, 2.5), z: this.E[2] + Math.cos(a) * r }; this.take(k, t, rnd(.35, 1) * (k === 'squeak' ? .3 : 1), p, r, rnd(.85, 1.15), .3, false, .75); this.nextBit = t + (k === 'drip' && Math.random() < .5 ? rnd(.4, 1.6) : rnd(1.6, 7)); }
    if (this.nextNote < t) this.nextNote = t + .3; if (!this.music) return; while (this.nextNote < t + .2) { const S = [0, 3, 7, 8, 7, 3, 2, 0, -4, 0, 3, 5, 3, 2, -1, -5], i = this.step++, n = S[i % 16] + ((i >> 4) % 4 === 3 ? -2 : 0); if (Math.random() < (calm ? .62 : .85)) { const f = 880 * Math.pow(2, n / 12) * (1 + .003 * Math.sin(this.nextNote * 5.1)), T = this.T.tine, [a, len] = T[1], s = c.createBufferSource(), v = c.createGain(), w = c.createGain(); s.buffer = this.B.sfx; s.playbackRate.value = f / 880; v.gain.value = rnd(.065, .11); w.gain.value = 1.4; s.connect(v); v.connect(this.out); v.connect(w); w.connect(this.verb); s.onended = () => { v.disconnect(); w.disconnect(); }; s.start(this.nextNote, a + this.lag.sfx, len); } this.nextNote += (calm ? .52 : .25) * (i % 2 ? 1.12 : .88); } }
}
