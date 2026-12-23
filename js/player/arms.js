// Arm-swing body for headsets. Your hands are two small balls. When one touches something, it stays and you move instead.
// Everything is in metres and seconds; the caller supplies head and hands in tracking space.
import * as THREE from 'three';
import { surfOf } from '../phys/world.js';

const V = (x = 0, y = 0, z = 0) => new THREE.Vector3(x, y, z), Q = () => new THREE.Quaternion(), UP = V(0, 1, 0); const clamp = THREE.MathUtils.clamp;
export const HAND_R = .055, REST = .80;                          // resting eye height above the ground: a gorilla on all fours
// how high its hands hold it up, how far they go from the shoulder, how much longer they may be than yours, and how far a hand may be from where it is held before it slips
export const GORILLA = { rest: REST, far: 1.25, cap: 2.4, slip: 1 }, MONSTER = { rest: 1.10, far: 1.56, cap: 3.3, slip: 1.4 };
const BALLS = [[0, 0, 0, .16], [0, -.27, 0, .22], [0, -.55, 0, .25]];

export class ArmBody {
  constructor(world) {
    this.W = world; this.rig = V(); this.yaw = 0; this.v = V(); this.head = V(); this.hq = Q(); this.first = true; this.g = 11.2; this.scale = 1.3; this.drop = .62; this.auto = true; this.R = Q(); this.chest = 0; this.grounded = false; this.water = null; this.sub = 0; this.air = 0; this.ev = []; this.hist = Array.from({ length: 24 }, () => ({ v: V(), t: -9 })); this.hi = 0; this.t = 0; this.free = 0; this.speedMul = 1; this.maxV = 9.2; this.stick = V(); this.ln = V(0, 1, 0); this.still = 0; this.frozen = false; this.as = GORILLA;
    this.hands = [-1, 1].map(side => ({ side, p: V(), t: V(), q: Q(), lp: V(), n: V(0, 1, 0), s: 0, touch: false, hold: null, slip: false, sh: V(), wet: false, vel: V(), grip: 0, trig: 0, ok: false, gripped: false, was: false, ct: 0, skip: false, tPrev: V(), prop: null }));
  }
  place(p, yaw) { this.first = true; this.at = p.clone(); this.yaw0 = yaw; this.v.set(0, 0, 0); for (const h of this.hands) { h.touch = false; h.hold = null; } }
  turn(a) { const h = this.head.clone(); this.yaw += a; this.rig.sub(h).applyAxisAngle(UP, a).add(h); this.v.applyAxisAngle(UP, a); this.chest += a; for (const k of this.hands) { k.p.sub(h).applyAxisAngle(UP, a).add(h); if (k.touch || k.hold) { k.touch = false; k.hold = null; } } }
  // hands move as if your arms were longer, measured from the shoulder
  reach(h, o, q) { const s = h.sh; s.set(h.side * .17, -.21, .04).applyAxisAngle(UP, this.chest); s.add(this.head); o.copy(h.lp).applyQuaternion(this.R).add(this.rig).sub(s).multiplyScalar(this.scale); const L = o.length(), M = this.as.far; if (L > M) o.multiplyScalar(M / L); return o.add(s); }
  peak() { let sx = 0, sy = 0, sz = 0, w = 0, m = 0; for (const e of this.hist) if (this.t - e.t < .11) { const l = e.v.length(); m = Math.max(m, l); sx += e.v.x * l; sy += e.v.y * l; sz += e.v.z * l; w += l; } _pk.set(sx, sy, sz); if (w > 0) _pk.multiplyScalar(1 / w); _pk.max = m; return _pk; }
  // throw the body with what the hands did. only counts when they pushed it off something, never when they caught it
  launch(n) { const a = this.peak(), l = a.length(); if (l < .35 || a.dot(n) < -.15 * l) return false; const k = (1.16 + .62 * THREE.MathUtils.smoothstep(l, 1.3, 4.2)) * this.speedMul, s = Math.min(l * k, this.maxV); this.v.copy(a).multiplyScalar(s / l); if (s > 3.2) this.ev.push({ type: 'leap', v: s }); return true; }
  step(dt, H, hs) {
    const W = this.W; this.t += dt; this.ev.length = 0; this.R.setFromAxisAngle(UP, this.yaw);
    if (this.first) { const y = yawOf(H.q); this.yaw = this.yaw0 - y; this.R.setFromAxisAngle(UP, this.yaw); this.rig.copy(H.p).applyQuaternion(this.R).negate().add(this.at); this.head.copy(this.at); this.chest = this.yaw0; }
    this.hq.copy(this.R).multiply(H.q); const hy = yawOf(this.hq); let dy = hy - this.chest; dy = Math.atan2(Math.sin(dy), Math.cos(dy)); this.chest += dy * (1 - Math.exp(-dt * 3)) * (Math.abs(dy) > .15 ? 1 : .2);
    // your real head may lean anywhere except through a wall
    _a.copy(H.p).applyQuaternion(this.R).add(this.rig); if (!this.first) { _b.copy(_a).sub(this.head); if (_b.lengthSq() < 1) W.move(this.head, _b, BALLS); this.rig.add(this.head).sub(_a); } else this.head.copy(_a);
    for (let i = 0; i < 2; i++) { const h = this.hands[i], s = hs[i]; h.ok = !!s?.ok; if (s?.ok) { h.lp.copy(s.p); h.q.copy(this.R).multiply(s.q); h.grip = s.grip || 0; h.trig = s.trig || 0; } this.reach(h, h.t); if (this.first) { h.p.copy(this.head); W.sweep(h.p, h.t, HAND_R); h.tPrev.copy(h.t); } }
    this.first = false; if (this.frozen) { for (const h of this.hands) { W.sweep(h.p, h.t, HAND_R); h.tPrev.copy(h.t); } this.v.set(0, 0, 0); return; }
    // water
    const w = this.water = W.waterAt(this.head), was = this.sub; this.sub = w ? clamp((w.y - (this.head.y - .62)) / .55, 0, 1) : 0; if (this.sub > .3 && was <= .3 && this.v.y < -1.2) this.ev.push({ type: 'splash', v: -this.v.y });
    this.v.y -= this.g * (1 - this.sub * 1.03) * dt; if (this.sub > 0) { this.v.multiplyScalar(Math.exp(-dt * (.75 * this.sub + .10 * this.sub * this.v.length()))); }
    for (const h of this.hands) { h.vel.copy(h.t).sub(h.tPrev).multiplyScalar(1 / dt); if (h.vel.length() > Math.max(11, .24 / dt) * this.as.slip) { h.vel.set(0, 0, 0); if (!h.hold) { h.gone = h.touch; h.touch = false; h.p.copy(h.sh); W.sweep(h.p, h.t, HAND_R); h.skip = true; } }      // tracking hiccup, not a punch
      const wet = w && h.t.y < w.y; if (wet && !h.wet && h.vel.y < -1) this.ev.push({ type: 'dip', v: -h.vel.y, p: h.t }); h.wet = !!wet; if (wet && !h.touch && !h.hold && this.sub > .2) { const s = h.vel.length(); if (s > .35) { const palm = Math.abs(_a.set(0, 1, 0).applyQuaternion(h.q).dot(h.vel) / s); this.v.addScaledVector(h.vel, -Math.min(s, 6) * dt * (.42 + .75 * palm) * this.speedMul); if (s > 1.6) this.ev.push({ type: 'stroke', v: s, side: h.side, p: h.t }); } } }
    // hands: where the body would carry them if nothing were in the way
    _d.copy(this.v).multiplyScalar(dt); let n = 0, vw = 0; _m.set(0, 0, 0); _vp.set(0, 0, 0); _nn.set(0, 0, 0); this.free = Math.max(0, this.free - dt);
    for (const h of this.hands) { h.was = h.touch || !!h.hold || !!h.gone; h.gone = false; _t.copy(h.t).add(_d); this.grab(h); if (h.skip) { h.skip = false; continue; } if (h.ok && this.contact(h, _t, dt)) { const w = clamp(h.ct / .05, .02, 1); _m.addScaledVector(_t.negate().add(h.p), w); if (h.ct > 0) { _vp.addScaledVector(h.vel, (h.slip ? -.4 : -1) * w); vw += w; } _nn.addScaledVector(h.n, w); n += w; h.ct += dt; } else h.ct = 0; }
    const D = _c.copy(_d); if (n) { _m.multiplyScalar(1 / n); if (vw) _vp.multiplyScalar(1 / vw); _nn.normalize(); this.ln.copy(_nn); D.add(_m); const lim = (_vp.length() + 3.2) * dt; if (D.length() > lim) D.setLength(lim); } if (this.stick.lengthSq()) { D.addScaledVector(this.stick, dt * (this.sub > .3 ? 1.6 : 1)); for (const h of this.hands) if (h.touch && !h.hold) h.p.addScaledVector(this.stick, dt); }
    if (D.length() > .6) D.setLength(.6); _p.copy(this.head); const nc = W.move(this.head, D, BALLS); _p.sub(this.head).negate(); this.rig.add(_p); this.grounded = false; let hitV = 0;
    for (let i = 0; i < nc; i++) { const c = W.cs[i]; if (c.n.y > .55) this.grounded = true; const e = this.v.dot(c.n); if (e < 0) { hitV = Math.max(hitV, -e); if (!n) this.v.addScaledVector(c.n, -e); this.gs = c.s; } }
    if (hitV > 3 && !n) this.ev.push({ type: 'land', v: hitV, s: this.gs }); const slip = surfOf(this.gs || 0).slip;
    if (n) { this.v.copy(_p).addScaledVector(this.stick, -dt).multiplyScalar(1 / dt); if (this.v.lengthSq() > _vp.lengthSq()) this.v.setLength(_vp.length()); if (vw) { const e = this.hist[this.hi++ % 24]; e.v.copy(this.v); e.t = this.t; } this.air = 0;
      // letting the hands slow down should not eat the jump
      const pk = this.peak(); if (pk.max > 2.7 && this.v.length() < pk.max * .52 && pk.dot(_nn) > .25 * pk.length() && !this.hands.some(h => h.hold)) { this.launch(_nn); this.free = .13; for (const h of this.hands) h.touch = false; for (const q of this.hist) q.t = -9; } }
    else { if (this.hands.some(h => h.was)) { this.launch(this.ln); for (const q of this.hist) q.t = -9; } if (this.grounded && !slip) { const f = Math.exp(-dt * 6); this.v.x *= f; this.v.z *= f; } this.air = this.grounded ? 0 : this.air + dt; }
    if (this.v.length() > 24) this.v.setLength(24);
    for (const h of this.hands) { this.reach(h, h.t); h.tPrev.copy(h.t); if (h.touch || h.hold) { if (h.p.distanceTo(h.t) > (h.hold ? 1.1 : .62) * this.as.slip) { h.touch = false; h.hold = null; h.p.copy(h.sh); W.sweep(h.p, h.t, HAND_R); } } else { if (h.p.distanceTo(h.t) > 1.5 * this.as.slip) h.p.copy(h.sh); W.sweep(h.p, h.t, HAND_R); } }
    this.calibrate(dt);
  }
  grab(h) {
    const want = h.grip > .55 || (h.gripped && h.grip > .35); if (!want) { h.gripped = false; h.hold = null; return; } if (h.gripped || h.prop) return; h.gripped = true; const c = this.W.closest(h.p, h.touch ? HAND_R + .05 : .13, s => s.grip); if (!c) return;
    h.hold = { box: c.box, l: V() }; h.n.copy(c.n); h.s = c.s; if (c.box) h.hold.l.copy(h.p).sub(c.box.p).applyQuaternion(_q.copy(c.box.q).invert()); this.ev.push({ type: 'grab', side: h.side, s: c.s, p: h.p, v: 1 }); }
  contact(h, T, dt) {
    const W = this.W; if (h.hold) { const b = h.hold.box; if (b) h.p.copy(h.hold.l).applyQuaternion(b.q).add(b.p); h.touch = true; return true; }
    if (this.free > 0) { h.touch = false; W.sweep(h.p, T, HAND_R); return false; }
    if (h.touch) { const dn = (h.p.x - T.x) * h.n.x + (h.p.y - T.y) * h.n.y + (h.p.z - T.z) * h.n.z; if (dn > -.004) {
      const S = surfOf(h.s); _e.copy(T).sub(h.p).addScaledVector(h.n, dn); const L = _e.length(), stick = h.n.y > .6 && !S.slip, max = stick ? 9 : S.mu * Math.max(dn, 0); h.slip = L > max + 1e-4;
      if (h.slip) { _e.multiplyScalar(1 - max / L); if (_e.length() > .25) _e.setLength(.25); h.p.add(_e).addScaledVector(h.n, -.006); W.gather(h.p.x - .2, h.p.y - .2, h.p.z - .2, h.p.x + .2, h.p.y + .2, h.p.z + .2); W.nc = 0; if (W.push(h.p, HAND_R, 5)) { const c = W.cs[0]; h.n.copy(c.n); h.s = c.s; h.box = c.box; } else { h.touch = false; return false; } }
      return true; } h.touch = false; }
    const c = W.sweep(h.p, T, HAND_R); if (!c) return false; h.touch = true; h.n.copy(c.n); h.s = c.s; h.box = c.box; const hit = -(h.vel.dot(c.n) + this.v.dot(c.n)); if (hit > .25) this.ev.push({ type: 'slap', side: h.side, s: c.s, p: h.p, n: h.n, v: hit, box: c.box }); return true; }
  // what the body looks like right now: head, wrists, fingers. same shape as the flat-screen body, so either can be recorded
  pose(o, dt = 1 / 72) {
    o.hp.copy(this.head); o.hq.copy(this.hq);
    this.hands.forEach((h, i) => { const q = h.vq ||= h.q.clone(), on = h.touch || h.hold, tq = _q3.copy(h.q); 
      // on a surface the palm lies flat with the fingers ahead, or up when it was pushed straight at a wall. not if the back of the hand is what touches, and not while a finger points
      if (on && !h.hold && !h.point) { const k = THREE.MathUtils.smoothstep(_a.set(0, 1, 0).applyQuaternion(h.q).dot(h.n), -.75, -.05) * .94, f = _e.set(h.side, 0, 0).applyQuaternion(h.q); f.addScaledVector(_t.set(0, 0, -1).applyQuaternion(h.q), clamp(-f.dot(h.n), 0, 1) * 1.3).addScaledVector(h.n, -f.dot(h.n)); f.addScaledVector(h.n, -f.dot(h.n)); if (k > 0 && f.lengthSq() > .02) { const x = _c.copy(f).normalize().multiplyScalar(h.side); tq.slerp(_q.setFromRotationMatrix(_M4.makeBasis(x, h.n, _d.crossVectors(x, h.n))), k); } }
      q.slerp(tq, 1 - Math.exp(-dt * 26));
      h.pl = (h.pl ?? 0) + ((on ? 1 : 0) - (h.pl ?? 0)) * (1 - Math.exp(-dt * 30)); const w = i ? o.rp : o.lp; w.copy(PALM_).multiply(_a.set(h.side, 1, 1)).applyQuaternion(q).negate().add(h.p).addScaledVector(h.n, -HAND_R * .75 * h.pl); (i ? o.rq : o.lq).copy(q);
      const g = Math.max(h.grip, h.hold ? .8 : 0), rest = on ? .02 : .16; const c = h.cu ||= [rest, rest, rest, rest, rest]; for (let f = 0; f < 5; f++) { const to = Math.max(rest, (f === 0 ? h.trig : f === 4 ? Math.max(g, h.trig) * .8 : g) * .86); c[f] += (to - c[f]) * (1 - Math.exp(-dt * 22)); } if (i) o.rc = c; else o.lc = c; }); return o; }
  // hanging hands must reach the ground, whoever is wearing the headset, standing or sitting
  calibrate(dt) {
    if (!this.auto || this.hands.some(h => !h.ok)) return; const y = Math.max(...this.hands.map(h => _a.copy(h.lp).applyQuaternion(this.R).add(this.rig).y - this.head.y)), d = clamp(-y, .36, .85); this.still = this.hands.every(h => h.vel.length() < .3) ? this.still + dt : 0;
    if (d > this.drop) this.drop += (d - this.drop) * Math.min(1, dt * 4); else if (this.still > 1 && this.air < .1) this.drop += (d - this.drop) * Math.min(1, dt * .9);      // arms at rest: that is as low as they go
    const want = clamp((this.as.rest - .21 + .09) / Math.max(this.drop - .21, .15), 1.1, this.as.cap), moving = !this.hands.some(h => h.touch || h.hold); if (moving || this.still > 1) this.scale += (want - this.scale) * Math.min(1, dt * (moving ? .9 : .5)); }
}
export const yawOf = q => { _e.set(0, 0, -1).applyQuaternion(q); if (Math.abs(_e.y) > .93) { const s = -Math.sign(_e.y); _e.set(0, s, 0).applyQuaternion(q).multiplyScalar(-1); _e.multiplyScalar(-1); } return Math.atan2(-_e.x, -_e.z); };
const _a = V(), _b = V(), _c = V(), _d = V(), _e = V(), _m = V(), _p = V(), _t = V(), _pk = V(), _vp = V(), _nn = V(), _q = Q(), _q3 = Q(), _M4 = new THREE.Matrix4(), PALM_ = V(.095, -.012, 0);
