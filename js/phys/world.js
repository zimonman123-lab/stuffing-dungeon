// Collision. Triangles live in a uniform grid; doors and buttons are oriented boxes that turn into triangles on demand.
// Nothing here allocates while the game runs.
import * as THREE from 'three';

// grip: hands stick at any angle. mu: how well a hand holds when pushed against a steep surface. snd: what it sounds like
export const SURF = {
  hard: { mu: .9, snd: 'hard' }, wall: { mu: .85, snd: 'wall' }, carpet: { mu: 3, snd: 'carpet', grip: 1 }, tile: { mu: .45, snd: 'tile' }, glass: { mu: .3, snd: 'glass' }, wood: { mu: 1.4, snd: 'wood', grip: 1 },
  foam: { mu: 3, snd: 'foam', grip: 1 }, soil: { mu: 3, snd: 'soil', grip: 1 }, rock: { mu: 3, snd: 'rock', grip: 1 }, net: { mu: 9, snd: 'net', grip: 1, climb: 1 }, rope: { mu: 9, snd: 'rope', grip: 1, climb: 1 }, rail: { mu: 3, snd: 'rail', grip: 1 },
  slick: { mu: .04, snd: 'foam', slip: 1 }, balls: { mu: 3, snd: 'balls' }, tilec: { mu: .8, snd: 'ceil' },
};
export const SNAMES = Object.keys(SURF); const SID = Object.fromEntries(SNAMES.map((n, i) => [n, i]));
const PROP = SNAMES.map(n => SURF[n]); export const surfOf = i => PROP[i] || PROP[0];
const MAX = 6000;

class Grid {
  constructor(col, repeat = 0) {
    const { p, i, s, names } = col, n = this.n = i.length / 3; this.p = p; this.i = i; this.repeat = repeat; this.s = Uint8Array.from(s, k => SID[names[k]] ?? 0); this.nr = new Float32Array(n * 3); this.stamp = new Uint32Array(n); this.tick = 0;
    let x0 = 1e9, y0 = 1e9, z0 = 1e9, x1 = -1e9, y1 = -1e9, z1 = -1e9; for (let k = 0; k < p.length; k += 3) { x0 = Math.min(x0, p[k]); x1 = Math.max(x1, p[k]); y0 = Math.min(y0, p[k + 1]); y1 = Math.max(y1, p[k + 1]); z0 = Math.min(z0, p[k + 2]); z1 = Math.max(z1, p[k + 2]); }
    this.lo = [x0 - .01, y0 - .01, z0 - .01]; this.hi = [x1 + .01, y1 + .01, z1 + .01]; const ex = this.hi.map((h, a) => h - this.lo[a]); let c = 1; while (ex.reduce((m, e) => m * Math.ceil(e / c), 1) > 260000) c *= 1.25; this.c = c; const [nx, ny, nz] = this.dim = ex.map(e => Math.max(1, Math.ceil(e / c)));
    const cnt = new Uint32Array(nx * ny * nz + 1); let list;
    for (let pass = 0; pass < 2; pass++) {
      for (let t = 0; t < n; t++) {
        const a = i[t * 3] * 3, b = i[t * 3 + 1] * 3, d = i[t * 3 + 2] * 3; const ax = p[a], ay = p[a + 1], az = p[a + 2], bx = p[b], by = p[b + 1], bz = p[b + 2], dx = p[d], dy = p[d + 1], dz = p[d + 2];
        let ux = (by - ay) * (dz - az) - (bz - az) * (dy - ay), uy = (bz - az) * (dx - ax) - (bx - ax) * (dz - az), uz = (bx - ax) * (dy - ay) - (by - ay) * (dx - ax); const l = Math.hypot(ux, uy, uz) || 1; ux /= l; uy /= l; uz /= l; this.nr[t * 3] = ux; this.nr[t * 3 + 1] = uy; this.nr[t * 3 + 2] = uz;
        const f = (m, k) => Math.max(0, Math.min(this.dim[k] - 1, Math.floor((m - this.lo[k]) / c))); const i0 = f(Math.min(ax, bx, dx), 0), i1 = f(Math.max(ax, bx, dx), 0), j0 = f(Math.min(ay, by, dy), 1), j1 = f(Math.max(ay, by, dy), 1), k0 = f(Math.min(az, bz, dz), 2), k1 = f(Math.max(az, bz, dz), 2); const D = ux * ax + uy * ay + uz * az, R = (Math.abs(ux) + Math.abs(uy) + Math.abs(uz)) * c * .5 + .02;
        for (let y = j0; y <= j1; y++) for (let z = k0; z <= k1; z++) for (let x = i0; x <= i1; x++) {
          if (Math.abs(ux * (this.lo[0] + (x + .5) * c) + uy * (this.lo[1] + (y + .5) * c) + uz * (this.lo[2] + (z + .5) * c) - D) > R) continue; const q = x + nx * (z + nz * y); if (pass) list[--cnt[q]] = t; else cnt[q]++; }
      }
      if (!pass) { for (let q = 1; q < cnt.length; q++) cnt[q] += cnt[q - 1]; list = new Uint32Array(cnt[cnt.length - 1]); }
    }
    this.start = cnt; this.list = list;
  }
}

const _b = new THREE.Box3(), _v = new THREE.Vector3(), _w = new THREE.Vector3(), _q = new THREE.Quaternion();
const BF = [0, 1, 3, 0, 3, 2, 4, 6, 7, 4, 7, 5, 0, 4, 5, 0, 5, 1, 2, 3, 7, 2, 7, 6, 0, 2, 6, 0, 6, 4, 1, 5, 7, 1, 7, 3];

export class World {
  constructor() { this.grids = []; this.boxes = []; this.water = []; this.T = new Float32Array(MAX * 9); this.N = new Float32Array(MAX * 3); this.S = new Uint8Array(MAX); this.B = new Int16Array(MAX); this.nt = 0; this.cp = [0, 0, 0]; this.hit = { t: 0, p: new THREE.Vector3(), n: new THREE.Vector3(), s: 0, box: null }; this.cs = Array.from({ length: 12 }, () => ({ n: new THREE.Vector3(), p: new THREE.Vector3(), d: 0, s: 0, box: null })); this.nc = 0; this.kill = -80; }
  add(col, repeat = 0) { const g = new Grid(col, repeat); this.grids.push(g); return g; }
  clear() { this.grids.length = this.boxes.length = this.water.length = 0; this.kill = -80; }
  addBox(p, h, surf = 'hard', q = null, extra = {}) { const b = { p: p.clone(), h: [...h], q: q ? q.clone() : new THREE.Quaternion(), s: SID[surf] ?? 0, on: true, ...extra }; this.boxes.push(b); return b; }
  // every triangle near a box of space, copied into flat arrays
  gather(x0, y0, z0, x1, y1, z1) {
    let n = 0; const T = this.T, N = this.N, S = this.S;
    for (const g of this.grids) {
      const [lx, ly, lz] = g.lo, [hx, hy, hz] = g.hi, c = g.c, [nx, ny, nz] = g.dim; const H = g.repeat; let k0 = 0, k1 = 0; if (H) { k0 = Math.floor((y0 - hy) / H) + 1; k1 = Math.floor((y1 - ly) / H); }
      for (let k = k0; k <= k1; k++) { const oy = k * H, a0 = y0 - oy, a1 = y1 - oy; if (x1 < lx || x0 > hx || a1 < ly || a0 > hy || z1 < lz || z0 > hz) continue; const tick = ++g.tick;
        const i0 = Math.max(0, Math.floor((x0 - lx) / c)), i1 = Math.min(nx - 1, Math.floor((x1 - lx) / c)), j0 = Math.max(0, Math.floor((a0 - ly) / c)), j1 = Math.min(ny - 1, Math.floor((a1 - ly) / c)), q0 = Math.max(0, Math.floor((z0 - lz) / c)), q1 = Math.min(nz - 1, Math.floor((z1 - lz) / c));
        for (let y = j0; y <= j1; y++) for (let z = q0; z <= q1; z++) for (let x = i0; x <= i1; x++) { const q = x + nx * (z + nz * y);
          for (let e = g.start[q], E = g.start[q + 1] ?? g.list.length; e < E; e++) { const t = g.list[e]; if (g.stamp[t] === tick) continue; g.stamp[t] = tick; const P = g.p, a = g.i[t * 3] * 3, b = g.i[t * 3 + 1] * 3, d = g.i[t * 3 + 2] * 3;
            if (Math.max(P[a], P[b], P[d]) < x0 || Math.min(P[a], P[b], P[d]) > x1 || Math.max(P[a + 1], P[b + 1], P[d + 1]) < a0 || Math.min(P[a + 1], P[b + 1], P[d + 1]) > a1 || Math.max(P[a + 2], P[b + 2], P[d + 2]) < z0 || Math.min(P[a + 2], P[b + 2], P[d + 2]) > z1) continue; if (n >= MAX) break;
            const o = n * 9; T[o] = P[a]; T[o + 1] = P[a + 1] + oy; T[o + 2] = P[a + 2]; T[o + 3] = P[b]; T[o + 4] = P[b + 1] + oy; T[o + 5] = P[b + 2]; T[o + 6] = P[d]; T[o + 7] = P[d + 1] + oy; T[o + 8] = P[d + 2]; N[n * 3] = g.nr[t * 3]; N[n * 3 + 1] = g.nr[t * 3 + 1]; N[n * 3 + 2] = g.nr[t * 3 + 2]; S[n] = g.s[t]; this.B[n] = -1; n++; } } } }
    for (let bi = 0; bi < this.boxes.length; bi++) { const b = this.boxes[bi]; if (!b.on) continue; const R = Math.hypot(...b.h); if (b.p.x + R < x0 || b.p.x - R > x1 || b.p.y + R < y0 || b.p.y - R > y1 || b.p.z + R < z0 || b.p.z - R > z1 || n > MAX - 13) continue; const C = this.BC ||= new Float32Array(24);
      for (let k = 0; k < 8; k++) { _v.set(k & 4 ? b.h[0] : -b.h[0], k & 2 ? b.h[1] : -b.h[1], k & 1 ? b.h[2] : -b.h[2]).applyQuaternion(b.q).add(b.p); C[k * 3] = _v.x; C[k * 3 + 1] = _v.y; C[k * 3 + 2] = _v.z; }
      for (let t = 0; t < 12; t++) { const o = n * 9; for (let j = 0; j < 3; j++) for (let c = 0; c < 3; c++) T[o + j * 3 + c] = C[BF[t * 3 + j] * 3 + c]; const ux = T[o + 3] - T[o], uy = T[o + 4] - T[o + 1], uz = T[o + 5] - T[o + 2], vx = T[o + 6] - T[o], vy = T[o + 7] - T[o + 1], vz = T[o + 8] - T[o + 2]; const a = uy * vz - uz * vy, e = uz * vx - ux * vz, f = ux * vy - uy * vx, l = Math.hypot(a, e, f) || 1; N[n * 3] = a / l; N[n * 3 + 1] = e / l; N[n * 3 + 2] = f / l; S[n] = b.s; this.B[n] = bi; n++; } }
    this.nt = n; return n;
  }
  // closest point on gathered triangle t to a point; returns squared distance, writes this.cp
  near(t, px, py, pz) {
    const T = this.T, o = t * 9, ax = T[o], ay = T[o + 1], az = T[o + 2], abx = T[o + 3] - ax, aby = T[o + 4] - ay, abz = T[o + 5] - az, acx = T[o + 6] - ax, acy = T[o + 7] - ay, acz = T[o + 8] - az, apx = px - ax, apy = py - ay, apz = pz - az; let v = 0, w = 0;
    const d1 = abx * apx + aby * apy + abz * apz, d2 = acx * apx + acy * apy + acz * apz;
    if (d1 > 0 || d2 > 0) {
      const bpx = apx - abx, bpy = apy - aby, bpz = apz - abz, d3 = abx * bpx + aby * bpy + abz * bpz, d4 = acx * bpx + acy * bpy + acz * bpz;
      if (d3 >= 0 && d4 <= d3) v = 1; else { const vc = d1 * d4 - d3 * d2; if (vc <= 0 && d1 >= 0 && d3 <= 0) v = d1 / (d1 - d3); else {
        const cpx = apx - acx, cpy = apy - acy, cpz = apz - acz, d5 = abx * cpx + aby * cpy + abz * cpz, d6 = acx * cpx + acy * cpy + acz * cpz;
        if (d6 >= 0 && d5 <= d6) w = 1; else { const vb = d5 * d2 - d1 * d6; if (vb <= 0 && d2 >= 0 && d6 <= 0) w = d2 / (d2 - d6); else { const va = d3 * d6 - d5 * d4; if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) { w = (d4 - d3) / (d4 - d3 + (d5 - d6)); v = 1 - w; } else { const den = 1 / (va + vb + vc); v = vb * den; w = vc * den; } } } } } }
    const x = ax + abx * v + acx * w, y = ay + aby * v + acy * w, z = az + abz * v + acz * w; this.cp[0] = x; this.cp[1] = y; this.cp[2] = z; return (px - x) ** 2 + (py - y) ** 2 + (pz - z) ** 2;
  }
  // push a ball out of whatever is gathered. deepest contact first, so flat floors made of many triangles stay flat
  push(p, r, iter = 5) {
    let any = 0; for (let k = 0; k < iter; k++) { let best = r * r, bt = -1, bx, by, bz; for (let t = 0; t < this.nt; t++) { const d = this.near(t, p.x, p.y, p.z); if (d < best) { best = d; bt = t; bx = this.cp[0]; by = this.cp[1]; bz = this.cp[2]; } }
      if (bt < 0) break; const d = Math.sqrt(best); let nx, ny, nz; if (d > 1e-5) { nx = (p.x - bx) / d; ny = (p.y - by) / d; nz = (p.z - bz) / d; } else { nx = this.N[bt * 3]; ny = this.N[bt * 3 + 1]; nz = this.N[bt * 3 + 2]; }
      const e = r - d + 1e-4; p.x += nx * e; p.y += ny * e; p.z += nz * e; any++; if (this.nc < this.cs.length) { const c = this.cs[this.nc++]; c.n.set(nx, ny, nz); c.p.set(bx, by, bz); c.d = e; c.s = this.S[bt]; c.box = this.B[bt] >= 0 ? this.boxes[this.B[bt]] : null; } }
    return any; }
  // several balls on one body, moved together. balls: [[dx,dy,dz,r]]. contacts end up in this.cs[0..nc)
  move(p, d, balls) {
    this.nc = 0; const L = d.length(); let rm = 1e9, ext = 0; for (const b of balls) { rm = Math.min(rm, b[3]); ext = Math.max(ext, Math.hypot(b[0], b[1], b[2]) + b[3]); } const m = ext + L + .1; this.gather(p.x - m, p.y - m, p.z - m, p.x + m, p.y + m, p.z + m); const n = Math.max(1, Math.ceil(L / (rm * .55)));
    for (let k = 0; k < n; k++) { p.x += d.x / n; p.y += d.y / n; p.z += d.z / n; for (let q = 0; q < 2; q++) { let hit = 0; for (const b of balls) { _w.set(p.x + b[0], p.y + b[1], p.z + b[2]); if (this.push(_w, b[3], 4)) { p.set(_w.x - b[0], _w.y - b[1], _w.z - b[2]); hit = 1; } } if (!hit) break; } if (this.nc > 8 && k < n - 1) this.nc = 8; }
    return this.nc; }
  // move a small ball toward a target and stop at the first thing it meets. returns contact or null; p ends up touching
  sweep(p, to, r) {
    const dx = to.x - p.x, dy = to.y - p.y, dz = to.z - p.z, L = Math.hypot(dx, dy, dz); this.gather(Math.min(p.x, to.x) - r - .03, Math.min(p.y, to.y) - r - .03, Math.min(p.z, to.z) - r - .03, Math.max(p.x, to.x) + r + .03, Math.max(p.y, to.y) + r + .03, Math.max(p.z, to.z) + r + .03); if (!this.nt) { p.copy(to); return null; }
    const n = Math.max(1, Math.ceil(L / (r * .5))); for (let k = 1; k <= n; k++) { p.x += dx / n; p.y += dy / n; p.z += dz / n; this.nc = 0; if (this.push(p, r, 5)) { let c = this.cs[0]; for (let i = 1; i < this.nc; i++) if (this.cs[i].d > c.d) c = this.cs[i]; return c; } } return null; }
  // nearest surface point within R. want: optional filter on surface properties
  closest(p, R, want) {
    this.gather(p.x - R, p.y - R, p.z - R, p.x + R, p.y + R, p.z + R); let best = R * R, bt = -1; const h = this.hit; for (let t = 0; t < this.nt; t++) { if (want && !want(PROP[this.S[t]])) continue; const d = this.near(t, p.x, p.y, p.z); if (d < best) { best = d; bt = t; h.p.set(...this.cp); } }
    if (bt < 0) return null; h.t = Math.sqrt(best); h.s = this.S[bt]; h.n.copy(p).sub(h.p); if (h.t > 1e-4) h.n.multiplyScalar(1 / h.t); else h.n.set(this.N[bt * 3], this.N[bt * 3 + 1], this.N[bt * 3 + 2]); h.box = this.B[bt] >= 0 ? this.boxes[this.B[bt]] : null; return h; }
  ray(o, d, max = 50, want) {
    const step = 4, h = this.hit; h.t = max; let found = -1; let n0 = new THREE.Vector3();
    for (let s = 0; s < max && found < 0; s += step) { const e = Math.min(max, s + step), x0 = o.x + d.x * s, x1 = o.x + d.x * e, y0 = o.y + d.y * s, y1 = o.y + d.y * e, z0 = o.z + d.z * s, z1 = o.z + d.z * e; this.gather(Math.min(x0, x1) - .01, Math.min(y0, y1) - .01, Math.min(z0, z1) - .01, Math.max(x0, x1) + .01, Math.max(y0, y1) + .01, Math.max(z0, z1) + .01); const T = this.T;
      for (let t = 0; t < this.nt; t++) { if (want && !want(PROP[this.S[t]])) continue; const q = t * 9, ax = T[q], ay = T[q + 1], az = T[q + 2], e1x = T[q + 3] - ax, e1y = T[q + 4] - ay, e1z = T[q + 5] - az, e2x = T[q + 6] - ax, e2y = T[q + 7] - ay, e2z = T[q + 8] - az; const px = d.y * e2z - d.z * e2y, py = d.z * e2x - d.x * e2z, pz = d.x * e2y - d.y * e2x, det = e1x * px + e1y * py + e1z * pz; if (Math.abs(det) < 1e-9) continue; const inv = 1 / det, tx = o.x - ax, ty = o.y - ay, tz = o.z - az, u = (tx * px + ty * py + tz * pz) * inv; if (u < -1e-5 || u > 1.00001) continue; const qx = ty * e1z - tz * e1y, qy = tz * e1x - tx * e1z, qz = tx * e1y - ty * e1x, v = (d.x * qx + d.y * qy + d.z * qz) * inv; if (v < -1e-5 || u + v > 1.00001) continue; const tt = (e2x * qx + e2y * qy + e2z * qz) * inv; if (tt > 1e-4 && tt < h.t) { h.t = tt; found = t; h.s = this.S[t]; h.box = this.B[t] >= 0 ? this.boxes[this.B[t]] : null; h.n.set(this.N[t * 3], this.N[t * 3 + 1], this.N[t * 3 + 2]); h.raw = h.n.y; } } if (found >= 0 && h.t > e) found = -1, h.t = max; }
    if (found < 0) return null; if (h.back = h.n.dot(d) > 0) h.n.negate(); h.p.copy(d).multiplyScalar(h.t).add(o); return h; }
  // is there room for a ball here
  free(p, r) { this.gather(p.x - r, p.y - r, p.z - r, p.x + r, p.y + r, p.z + r); const R = r * r; for (let t = 0; t < this.nt; t++) if (this.near(t, p.x, p.y, p.z) < R) return false; return true; }
  // height of the ground below, or null
  floor(p, max) { const h = this.ray(p, World.DOWN, max); return h ? h.p.y : null; }
  waterAt(p) { for (const w of this.water) if (p.x > w.lo[0] && p.x < w.hi[0] && p.z > w.lo[1] && p.z < w.hi[1] && p.y > (w.floor ?? -99)) return w; return null; }
}
World.DOWN = new THREE.Vector3(0, -1, 0);
