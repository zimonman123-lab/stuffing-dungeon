// Stuffed animals. Each one is a single skin with bones, covered in shells of fur, plus its buttons and thread.
import * as THREE from 'three';
import { V, U, COMMON, VCOM, AMB, ambU, roomU, SHADOW, SPEC, shine, NOW, get } from './gfx.js';
const { clamp, lerp } = THREE.MathUtils;
export const TOYS = {}; let FURT = { value: null }, LOWQ = false;

// hairs: points spread through a cube. Where the skin cuts through the cube, each point is one hair
function hairs(n = 56, c = 9) { const D = new Uint8Array(n * n * n * 2), px = [], R = () => Math.random(); for (let i = 0; i < c * c * c; i++) px.push(R(), R(), R(), R()); const k = c / n; let o = 0; for (let z = 0; z < n; z++) for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { const X = (x + .5) * k, Y = (y + .5) * k, Z = (z + .5) * k, ix = X | 0, iy = Y | 0, iz = Z | 0; let d = 9, id = 0; for (let a = -1; a < 2; a++) for (let b = -1; b < 2; b++) for (let e = -1; e < 2; e++) { const gx = ix + e, gy = iy + b, gz = iz + a, q = (((gz + c) % c) * c + (gy + c) % c) * c + (gx + c) % c, ux = gx + px[q * 4] - X, uy = gy + px[q * 4 + 1] - Y, uz = gz + px[q * 4 + 2] - Z, r = ux * ux + uy * uy + uz * uz; if (r < d) { d = r; id = px[q * 4 + 3]; } } D[o++] = 255 * clamp(1 - Math.sqrt(d) * 1.05, 0, 1); D[o++] = id * 255; } const t = new THREE.Data3DTexture(D, n, n, n); t.format = THREE.RGFormat; t.type = THREE.UnsignedByteType; t.wrapS = t.wrapT = t.wrapR = THREE.RepeatWrapping; t.magFilter = THREE.LinearFilter; t.minFilter = THREE.LinearMipmapLinearFilter; t.generateMipmaps = true; t.unpackAlignment = 1; t.needsUpdate = true; return t; }
const bytes = s => { const b = atob(s), a = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) a[i] = b.charCodeAt(i); return a.buffer; };
export async function loadToys(base, low, kinds = ['monkey', 'bear', 'boss', 'moth']) { LOWQ = low; FURT.value ||= hairs(low ? 48 : 56); await Promise.all(kinds.map(async k => { const J = await get(`${base}/toys/${k}.json`, 'json'); TOYS[k] = unpack(J[low ? 'lo' : 'hi'], J.rig); if (low && J.own) TOYS.mine = unpack(J.own, J.rig); })); }
function unpack(d, rig) { const b = bytes(d.d), n = d.v; let o = 0; const A = {}; for (const [q, T, s, nz] of [['position', Int16Array, 2, true], ['nrm', Int8Array, 1, false], ['flow', Int8Array, 1, true], ['bone', Uint8Array, 1, false], ['tint', Uint8Array, 1, true], ['mixd', Uint8Array, 1, true]]) { A[q] = new THREE.BufferAttribute(new T(b, o, n * 4), 4, nz); o += n * 4 * s; } const mk = (c, inst) => { const g = inst ? new THREE.InstancedBufferGeometry() : new THREE.BufferGeometry(); for (const q in A) g.setAttribute(q, A[q]); g.setIndex(new THREE.BufferAttribute(new Uint16Array(b, o, c * 3), 1)); o += c * 6; g.boundingSphere = new THREE.Sphere(V(), 9); return g; }; return { skin: mk(d.a, true), hard: mk(d.b, false), scale: d.scale, rig }; }

const BONES = /* glsl */`
in vec4 nrm, flow, bone, tint, mixd; uniform mat4 uB[9]; uniform float uSc, uTorn[6]; uniform vec3 uSq;
mat4 skel(){ float w = bone.z / 255.; return uB[int(bone.x)] * (1. - w) + uB[int(bone.y)] * w; }`;
// light at one point of the coat, worked out per corner so the hairs themselves stay cheap
const furVS = VCOM + AMB + BONES + /* glsl */`
uniform float uN, uLong; uniform vec3 uSway, uCA, uCB; out vec3 vC, vE, vR, vS, vP; out vec4 vH;
void main(){
  float h = gl_InstanceID == 0 ? 0. : pow(float(gl_InstanceID) / (uN - 1.), .85), torn = uTorn[int(bone.w)]; mat4 M = skel(); vec3 r = position.xyz * uSc, n = normalize(mat3(M) * nrm.xyz * uSq + 1e-5), f = mat3(M) * flow.xyz; float len = mixd.y * .05 * uLong; vec3 c = mix(mix(uCA, uCB, mixd.x), tint.rgb * tint.rgb, tint.a);
  float cot = bone.w > .5 ? torn : 0.; len = mix(len, .017, cot); c = mix(c, vec3(.80, .77, .71), cot);
  vec3 w = (M * vec4(r, 1.)).xyz, P0 = w; f -= n * dot(f, n); vec3 bend = f * .85 + uSway + vec3(0., -.22, 0.); bend -= n * min(dot(bend, n), 0.); w += n * len * h * (1. - .22 * h) + bend * len * h * h * .9;
  // neighbours lean together in little locks
  vec3 k = r * 38.; vec3 lock = vec3(noise(k.xy + k.z), noise(k.yz + k.x + 7.), noise(k.zx + k.y + 13.)) - .5; vR = r + lock * h * min(len, .02) * .75;
  float ao = max(flow.a, 0.); vec3 v = normalize(cameraPosition - w); vec3 N = normalize(n + v * .15 + vec3(0., .12, 0.)); float fl = flick(w), nv = clamp(dot(n, v), 0., 1.);
  vec3 E = amb(N) * fl; E += spot(w, n, uDynP, uDynC, .45) + spot(w, n, uLampP, uLampC, .5); vE = E * mix(.28, 1., ao); vS = amb(-v) * fl * pow(1. - nv, 2.6) * .55 * ao; vC = c; vP = w; vH = vec4(h, clamp(len / .009, 0., 1.), cot, step(.5, float(uN > 1.5))); if (tint.a > .5 && cot < .5 && mixd.y < .062) vH.z = -1.;
  gl_Position = projectionMatrix * viewMatrix * vec4(w, 1.); }`;
const furFS = COMMON + SHADOW + /* glsl */`
precision highp sampler3D; uniform sampler3D tHair; uniform float uFq; uniform vec3 uAD, uAL; in vec3 vC, vE, vR, vS, vP; in vec4 vH; out vec4 o;
void main(){
  float h = vH.x, lng = vH.y; vec2 s = texture(tHair, vR * uFq).rg; float a = 1., lock = texture(tHair, vR * uFq * .23 + .37).r;
  // single hairs, gathered in locks
  float tall = mix(.96, uFq < 55. ? .52 + .68 * lock : .34 + .95 * lock, .75 * lng) * (.72 + .28 * s.g); if (vH.z > .5) { s.r = mix(s.r, lock, .6); tall = .3 + lock; }
  if (h > .001) { a = smoothstep(-.13, .13, s.r - mix(.14, .74, h / tall)); if (a < .06) discard; }
  vec3 v = cameraPosition - vP; float dist = length(v); v /= max(dist, .001); vec3 c = vC;
  if (vH.z < -.5) { vec3 q = vR * 900.; float w = .5 + .5 * sin(q.x + q.y * .6) * sin(q.y - q.z * .7 + q.x * .2); c *= .72 + .5 * w * exp(-dist * .7); vec2 k = smoothstep(-.25, .25, sin(vec2(vR.x + vR.z * .35, vR.y) * 105.)); c *= .30 + .55 * k.x + .55 * k.y; }
  // each hair has its own shade, dark where it leaves the skin
  float root = mix(mix(.84, .26, lng), .78, max(vH.z, 0.)), t = mix(root, 1.22, pow(h, mix(.5, .75, lng))); if (vH.w < .5) t = mix(.92, .72, lng); c *= t * mix(1., .72 + .56 * s.g, .4 + .6 * lng) * (.80 + .36 * mix(s.r, lock, .6));
  vec3 g = normalize(cross(dFdx(vP), dFdy(vP)) + 1e-9); float sh = shade(vP, g, lum(vE)); vec3 E = vE * sh; vec3 col = c * E + (c * .6 + .10) * vS * (.35 + .65 * h) * mix(.6, 1., lng);
  // a soft shine across the hairs
  vec3 H = normalize(normalize(uAD + 1e-4) + v); float th = dot(g, H); col += uAL * sh * (vC * .7 + .06) * pow(max(1. - (1. - th) * 1.6, 0.), 6.) * .16 * h * lng;
  o = vec4(finish(col, dist).rgb, a); }`;
const hardVS = VCOM + BONES + /* glsl */`
out vec3 vP, vN, vR; out vec4 vT; flat out float vK; void main(){ mat4 M = skel(); vec4 w = M * vec4(position.xyz * uSc, 1.); vP = w.xyz; vN = mat3(M) * nrm.xyz * uSq; vR = position.xyz * uSc; vT = vec4(tint.rgb * tint.rgb, max(flow.a, 0.)); vK = nrm.w; if (bone.w > .5 && uTorn[int(bone.w)] > .5) w = vec4(0., -999., 0., 1.); gl_Position = projectionMatrix * viewMatrix * w; }`;
const hardFS = COMMON + SPEC + SHADOW + AMB + /* glsl */`
precision highp sampler3D; uniform sampler3D tHair; in vec3 vP, vN, vR; in vec4 vT; flat in float vK; out vec4 o;
void main(){ vec3 v = cameraPosition - vP; float dist = length(v); v /= max(dist, .001); vec3 N = normalize(gl_FrontFacing ? vN : -vN), alb = vT.rgb; vec2 s = texture(tHair, vR * 55.).rg; float r = .8, met = 0.; if (vK < 2.5) { alb *= .62 + .7 * s.r; r = .62; } else if (vK < 3.5) { r = .13 + .10 * s.g; } else if (vK < 4.5) { float ru = smoothstep(.42, .62, noise(vR.xy * 34. + vR.z * 21.)); met = 1. - ru * .8; r = mix(.30, .7, ru); alb = mix(alb, alb * vec3(.42, .27, .18), ru); } else if (vK < 5.5) alb *= .86 + .28 * s.r;
  else { vec2 p = vec2(abs(vR.x) - .02, vR.z); float hind = step(.0, p.y + p.x * .02 - .012), d = length(p * vec2(1., .8)), w = .012 * sin(atan(p.y, p.x + .01) * 13.) + .006 * (noise(p * 90.) - .5), e = hind > .5 ? length(p - vec2(.150, .095)) : length(p - vec2(.235, -.105)); vec3 c = vec3(.30, .215, .125) * (.70 + 1.7 * d) * (.80 + .4 * noise(p * 420.));
    vec4 b = vec4(d + w - .115, d - w - .275, d + w - .137, d - w - .253) / vec4(.010, .011, .007, .007); b = exp(-b * b); c *= 1. - .8 * min(b.x + b.y, 1.); c += vec3(.30, .25, .18) * (b.z + b.w); c *= 1. - .22 * smoothstep(.6, 1., sin(atan(p.y, p.x + .03) * 34.)); c = mix(c, vec3(.035, .022, .018), 1. - smoothstep(.036, .042, e)); c = mix(c, vec3(.42, .29, .12), 1. - smoothstep(.026, .031, e)); c = mix(c, vec3(.26, .06, .04), 1. - smoothstep(.018, .023, e)); c = mix(c, vec3(.015, .012, .02), 1. - smoothstep(.009, .013, e)); c += vec3(.4, .38, .4) * (1. - smoothstep(.0, .005, length(vec2(e - .006, 0.)))) * .15; alb *= c; r = .85; }
  float ao = vT.a; vec3 E = amb(N) * flick(vP); float k = shade(vP, N, lum(E)); E = E * k + spot(vP, N, uDynP, uDynC, .2) + spot(vP, N, uLampP, uLampC, .3); vec3 F0 = mix(vec3(.05), alb * 1.2, met); float nv = max(dot(N, v), 0.), f5 = 1. - nv; f5 *= f5 * f5 * f5 * f5; vec3 F = F0 + (max(vec3(1. - r), F0) - F0) * f5, c = alb * E * ao * (1. - met * .55), D = normalize(uAD + 1e-4);
  c += uAL * k * max(dot(N, D), 0.) * ggx(N, D, v, r) * F * ao; vec3 ld = uDynP - vP; c += uDynC / (dot(ld, ld) + .3) * ggx(N, normalize(ld + 1e-4), v, r) * F * .5; if (r < .5 || met > .5) c += seen(vP, reflect(-v, N), r) * F * ao * (1. - met * .4); o = finish(c, dist); }`;

// the same body as a flat black shape, for the shadow it throws
const castVS = VCOM + BONES + 'uniform float uLong; void main(){ mat4 M = skel(); vec3 n = normalize(mat3(M) * nrm.xyz + 1e-5); gl_Position = projectionMatrix * viewMatrix * vec4((M * vec4(position.xyz * uSc, 1.)).xyz + n * (mixd.y * .03 * uLong), 1.); }';

const _q = new THREE.Quaternion(), _r = new THREE.Quaternion(), _s = new THREE.Quaternion(), _a = V(), _b = V(), _c = V(), _d = V(), _e = V(), _m = new THREE.Matrix4();
export const ZERO = new THREE.Matrix4().set(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
// a bone: rest point j0 goes to j, turned by q, and stretched by k along the rest direction d0
export function setBone(m, j, q, j0, d0, k = 1, s = 1) { const e = m.makeRotationFromQuaternion(q).elements; if (s !== 1) for (let i = 0; i < 11; i++) e[i] *= s; if (d0 && k !== 1) { const x = e[0] * d0.x + e[4] * d0.y + e[8] * d0.z, y = e[1] * d0.x + e[5] * d0.y + e[9] * d0.z, z = e[2] * d0.x + e[6] * d0.y + e[10] * d0.z, w = k - 1; for (const [c, v] of [[0, d0.x], [4, d0.y], [8, d0.z]]) { e[c] += x * v * w; e[c + 1] += y * v * w; e[c + 2] += z * v * w; } } e[12] = j.x - e[0] * j0.x - e[4] * j0.y - e[8] * j0.z; e[13] = j.y - e[1] * j0.x - e[5] * j0.y - e[9] * j0.z; e[14] = j.z - e[2] * j0.x - e[6] * j0.y - e[10] * j0.z; return m; }

export class Doll {
  constructor(kind, ca, cb, o = {}) {
    const T = this.T = TOYS[kind]; this.kind = kind; this.B = Array.from({ length: 9 }, () => new THREE.Matrix4()); this.torn = [0, 0, 0, 0, 0, 0]; this.sph = new THREE.Sphere(V(), o.r || .9); this.size = o.size || 1; this.mid = V();
    const u = this.u = { ...U, ...roomU(), ...ambU(), uB: { value: this.B }, uSc: { value: T.scale }, uTorn: { value: this.torn }, uN: { value: 1 }, uLong: { value: o.long || 1 }, uSway: { value: V() }, uSq: { value: V(1, 1, 1) }, uCA: { value: V(...ca) }, uCB: { value: V(...cb) }, tHair: FURT, uFq: { value: (o.fq || 1) * (LOWQ ? 46 : 60) } }; this.box = { uniforms: u };
    const M = (vs, fs, x) => new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, uniforms: u, vertexShader: vs, fragmentShader: fs, ...x }); this.g = new THREE.Group(); this.skin = new THREE.Mesh(T.skin, M(furVS, furFS, { alphaToCoverage: true })); this.hard = new THREE.Mesh(T.hard, M(hardVS, hardFS)); for (const m of [this.skin, this.hard]) { m.matrixAutoUpdate = false; m.boundingSphere = this.sph; this.g.add(m); }
    this.skin.onBeforeRender = () => { if (NOW.pass) { T.skin.instanceCount = 1; return; } shine(this.box, this.sph.center); const d = Math.max(.25, this.sph.center.distanceTo(NOW.eye) - this.sph.radius * .6) / this.size, n = LOWQ ? clamp(Math.round(7 - d * .8), 3, 6) : clamp(Math.round(15 - d * 1.1), 5, 14); u.uN.value = this.shells = n; T.skin.instanceCount = n; }; this.hard.onBeforeRender = () => shine(this.box, this.sph.center); this.skin.depth = M(castVS, 'out highp vec4 o; void main(){ o = vec4(1.); }', { side: THREE.DoubleSide }); NOW.cast.add(this.skin); }
  hide(i) { this.B[i].copy(ZERO); }
  free() { NOW.cast.delete(this.skin); this.skin.depth.dispose(); this.skin.material.dispose(); this.hard.material.dispose(); }
}

// ---------------------------------------------------------------- the monkey: head and hands lead, the rest follows
let RG; const rig = () => RG ||= (() => { const r = TOYS.monkey.rig, v = a => V(...a), o = { neck: v(r.neck), to: v(r.torso), lean: v(r.lean), S: [], E: [], H: [], u: [], f: [], hq: [] }; for (const s of [-1, 1]) { const x = a => V(a[0] * s, a[1], a[2]); const S = x(r.S), E = x(r.E), H = x(r.H); o.S.push(S); o.E.push(E); o.H.push(H); o.u.push(E.clone().sub(S).normalize()); o.f.push(H.clone().sub(E).normalize()); /* fingers point along +x on the right hand, along -x on the left */ const X = V(r.hx[0], r.hx[1], r.hx[2]), Y = V(...r.hy), Z = V(...r.hz); if (s < 0) { X.set(-X.x, X.y, X.z).negate(); Y.x *= -1; Z.x *= -1; } const m = new THREE.Matrix4().makeBasis(X, Y, V().crossVectors(X, Y)); o.hq.push(new THREE.Quaternion().setFromRotationMatrix(m).invert()); } o.leanQ = new THREE.Quaternion().setFromUnitVectors(V(0, 1, 0), o.lean).invert(); o.waist = o.to.clone().addScaledVector(o.lean, -.07); return o; })();
const UP = V(0, 1, 0), L = .38, Q = () => new THREE.Quaternion();
export class Monkey {
  constructor(c, o = {}) { const b = c.map(v => clamp(v * 1.1 + .20, 0, .75)), t = [.40, .27, .17]; this.c = c; this.doll = new Doll(o.mine && TOYS.mine ? 'mine' : 'monkey', c, b.map((v, i) => lerp(v, t[i], .55)), { r: .95, ...o }); this.g = this.doll.g; this.lost = [false, false]; this.pp = V(); this.vv = V(); this.first = true; this.sw = V(); this.sv = V(); this.tw = [0, 0]; this.S = [V(), V()]; this.E = [V(), V()]; this.H = [V(), V()]; this.neck = V(); this.up = V(); this.hipQ = Q(); this.bodyQ = Q(); this.yawQ = Q(); this.headQ = Q(); this.hp = V(); }
  // P: head and wrists in the world, as the player's body reports them
  pose(P, dt, own = false) {
    const R = rig(), D = this.doll, B = D.B, y = Math.atan2(2 * (P.hq.w * P.hq.y + P.hq.x * P.hq.z), 1 - 2 * (P.hq.x * P.hq.x + P.hq.y * P.hq.y)), yq = this.yawQ.setFromAxisAngle(UP, y), right = _d.set(Math.cos(y), 0, -Math.sin(y)); if (this.first) { this.pp.copy(P.hp); this.first = false; this.sw.set(0, 0, 0); this.sv.set(0, 0, 0); this.vv.set(0, 0, 0); }
    _e.copy(P.hp).sub(this.pp).multiplyScalar(1 / Math.max(dt, .001)); if (_e.length() < 20) { _a.copy(this.vv); this.vv.lerp(_e, 1 - Math.exp(-dt * 9)); _a.sub(this.vv).multiplyScalar(1 / Math.max(dt, .001)).clampLength(0, 60); } else _a.set(0, 0, 0); this.pp.copy(P.hp);
    // the belly hangs from the chest and arrives a little late
    this.sv.addScaledVector(_a, dt * .055).addScaledVector(this.sw, -dt * 90).multiplyScalar(Math.exp(-dt * 7)); this.sw.addScaledVector(this.sv, dt).clampLength(0, .55); this.hp.copy(P.hp); this.headQ.copy(P.hq);
    if (own) D.hide(0); else setBone(B[0], P.hp, P.hq, _b.set(0, 0, 0)); _q.copy(yq); if (!own) _q.slerp(P.hq, .5); const neck = this.neck.copy(R.neck).applyQuaternion(_q).add(P.hp); if (own) neck.add(_a.set(0, -.03, .06).applyQuaternion(yq));
    const up = this.up.set(Math.sin(y) * -.28, 1, Math.cos(y) * -.28).addScaledVector(this.vv, .035).normalize(), bq = this.bodyQ.setFromUnitVectors(UP, up).multiply(yq).multiply(R.leanQ); setBone(B[1], neck, bq, R.neck);
    const w = _b.copy(R.waist).sub(R.neck).applyQuaternion(bq).add(neck); _c.copy(up).negate().add(this.sw).normalize(); this.hipQ.setFromUnitVectors(_a.copy(up).negate(), _c).multiply(bq); setBone(B[2], w, this.hipQ, R.waist);
    for (let i = 0; i < 2; i++) { const s = i ? 1 : -1, o = i ? 3 : 6; if (this.lost[i]) { D.hide(o); D.hide(o + 1); D.hide(o + 2); continue; } const H = this.H[i].copy(i ? P.rp : P.lp), hq = i ? P.rq : P.lq, S = this.S[i].copy(R.S[i]).sub(R.neck).applyQuaternion(bq).add(neck); if (own) S.addScaledVector(right, s * .035); this.arm(i, S, H, hq, right, bq, o); }
    D.sph.center.copy(P.hp).addScaledVector(UP, -.42); D.u.uSway.value.copy(this.vv).multiplyScalar(-.05).clampLength(0, .5); }
  // shoulder to hand, with an elbow that falls outwards; half of the wrist's turn is taken up by the lower arm
  arm(i, S, H, hq, right, bq, o) { const R = rig(), B = this.doll.B, s = i ? 1 : -1, dir = _a.copy(H).sub(S), D = Math.max(dir.length(), .001); dir.multiplyScalar(1 / D); const l = Math.max(L, D * .502), h = Math.sqrt(Math.max(0, l * l - D * D / 4)), pole = _b.copy(right).multiplyScalar(s * .8).addScaledVector(UP, -.55); pole.addScaledVector(dir, -pole.dot(dir)).normalize(); const E = this.E[i].copy(S).add(H).multiplyScalar(.5).addScaledVector(pole, h);
    const u = _a.copy(E).sub(S), lu = u.length(); u.multiplyScalar(1 / lu); _q.setFromUnitVectors(_b.copy(R.u[i]).applyQuaternion(bq), u).multiply(bq); setBone(B[o], S, _q, R.S[i], R.u[i], lu / L);
    const f = _a.copy(H).sub(E), lf = f.length(); f.multiplyScalar(1 / lf); _r.setFromUnitVectors(_b.copy(R.f[i]).applyQuaternion(_q), f).multiply(_q); const hd = _s.copy(hq).multiply(R.hq[i]); _q.copy(_r).invert().premultiply(hd); let t = 2 * Math.atan2(_q.x * f.x + _q.y * f.y + _q.z * f.z, _q.w); const was = this.tw[i]; while (t - was > Math.PI) t -= Math.PI * 2; while (t - was < -Math.PI) t += Math.PI * 2; if (Math.abs(t) > 4.2) t -= Math.sign(t) * Math.PI * 2; this.tw[i] = t; _r.premultiply(_q.setFromAxisAngle(f, t * .5)); setBone(B[o + 1], E, _r, R.E[i], R.f[i], lf / L); setBone(B[o + 2], H, hd, R.H[i]); }
}

// ---------------------------------------------------------------- the teddy: six pieces, each turning on its own joint. x to the right of whoever looks out of its eyes is +x
export const JOINT = [V(0, .885, .01), V(0, .62, 0), V(.30, .84, 0), V(-.30, .84, 0), V(.15, .38, 0), V(-.15, .38, 0)];
export const COLORS = { moss: [.10, .17, .07], cocoa: [.13, .07, .035], berry: [.24, .035, .06], sky: [.06, .14, .26], plum: [.13, .05, .2], honey: [.42, .22, .04], ash: [.13, .13, .14], bubble: [.5, .15, .24] };
export const FURS = { bear: [[.24, .125, .052], [.44, .31, .19]], grey: [[.15, .145, .15], [.38, .34, .30]], boss: [[.17, .040, .036], [.36, .25, .15]] };
export class Teddy {
  constructor(kind, size) { const big = kind === 'boss', [a, b] = FURS[kind]; this.doll = new Doll(big ? 'boss' : 'bear', a, b, { size, r: 1.05 * size, long: big ? .62 : 1, fq: big ? 1.7 : 1 }); this.doll.torn[5] = 1; this.g = this.doll.g; this.G = new THREE.Matrix4(); this.r = Array.from({ length: 6 }, () => new THREE.Euler(0, 0, 0, 'XYZ')); this.off = [0, 0, 0, 0, 0, 0]; this.size = size; }
  put(p, yaw, pitch, roll, sx, sy) { const D = this.doll; (this.e ||= new THREE.Euler(0, 0, 0, 'YXZ')).set(pitch, yaw, roll); this.G.compose(_a.copy(p), _q.setFromEuler(this.e), _b.set(sx, sy, sx)); for (let i = 0; i < 6; i++) { if (this.off[i]) { D.hide(i); continue; } const j = JOINT[i], m = D.B[i]; _m.makeRotationFromEuler(this.r[i]); m.copy(_m); m.elements[12] = j.x - (_m.elements[0] * j.x + _m.elements[4] * j.y + _m.elements[8] * j.z); m.elements[13] = j.y - (_m.elements[1] * j.x + _m.elements[5] * j.y + _m.elements[9] * j.z); m.elements[14] = j.z - (_m.elements[2] * j.x + _m.elements[6] * j.y + _m.elements[10] * j.z); m.premultiply(this.G); } D.sph.center.copy(p).addScaledVector(UP, .72 * this.size); }
}
