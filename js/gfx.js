// How everything looks: textures drawn in code, one shader for the walls (light baked per corner), one for everything that moves.
import * as THREE from 'three';
export const V = (x = 0, y = 0, z = 0) => new THREE.Vector3(x, y, z);
const { clamp, lerp, smoothstep } = THREE.MathUtils;

// shared by every material
export const U = {
  uTime: { value: 0 }, uFog: { value: V(.01, .008, .012) }, uFogD: { value: .045 }, uAmb: { value: V(.05, .045, .06) },
  uTP: { value: Array.from({ length: 6 }, () => V(0, -99, 0)) }, uTC: { value: Array.from({ length: 6 }, () => V()) },
  uDynP: { value: V(0, -99, 0) }, uDynC: { value: V() }, uLampP: { value: V() }, uLampC: { value: V(.5, .42, .34) }, uFade: { value: 1 }, uHurt: { value: 0 },
};
const COMMON = /* glsl */`
uniform float uTime, uFogD, uFade, uHurt; uniform vec3 uFog, uAmb, uDynP, uDynC, uLampP, uLampC;
float hash(vec2 p){ p = fract(p * vec2(123.34, 345.45)); p += dot(p, p + 34.345); return fract(p.x * p.y); }
float noise(vec2 p){ vec2 i = floor(p), f = fract(p); f = f * f * (3. - 2. * f); return mix(mix(hash(i), hash(i + vec2(1., 0.)), f.x), mix(hash(i + vec2(0., 1.)), hash(i + vec2(1., 1.)), f.x), f.y); }
vec3 point(vec3 P, vec3 N, vec3 lp, vec3 lc, float wrap){ vec3 l = lp - P; float d2 = dot(l, l); return lc * max((dot(N, l) / sqrt(d2 + 1e-4) + wrap) / (1. + wrap), 0.) / (1. + d2 * .9); }
vec3 finish(vec3 c, float dist){ c = mix(uFog, c, exp(-dist * uFogD * (1. + dist * .03))); c = max(c, 0.) * 1.15; c = c * (2.51 * c + .03) / (c * (2.43 * c + .59) + .14); c = mix(c, vec3(.9, .86, .82) * (.3 + c), uHurt * .45); return clamp(c, 0., 1.) * uFade; }`;

// ---------------------------------------------------------------- textures
export const LAYER = { brick: 0, slab: 1, wood: 2, metal: 3, rock: 4, quilt: 5 };
const S = 512;
function fbmTile() {          // one tileable cloud, reused at different offsets
  const o = new Float32Array(S * S); let amp = .5; for (let f = 4; f <= 128; f *= 2) { const g = new Float32Array(f * f).map(() => Math.random()); for (let y = 0; y < S; y++) { const v = y / S * f, j = v | 0, t = v - j, ty = t * t * (3 - 2 * t), a = j * f, b = (j + 1) % f * f; for (let x = 0; x < S; x++) { const u = x / S * f, i = u | 0, s = u - i, sx = s * s * (3 - 2 * s), k = (i + 1) % f; o[y * S + x] += amp * lerp(lerp(g[a + i], g[a + k], sx), lerp(g[b + i], g[b + k], sx), ty); } } amp *= .55; }
  return o; }
export function makeTextures(aniso = 4) {
  const F = fbmTile(), n = 6, A = new Uint8Array(S * S * 4 * n), N = new Uint8Array(S * S * 4 * n), h = new Float32Array(S * S); const f = (x, y) => F[((y | 0) & 511) * S + ((x | 0) & 511)];
  const rnd = Array.from({ length: 256 }, () => Math.random());
  const block = (x, y, bw, bh, off, gap, wob) => { const wx = x + (f(x, y) - .5) * wob, wy = y + (f(x + 200, y + 77) - .5) * wob, r = ((Math.floor(wy / bh) % (S / bh)) + S / bh) % (S / bh), sx = wx + (r & 1 ? bw * off : 0), c = ((Math.floor(sx / bw) % (S / bw)) + S / bw) % (S / bw), u = ((sx % bw) + bw) % bw, v = ((wy % bh) + bh) % bh, d = Math.min(u, bw - u, v, bh - v); return [smoothstep(d, gap, gap + 9), rnd[(r * 31 + c * 7) & 255], d]; };
  const make = [
    (x, y) => { const [e, id] = block(x, y, 128, 64, .5, 3, 14), g = f(x * 2, y * 2), m = f(x + 90, y + 300); const k = .55 + id * .35 + (g - .5) * .7; return [e * (.6 + .3 * g + id * .12) + g * .15, k * lerp(.42, .62, e), k * lerp(.40, .57, e), k * lerp(.38, .52, e), .15 + .25 * m]; },
    (x, y) => { const [e, id] = block(x, y, 256, 256, 0, 3, 10), g = f(x * 3, y * 3), m = f(x, y); const k = .55 + id * .22 + (g - .5) * .55; const crack = 1 - smoothstep(Math.abs(f(x + 40, y + 180) - .47), .002, .012); return [e * (.7 + .22 * g) - crack * .22, k * lerp(.34, .56, e) * (1 - crack * .5), k * lerp(.33, .54, e) * (1 - crack * .5), k * lerp(.33, .52, e) * (1 - crack * .5), .3 + .5 * smoothstep(m, .5, .62)]; },
    (x, y) => { const p = Math.floor(y / 64), v = y % 64, e = smoothstep(Math.min(v, 64 - v), 1, 6), g = f(x + p * 97, y * 8), t = f(x + p * 53, y * 3); const k = .45 + rnd[p] * .25 + (g - .5) * .9; const nail = ((x + p * 128) % 256 < 8 && Math.abs(v - 32) < 5) ? 1 : 0; return [e * (.75 + .3 * g) - nail * .1, nail ? .22 : k * .60 * (.5 + .5 * e), nail ? .21 : k * .47 * (.5 + .5 * e), nail ? .2 : k * .36 * (.5 + .5 * e), .12 + t * .2]; },
    (x, y) => { const u = x % 256, v = y % 256, e = smoothstep(Math.min(u, 256 - u, v, 256 - v), 1, 6), g = f(x * 2, y * 2), r = smoothstep(f(x + 33, y + 210), .42, .62); let b = 0; for (const [a, c] of [[24, 24], [232, 24], [24, 232], [232, 232]]) b = Math.max(b, 1 - smoothstep(Math.hypot(u - a, v - c), 7, 11)); const k = .5 + (g - .5) * .5; return [e * .6 + b * .5 + g * .12 + r * .1, lerp(k * .52, k * .62, r), lerp(k * .53, k * .34, r), lerp(k * .58, k * .20, r), lerp(.95, .15, r)]; },
    (x, y) => { const a = f(x, y), b = f(x * 2 + 120, y * 2 + 50), c = Math.abs(f(x + 300, y + 100) - .5) * 2; const q = a * .8 + b * .35 - c * .3; return [q, .22 + q * .42, .21 + q * .40, .20 + q * .38, .2]; },
    (x, y) => { const s = 128, c = Math.floor(x / s), r = Math.floor(y / s), u = x % s, v = y % s, d = Math.min(u, s - u, v, s - v), id = (c * 5 + r * 3 + (c & r)) % 6, C = [[.62, .24, .28], [.78, .62, .36], [.30, .42, .50], [.70, .48, .56], [.40, .52, .36], [.55, .40, .60]][id]; const along = Math.min(u, s - u) < Math.min(v, s - v) ? v : u, st = Math.abs(d - 11) < 2.4 && along % 14 < 8; const dome = Math.sqrt(smoothstep(d, 0, 46)), g = f(x * 4, y * 4), k = .62 + (g - .5) * .5, dots = id % 2 ? ((u % 32 - 16) ** 2 + (v % 32 - 16) ** 2 < 28 ? 1.35 : 1) : ((u + v) % 32 < 9 ? .78 : 1); return [dome * .9 + g * .06 - (st ? .1 : 0), ...(st ? [.9, .86, .74] : C.map(q => q * k * dots * 1.25)), .02]; },
  ];
  make.forEach((fn, L) => { const o = L * S * S * 4; for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) { const [H, r, g, b, gl] = fn(x, y), i = y * S + x; h[i] = H; A[o + i * 4] = clamp(r, 0, 1) * 255; A[o + i * 4 + 1] = clamp(g, 0, 1) * 255; A[o + i * 4 + 2] = clamp(b, 0, 1) * 255; A[o + i * 4 + 3] = clamp(gl, 0, 1) * 255; }
    for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) { const i = y * S + x, dx = h[y * S + ((x + 1) & 511)] - h[y * S + ((x + 511) & 511)], dy = h[((y + 1) & 511) * S + x] - h[((y + 511) & 511) * S + x], k = L === 5 ? 9 : 5, l = Math.hypot(dx * k, dy * k, 1); N[o + i * 4] = (-dx * k / l * .5 + .5) * 255; N[o + i * 4 + 1] = (-dy * k / l * .5 + .5) * 255; N[o + i * 4 + 2] = (1 / l * .5 + .5) * 255; N[o + i * 4 + 3] = clamp(.35 + h[i] * .8, 0, 1) * 255; } });
  const tex = d => { const t = new THREE.DataArrayTexture(d, S, S, n); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.minFilter = THREE.LinearMipmapLinearFilter; t.magFilter = THREE.LinearFilter; t.generateMipmaps = true; t.anisotropy = aniso; t.needsUpdate = true; return t; };
  U.tA = { value: tex(A) }; U.tN = { value: tex(N) }; }

// ---------------------------------------------------------------- walls and floors
let _wall; export const wallMat = () => _wall ||= new THREE.ShaderMaterial({ uniforms: U, vertexShader: /* glsl */`
attribute vec3 lit, dir, tint, tan; attribute vec2 luv; attribute float layer; varying vec3 vP, vN, vT, vL, vD, vC; varying vec3 vUv3;
void main(){ vec4 w = modelMatrix * vec4(position, 1.); vP = w.xyz; mat3 m = mat3(modelMatrix); vN = m * normal; vT = m * tan; vD = m * dir; vL = lit; vC = tint; vUv3 = vec3(luv, layer); gl_Position = projectionMatrix * viewMatrix * w; }`, fragmentShader: COMMON + /* glsl */`
uniform sampler2DArray tA, tN; varying vec3 vP, vN, vT, vL, vD, vC; varying vec3 vUv3;
void main(){
  vec3 q = vec3(vUv3.xy, floor(vUv3.z + .5)); vec4 a = texture(tA, q), n = texture(tN, q); vec3 N0 = normalize(vN), T = normalize(vT), B = cross(N0, T), b = n.xyz * 2. - 1.; vec3 N = normalize(T * b.x + B * b.y + N0 * max(b.z, .1));
  float gr = noise(vP.xz * .55 + vP.y * .7) * .6 + noise(vP.zx * 1.9 + vP.y * 1.7) * .4; vec3 alb = a.rgb * a.rgb * vC * 1.5 * mix(.42, 1.18, smoothstep(.2, .75, gr)), view = cameraPosition - vP; float dist = length(view); view /= max(dist, .001);
  float fl = .93 + .10 * noise(vec2(uTime * 7., vP.x * .13 + vP.z * .17)), dl = length(vD); vec3 D = vD / max(dl, .001); float nd = max(dot(N, D), 0.), flat0 = max(dot(N0, D), .15);
  vec3 c = alb * n.a * (vL * fl * mix(1., .25 + .95 * nd / max(flat0, .35), min(dl, 1.)) + uAmb * (.7 + .3 * N.y));
  vec3 H = normalize(D + view); c += vL * fl * a.a * a.a * pow(max(dot(N, H), 0.), 28.) * .9 * dl;
  c += alb * n.a * (point(vP, N, uDynP, uDynC, .1) + point(vP, N, uLampP, uLampC, .2));
  gl_FragColor = vec4(finish(c, dist), 1.);
  #include <colorspace_fragment>
}` });

// ---------------------------------------------------------------- everything else: cloth, steel, bone. mt = gloss, glow, fuzz
let _dyn; export const dynMat = () => _dyn ||= new THREE.ShaderMaterial({ uniforms: U, vertexShader: COMMON + /* glsl */`
uniform vec3 uTP[6], uTC[6]; attribute vec3 col, mt; varying vec3 vP, vN, vL, vC, vM, vO, vK;
void main(){ vec4 p = vec4(position, 1.); vec3 n = normal;
#ifdef USE_INSTANCING
  p = instanceMatrix * p; n = mat3(instanceMatrix) * n;
#endif
  vec4 w = modelMatrix * p; vP = w.xyz; vN = normalize(mat3(modelMatrix) * n + vec3(0., 1e-5, 0.)); vC = col; vM = mt; vO = position; vL = uAmb * (1.4 + .5 * vN.y); vK = vec3(0.);
  vec3 vw = normalize(cameraPosition - vP);
  for (int i = 0; i < 6; i++) { vL += point(vP, vN, uTP[i], uTC[i], mix(.12, .55, mt.z)); vec3 l = uTP[i] - vP; float d2 = dot(l, l); vK += uTC[i] / (1. + d2) * step(.001, uTC[i].r + uTC[i].g) * pow(max(dot(vN, normalize(l / sqrt(d2 + 1e-3) + vw)), 0.), 24.); }
  gl_Position = projectionMatrix * viewMatrix * w; }`, fragmentShader: COMMON + /* glsl */`
varying vec3 vP, vN, vL, vC, vM, vO, vK;
void main(){
  vec3 N = normalize(vN), view = cameraPosition - vP; float dist = length(view); view /= max(dist, .001); float fz = vM.z; if (fz > .9 && dist < .3 && hash(gl_FragCoord.xy) > smoothstep(.12, .3, dist)) discard;
  float gr = noise(vO.xy * 95. + vO.z * 60.) * .6 + noise(vO.zy * 190. + vO.x * 90.) * .4, near = 1. - smoothstep(3., 9., dist); vec3 alb = vC * mix(1., mix(1., .62 + .72 * gr, near), fz);
  float rim = pow(1. - max(dot(N, view), 0.), 2.6); vec3 L = vL + point(vP, N, uDynP, uDynC, .3) + point(vP, N, uLampP, uLampC, .3);
  vec3 c = alb * L + L * alb * rim * fz * 1.5 + vK * vM.x * 2.2 + L * vM.x * rim * .5 + vC * vM.y;
  gl_FragColor = vec4(finish(c, dist), 1.);
  #include <colorspace_fragment>
}` });

// fire: a card that turns to you. also used, stretched, for flame jets
const FIRE = /* glsl */`varying vec2 vUv; varying float vS;
void main(){ vec2 p = vUv; float t = uTime * 1.6 + vS; float n = noise(vec2(p.x * 4. + vS, p.y * 3. - t * 2.2)) * .6 + noise(vec2(p.x * 9., p.y * 6. - t * 4.)) * .4; float x = abs(p.x - .5 + (n - .5) * .35 * p.y) * 2.; float w = mix(.62, .05, pow(clamp(p.y, .001, 1.), .8)) * smoothstep(0., .12, p.y) + .002; float f = (1. - smoothstep(w * .25, w, x)) * (1. - smoothstep(.35, 1., p.y + n * .35)); vec3 c = mix(uFire * .55, mix(uFire * 1.4, vec3(1., .92, .7), .55), smoothstep(.35, 1., f)); gl_FragColor = vec4(c * f * uFade * 1.5, f);
  #include <colorspace_fragment>
}`;
export const fireMat = col => new THREE.ShaderMaterial({ uniforms: { ...U, uFire: { value: V(...col) } }, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide, vertexShader: /* glsl */`
varying vec2 vUv; varying float vS; void main(){ vUv = uv; vec4 o = modelMatrix * vec4(0., 0., 0., 1.); vec2 s = vec2(length(modelMatrix[0].xyz), length(modelMatrix[1].xyz));
#ifdef USE_INSTANCING
  o = modelMatrix * instanceMatrix * vec4(0., 0., 0., 1.); s = vec2(length(instanceMatrix[0].xyz), length(instanceMatrix[1].xyz));
#endif
  vS = o.x * 3.1 + o.z * 5.7; vec3 d = cameraPosition - o.xyz; vec2 r = normalize(vec2(d.z, -d.x) + 1e-4); vec3 w = o.xyz + vec3(r.x, 0., r.y) * position.x * s.x + vec3(0., position.y * s.y, 0.); gl_Position = projectionMatrix * viewMatrix * vec4(w, 1.); }`, fragmentShader: COMMON + 'uniform vec3 uFire;' + FIRE });
export const jetMat = col => new THREE.ShaderMaterial({ uniforms: { ...U, uFire: { value: V(...col) } }, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide, vertexShader: 'varying vec2 vUv; varying float vS; void main(){ vUv = uv; vS = position.z * 7.; gl_Position = projectionMatrix * viewMatrix * modelMatrix * vec4(position, 1.); }', fragmentShader: COMMON + 'uniform vec3 uFire;' + FIRE });
// hot glue
export const glueMat = col => new THREE.ShaderMaterial({ uniforms: { ...U, uCol: { value: V(...col) } }, vertexShader: 'varying vec3 vP; void main(){ vec4 w = modelMatrix * vec4(position, 1.); vP = w.xyz; gl_Position = projectionMatrix * viewMatrix * w; }', fragmentShader: COMMON + /* glsl */`uniform vec3 uCol; varying vec3 vP;
void main(){ vec2 p = vP.xz * .8; float a = noise(p + vec2(uTime * .15, 0.) + noise(p * 2. - uTime * .2) * .8), b = noise(p * 3.3 - uTime * .3); float hot = smoothstep(.45, .75, a * .75 + b * .3), r = 1. - smoothstep(0., .06, abs(a - .52)); vec3 c = uCol * (.35 + 1.1 * hot + .8 * r); gl_FragColor = vec4(finish(c, distance(cameraPosition, vP)), 1.);
  #include <colorspace_fragment>
}` });

// ---------------------------------------------------------------- gluing shapes together into one mesh
const _m = new THREE.Matrix4(), _q = new THREE.Quaternion(), _e = new THREE.Euler(), _n3 = new THREE.Matrix3(), _p = V(), _s = V();
// one normal per place, not per triangle
export function smooth(g) { g.computeVertexNormals(); const p = g.attributes.position, n = g.attributes.normal, m = new Map(), k = i => [p.getX(i), p.getY(i), p.getZ(i)].map(v => Math.round(v * 2e3)).join(); for (let i = 0; i < p.count; i++) { const e = m.get(k(i)) || m.set(k(i), V()).get(k(i)); e.x += n.getX(i); e.y += n.getY(i); e.z += n.getZ(i); } for (let i = 0; i < p.count; i++) { const e = m.get(k(i)), l = e.length() || 1; n.setXYZ(i, e.x / l, e.y / l, e.z / l); } return g; }
export const G3 = { ball: new THREE.SphereGeometry(1, 18, 13), lo: new THREE.SphereGeometry(1, 8, 6), box: new THREE.BoxGeometry(1, 1, 1), cyl: new THREE.CylinderGeometry(1, 1, 1, 14), tube: new THREE.CylinderGeometry(1, 1, 1, 7), cone: new THREE.ConeGeometry(1, 1, 7), disc: new THREE.CylinderGeometry(1, 1, 1, 20), ring: new THREE.TorusGeometry(1, .22, 7, 18), ...Object.fromEntries([['puff', 2], ['puffLo', 1]].map(([name, det]) => { const g = new THREE.IcosahedronGeometry(1, det), p = g.attributes.position; for (let i = 0; i < p.count; i++) { _p.fromBufferAttribute(p, i); const k = 1 + .22 * Math.sin(_p.x * 5 + 1) * Math.sin(_p.y * 6) + .16 * Math.sin(_p.z * 7 + _p.x * 3); p.setXYZ(i, _p.x * k, _p.y * k * .85, _p.z * k); } smooth(g); return [name, g]; })) };
const CLOTH = [0, 0, 1], STEEL = [1, 0, 0]; export const MT = { cloth: CLOTH, steel: STEEL, wood: [.08, 0, .25], button: [.7, 0, 0], glow: [0, 1.6, 0], bone: [.12, 0, .1] };
export class Geo {
  constructor() { this.P = []; this.N = []; this.C = []; this.M = []; this.I = []; }
  add(g, { p = [0, 0, 0], r = [0, 0, 0], q = null, s = 1, c = [1, 1, 1], m = CLOTH } = {}) {
    if (typeof s === 'number') s = [s, s, s]; _m.compose(_p.set(...p), q || _q.setFromEuler(_e.set(...r)), _s.set(...s)); _n3.getNormalMatrix(_m); const a = g.attributes.position, n = g.attributes.normal, b = this.P.length / 3, v = V();
    for (let i = 0; i < a.count; i++) { v.fromBufferAttribute(a, i).applyMatrix4(_m); this.P.push(v.x, v.y, v.z); v.fromBufferAttribute(n, i).applyMatrix3(_n3).normalize(); this.N.push(v.x, v.y, v.z); this.C.push(...c); this.M.push(...m); }
    if (g.index) for (let i = 0; i < g.index.count; i++) this.I.push(b + g.index.getX(i)); else for (let i = 0; i < a.count; i++) this.I.push(b + i); return this; }
  // a row of thread along a curve: f(t) gives a point, up(t) which way is out
  stitch(f, n, c = [.05, .03, .03], len = .022, th = .0045, cross = true) { for (let i = 0; i < n; i++) { const t = (i + .5) / n, a = f(t), b = f(Math.min(1, t + .01)), d = V(b[0] - a[0], b[1] - a[1], b[2] - a[2]).normalize(), o = V(...a).normalize(), x = cross ? V().crossVectors(d, o).normalize() : d; if (!isFinite(x.x) || x.lengthSq() < .5) continue; this.add(G3.box, { p: a, q: new THREE.Quaternion().setFromUnitVectors(V(1, 0, 0), x), s: [len, th, th], c, m: [0, 0, .3] }); } return this; }
  // a round button with four holes, facing out along d
  button(p, d, r, c) { const q = new THREE.Quaternion().setFromUnitVectors(V(0, 1, 0), V(...d).normalize()), at = (x, y, z) => { const v = V(x, y, z).applyQuaternion(q); return [p[0] + v.x, p[1] + v.y, p[2] + v.z]; }; this.add(G3.disc, { p, q, s: [r, r * .35, r], c, m: MT.button }); this.add(G3.ring, { p: at(0, r * .18, 0), q: q.clone().multiply(new THREE.Quaternion().setFromAxisAngle(V(1, 0, 0), Math.PI / 2)), s: [r * .82, r * .82, r * .7], c, m: MT.button }); for (const [x, z] of [[-1, -1], [1, -1], [-1, 1], [1, 1]]) this.add(G3.tube, { p: at(x * r * .24, r * .2, z * r * .24), q, s: [r * .1, r * .05, r * .1], c: [.8, .75, .6], m: [0, 0, 0] }); return this; }
  build() { const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(this.P, 3)); g.setAttribute('normal', new THREE.Float32BufferAttribute(this.N, 3)); g.setAttribute('col', new THREE.Float32BufferAttribute(this.C, 3)); g.setAttribute('mt', new THREE.Float32BufferAttribute(this.M, 3)); g.setIndex(this.I); g.computeBoundingSphere(); return g; }
  mesh() { return new THREE.Mesh(this.build(), dynMat()); }
}
// words on a card: signs, the wrist display, the menu in a headset
export class Board {
  constructor(w, h, px = 256, o = {}) { const c = this.c = document.createElement('canvas'); c.width = w * px; c.height = h * px; this.x = c.getContext('2d'); this.t = new THREE.CanvasTexture(c); this.t.colorSpace = THREE.NoColorSpace; this.t.anisotropy = 4; this.m = new THREE.ShaderMaterial({ uniforms: { t: { value: this.t }, a: { value: 1 }, uFade: o.free ? { value: 1 } : U.uFade }, transparent: true, depthTest: !o.top, depthWrite: false, vertexShader: 'varying vec2 u; void main(){ u = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }', fragmentShader: 'uniform sampler2D t; uniform float a, uFade; varying vec2 u; void main(){ vec4 c = texture2D(t, u); if (c.a * a < .01) discard; c.rgb /= max(c.a, .01); gl_FragColor = vec4(c.rgb * uFade, c.a * a); }', premultipliedAlpha: false }); this.t.premultiplyAlpha = true; this.mesh = new THREE.Mesh(new THREE.PlaneGeometry(w, h), this.m); if (o.top) this.mesh.renderOrder = 50; this.px = px; this.w = c.width; this.h = c.height; }
  draw(f) { const x = this.x; x.clearRect(0, 0, this.w, this.h); f(x, this.w, this.h); this.t.needsUpdate = true; return this; }
}
export const FONT = '"Chewy", "Comic Neue", "Trebuchet MS", sans-serif';
