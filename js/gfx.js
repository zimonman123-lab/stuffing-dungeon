// The part of the drawing that is not walls: things that move and carry their own light, fire, glue, and cards with words on them.
import * as THREE from 'three';
import { V, U, Q, LOW } from './common.js';
import { COMMON, VCOM, SPEC, solidMat, cardMat, LAYER, loadSurfaces, picture, img, get, LOAD, Pass, AMB, ambU, roomU, SHADOW } from './surface.js';
import { Fire, loadFire } from './fire.js';
import { G3, MT, Geo, Stat, Cards, smooth } from './geo.js';
import { Baker } from './bake.js';
import { dress, build, mirror, lightAt } from './arch.js';
export { V, U, Q, LOW, LAYER, COMMON, VCOM, SPEC, solidMat, loadSurfaces, picture, img, get, LOAD, Pass, AMB, ambU, roomU, SHADOW, G3, MT, Geo, Stat, Cards, smooth, Fire, loadFire, cardMat, Baker, dress, build, mirror, lightAt };
const { clamp, lerp } = THREE.MathUtils, _p = V(), _c = V();

// ---------------------------------------------------------------- light for whatever moves
export const NOW = { rooms: [], frame: 0, cast: new Set(), eye: V(), pass: false };
export const roomAt = (p, last) => last?.inside(p, .05) && last.air3 ? last : NOW.rooms.find(R => R.air3 && R.inside(p, .05)) || last;
// called just before a thing is drawn, so only what can be seen costs anything
export function shine(m, p) { if (m.frame === NOW.frame) return; m.frame = NOW.frame; const R = m.R = roomAt(p, m.R), u = m.uniforms; if (!R?.ru) return; const A = u.uAC.value; lightAt(R, p, A); const L = i => A[i].x * .3 + A[i].y * .59 + A[i].z * .11; u.uAD.value.set(L(0) - L(1), L(2) - L(3), L(4) - L(5)); let b = 0; for (let i = 1; i < 6; i++) if (L(i) > L(b)) b = i; u.uAL.value.copy(A[b]); if (u.tE) for (const k of ['tE', 'uRL', 'uRH', 'uRC']) u[k].value = R.ru[k].value; }
const before = function (r, s, c, g, m) { if (NOW.pass) return; _p.copy(this.geometry.boundingSphere?.center || _p.set(0, 0, 0)).applyMatrix4(this.matrixWorld); shine(m, _p); };
export function mesh(geo, o = {}) { const m = new THREE.Mesh(geo, o.mat || solidMat(o)); m.onBeforeRender = before; if (o.cast !== false) NOW.cast.add(m); return m; }
Geo.prototype.mesh = function (o) { return mesh(this.build(), o); };
// the same, boiled down to a colour and a direction, for things that are drawn by the hundred
const A6 = Array.from({ length: 6 }, () => V()), LU = a => a.x * .3 + a.y * .59 + a.z * .11;
export function litAt(R, p, c, d) { lightAt(R, p, A6); c.set(0, 0, 0); for (const a of A6) c.add(a); c.multiplyScalar(1 / 6); const m = Math.max(1e-4, LU(c) * 2); d.set(LU(A6[0]) - LU(A6[1]), LU(A6[2]) - LU(A6[3]), LU(A6[4]) - LU(A6[5])).multiplyScalar(1 / m); }

// ---------------------------------------------------------------- hot glue: thick, shiny, and it breathes
export const glueMat = (ru, col) => new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, uniforms: { ...U, ...ru, uCol: { value: V(...col) } }, vertexShader: 'out vec3 vP; void main(){ vec4 w = modelMatrix * vec4(position, 1.); vP = w.xyz; gl_Position = projectionMatrix * viewMatrix * w; }', fragmentShader: COMMON + SPEC + /* glsl */`uniform vec3 uCol; in vec3 vP; out vec4 o;
float hgt(vec2 p){ vec2 q = p + vec2(noise(p * .7 + uTime * .03), noise(p * .7 + 40. - uTime * .025)) * 1.6; return noise(q * 1.1 + uTime * .02) * .50 + noise(q * 2.6 - uTime * .03) * .30 + noise(q * 6.) * .12; }
vec2 h2(vec2 i){ return vec2(hash(i + 3.1), hash(i + 17.7)); }
void main(){ vec2 p = vP.xz; vec3 v = cameraPosition - vP; float dist = length(v); v /= max(dist, .001); float e = .02 + dist * .004, h = hgt(p); vec3 N = normalize(vec3((h - hgt(p + vec2(e, 0.))) / e * .13, 1., (h - hgt(p + vec2(0., e))) / e * .13)); float thin = smoothstep(.30, .72, h), rim = 0., pop = 0.;
  for (int k = 0; k < 2; k++) { vec2 g = p * (k == 0 ? 1.15 : 2.7) + float(k) * 7.3, i = floor(g), r = h2(i), c = i + .5 + (h2(i + 9.) - .5) * .34; float t = fract(uTime * (.05 + .09 * r.x) + r.y * 5.), R = (.10 + .22 * r.x * r.x) * smoothstep(0., .75, t); vec2 d = (g - c) / max(R, .001); float q = dot(d, d); if (q < 1. && t < .95) { N = normalize(vec3(d.x, sqrt(max(1. - q, 0.)) * .9 + .12, d.y)); thin = mix(thin, 1., .55 * (1. - q)); rim = max(rim, smoothstep(.72, 1., q) * .5); } else if (t >= .95) { float w = (t - .95) * 20., x = sqrt(q); pop = max(pop, (1. - w) * exp(-pow((x - .9 - w * .8) * 5., 2.))); } }
  N = normalize(N + vec3(pop * .3, 0., pop * .2)); float nv = max(dot(N, v), 0.), f5 = 1. - nv; f5 *= f5 * f5 * f5 * f5; vec3 c = uCol * uCol * .06 + uCol * (.055 + .20 * thin + .16 * thin * thin * thin + rim * .16 + pop * .18) * (.55 + .45 * nv); vec3 R = reflect(-v, N); R.y = abs(R.y); c += seen(vP, R, .06) * (.06 + .94 * f5) * 1.5; c += spot(vP, N, uDynP, uDynC, .2) * uCol * .1; o = finish(c, dist); }` });

// ---------------------------------------------------------------- brush strokes on wood, lit like everything else
export const HAND = '"Caveat Brush", "Segoe Print", "Bradley Hand", cursive';
export class Paint {
  constructor(text, w, h, size, col = [.82, .77, .64], font = HAND) { const px = 240, c = document.createElement('canvas'), x = c.getContext('2d'), L = text.split('\n'); c.width = Math.round(w * px); c.height = Math.round(h * px); x.fillStyle = '#000'; x.fillRect(0, 0, c.width, c.height); x.fillStyle = '#fff'; x.textAlign = 'center'; x.textBaseline = 'middle'; let s = size * px * 1.12; x.font = `${s}px ${font}`; const m = Math.max(...L.map(l => x.measureText(l).width)); if (m > c.width - 16) s *= (c.width - 16) / m; if (s * 1.02 * L.length > c.height) s = c.height / L.length / 1.02; x.font = `${s}px ${font}`; L.forEach((l, i) => c.width && x.fillText(l, c.width / 2 + (Math.random() - .5) * 8, c.height / 2 + (i - (L.length - 1) / 2) * s * 1.0)); const t = this.t = new THREE.CanvasTexture(c); t.format = THREE.RedFormat; t.internalFormat = 'R8'; t.colorSpace = THREE.NoColorSpace; t.anisotropy = 4;
    this.m = new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -4, uniforms: { ...U, ...ambU(), t: { value: t }, uCol: { value: V(...col) } }, vertexShader: 'out vec3 vP, vN, vL; out vec2 vU; void main(){ vec4 w = modelMatrix * vec4(position, 1.); vP = w.xyz; vL = position; vN = normalize(mat3(modelMatrix) * normal); vU = uv; gl_Position = projectionMatrix * viewMatrix * w; }', fragmentShader: COMMON + AMB + /* glsl */`uniform sampler2D t; uniform vec3 uCol; in vec3 vP, vN, vL; in vec2 vU; out vec4 o; void main(){ float a = texture(t, vU).r; if (a < .02) discard; vec2 p = vL.xy; float g = noise(vec2(p.x * 9., p.y * 160.)) * .55 + noise(p * 60.) * .45, chip = smoothstep(.10, .34, g + (noise(p * 9.) - .5) * .28); a *= .42 + .58 * chip; vec3 E = amb(normalize(vN)) * flick(vP); o = vec4(finish(uCol * uCol * E * (.75 + .5 * g), distance(cameraPosition, vP)).rgb, a * .93); }` }); this.mesh = mesh(new THREE.PlaneGeometry(w, h), { mat: this.m, cast: false }); this.mesh.geometry.computeBoundingSphere(); }
  free() { this.t.dispose(); this.m.dispose(); this.mesh.geometry.dispose(); }
}

// ---------------------------------------------------------------- words on a card: signs, the wrist display, the menu in a headset
export class Board {
  constructor(w, h, px = 256, o = {}) { const c = this.c = document.createElement('canvas'); c.width = w * px; c.height = h * px; this.x = c.getContext('2d'); this.t = new THREE.CanvasTexture(c); this.t.colorSpace = THREE.NoColorSpace; this.t.anisotropy = 4; this.m = new THREE.ShaderMaterial({ uniforms: { t: { value: this.t }, a: { value: 1 }, uFade: o.free ? { value: 1 } : U.uFade }, transparent: true, depthTest: !o.top, depthWrite: false, vertexShader: 'varying vec2 u; void main(){ u = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }', fragmentShader: 'uniform sampler2D t; uniform float a, uFade; varying vec2 u; void main(){ vec4 c = texture2D(t, u); if (c.a * a < .01) discard; c.rgb /= max(c.a, .01); gl_FragColor = vec4(c.rgb * uFade, c.a * a); }', premultipliedAlpha: false }); this.t.premultiplyAlpha = true; this.mesh = new THREE.Mesh(new THREE.PlaneGeometry(w, h), this.m); if (o.top) this.mesh.renderOrder = 50; this.px = px; this.w = c.width; this.h = c.height; }
  draw(f) { const x = this.x; x.clearRect(0, 0, this.w, this.h); f(x, this.w, this.h); this.t.needsUpdate = true; return this; }
}
export const FONT = '"Stitched Roman", "Iowan Old Style", "Palatino Linotype", Palatino, Georgia, serif', BLACK = '"Grenze Gotisch", "Stitched Roman", Georgia, serif';
// the same leather, brass and cotton the page uses, for what is drawn on a canvas
export const UI = {}; export const loadUI = base => Promise.all(['card', 'patch', 'brass', 'cotton', 'button', 'key'].map(async k => { UI[k] = await img(`${base}/ui/${k}.webp`); }));
export function nine(x, k, X, Y, W, H, c, s) { const im = UI[k]; if (!im) return; const b = c * s, cut = (o, L, q) => { const m = q - 2 * c, l = L - 2 * b, n = Math.max(1, Math.round(l / (m * s))); return [[0, c, o, b], ...Array.from({ length: n }, (_, i) => [c, m, o + b + i * l / n, l / n]), [q - c, c, o + L - b, b]]; }; for (const [sy, sh, dy, dh] of cut(Y, H, im.height)) for (const [sx, sw, dx, dw] of cut(X, W, im.width)) x.drawImage(im, sx, sy, sw, sh, dx, dy, dw + .4, dh + .4); }
