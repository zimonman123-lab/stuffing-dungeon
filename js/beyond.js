// Behind the last door you can see through there is always another room. It is not built: from the direction you look, the picture works out which wall you would be looking at, and how far down the hall the torches are.
import * as THREE from 'three';
import { V, U } from './common.js';
import { COMMON, LAYER } from './surface.js';
const _m = new THREE.Matrix4(), TURN = new THREE.Matrix4().makeRotationY(Math.PI);
const FS = COMMON + /* glsl */`
uniform sampler2DArray tA, tN; uniform vec3 uLay, uLamp, uAmb, uWt, uFt; uniform vec4 uFr; in vec3 vL, vE; in vec3 vS; out vec4 o;
void main(){ vec3 D = normalize(vL - vE) + vec3(1e-5, 2e-5, 1.5e-5), p = vec3(vL.xy, 0.), lo = vec3(-2.1, 0., -10.5), hi = vec3(2.1, 3.3, 0.), m = max((lo - p) / D, (hi - p) / D); float t = min(min(m.x, m.y), m.z), d = distance(vL, vE) + t; vec3 h = p + D * t, N, T, tint = uWt; vec2 uv; float lay = uLay.x, b = 9., deep = 0.;
  // another door at the end of it, and a passage behind that. b: how far beside the opening
  if (t == m.z && D.z < 0.) { b = max(abs(h.x) - 1.2, h.y - 2.7 + (lay == ${LAYER.castle}. ? .30 : 0.) * h.x * h.x); if (b < 0.) { p = h; lo = vec3(-1.2, 0., -14.4); hi = vec3(1.2, 2.7, -10.5); m = max((lo - p) / D, (hi - p) / D); t = min(min(m.x, m.y), m.z); d += t; h = p + D * t; deep = -10.5 - h.z; } }
  if (t == m.y) { N = vec3(0., -sign(D.y), 0.); T = vec3(1., 0., 0.); uv = h.xz; lay = D.y < 0. ? uLay.y : uLay.z; if (D.y < 0.) tint = uFt; if (lay == ${LAYER.planks}.) uv = uv.yx; } else if (t == m.x) { N = vec3(-sign(D.x), 0., 0.); T = vec3(0., 0., 1.); uv = h.zy; } else { N = vec3(0., 0., 1.); T = vec3(1., 0., 0.); uv = h.xy; if (b > 0. && b < .24) { lay = uFr.w; tint = uFr.rgb; uv = b > abs(h.x) - 1.2 ? h.xy : h.yx; } }
  float lod = log2(max(d * .30 / max(abs(dot(N, D)), .08), 1.)); vec3 q = vec3(uv / vec2(4., 2.) + vS.xy, lay); vec4 a = textureLod(tA, q, lod), n = textureLod(tN, q, lod); vec3 E = (uAmb * 2. + uLamp * .030 * exp(h.z * .06)) * exp(-deep * .55); N = normalize(N + T * (n.x * 2. - 1.) * .7 + cross(N, T) * (n.y * 2. - 1.) * .7);
  // three lamps, on alternating walls. how far along they hang differs from door to door
  for (int i = 0; i < 3; i++) { vec3 L = vec3((mod(float(i) + floor(vS.z * 2.), 2.) - .5) * 3.7, 2.1, -1.6 - float(i) * 3.3 - vS.z * 1.2) - h; float e = dot(L, L); E += uLamp * max(dot(N, L) * inversesqrt(e + .01), 0.) / (e + .5) * (.8 + .2 * n.z); }
  // the frame stands out from the wall. the passage turns off to one side, and somewhere round that corner burns another torch
  if (deep > 0.) { float s = vS.y < .5 ? -1.2 : 1.2; vec3 g = h - vec3(s, 1.3, -14.4); E = E * exp(-deep * .16) + uLamp * .20 * exp(-length(g) * 1.35) * (t == m.x && h.x * s > 0. ? 0. : 1.); } else if (b < 9.) E *= 1. - .6 * exp(-abs(b - .25) * 34.) - .35 * exp(-b * 50.);
  o = finish(a.rgb * a.rgb * tint * E * n.z * flick(vS * 9.), d); }`;
export class Beyond {
  constructor(scene, n = 4) { const g = new THREE.PlaneGeometry(3.3, 3.3).translate(0, 1.55, 0), u = this.u = { ...U, uLay: { value: V() }, uLamp: { value: V() }, uAmb: { value: V() }, uWt: { value: V() }, uFt: { value: V() }, uFr: { value: new THREE.Vector4() } }; this.mat = new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, uniforms: u, vertexShader: 'out vec3 vL, vE, vS; float h(float x){ return fract(sin(x * 91.7) * 4371.3); } void main(){ vL = position; vec3 c = modelMatrix[3].xyz; vE = transpose(mat3(modelMatrix)) * (cameraPosition - c); float s = dot(c, vec3(1.7, .3, 2.9)); vS = vec3(h(s), h(s + 1.), h(s + 2.)); gl_Position = projectionMatrix * viewMatrix * modelMatrix * vec4(position, 1.); }', fragmentShader: FS });
    this.l = Array.from({ length: n }, () => { const m = new THREE.Mesh(g, this.mat); m.matrixAutoUpdate = false; m.visible = false; m.frustumCulled = false; scene.add(m); return m; }); }
  floor(th) { const u = this.u; u.uLay.value.set(LAYER[th.wall], LAYER[th.floor], LAYER[th.ceil]); u.uLamp.value.set(...th.light); u.uAmb.value.set(...th.amb); u.uWt.value.set(...th.wt); u.uFt.value.set(...th.ft); th.wall === 'castle' ? u.uFr.value.set(...th.wt, LAYER.stone) : th.wall === 'iron' ? u.uFr.value.set(.62, .46, .36, LAYER.iron) : u.uFr.value.set(.60, .44, .33, LAYER.planks); }
  // m: where the door stands. it opens toward its own -z
  put(i, m, back) { const o = this.l[i]; if (!o) return; o.matrix.copy(m); if (back) o.matrix.multiply(TURN); o.matrixWorld.copy(o.matrix); o.visible = true; }
  show(ends, more) { let i = 0; for (const [R, back] of ends) this.put(i++, R.group.matrixWorld, back); if (more) for (const m of more) this.put(i++, m, false); for (; i < this.l.length; i++) this.l[i].visible = false; }
  hide() { for (const m of this.l) m.visible = false; }
}
// where the next room would start, for a room that has none
export const gap = (R, q) => R.group.matrixWorld.clone().multiply(_m.makeRotationY((q.t || 0) * Math.PI / 2).setPosition(q.x, q.y, q.z));
