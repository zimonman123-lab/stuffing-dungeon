// Stone, wood, iron and cloth: loads the sculpted surfaces and shades everything that is made of them.
import * as THREE from 'three';
import { U, V, LOW } from './common.js';
export const LAYERS = ['castle', 'flags', 'planks', 'iron', 'rock', 'padding', 'steel', 'stone', 'cloth'], LAYER = Object.fromEntries(LAYERS.map((k, i) => [k, i]));
// roughly how much light each one gives back, for the light that bounces
export const ALB = { castle: [.17, .145, .115], flags: [.13, .115, .095], planks: [.095, .058, .033], iron: [.10, .115, .085], rock: [.10, .07, .055], padding: [.26, .20, .15], steel: [.12, .11, .10], stone: [.18, .155, .125], cloth: [.36, .28, .19] };
export let BLOCKS = {};

// ---------------------------------------------------------------- shared by every shader
export const VCOM = /* glsl */`
precision highp float; precision highp int; precision highp sampler2DArray; precision highp sampler2D; precision highp samplerCube; precision highp sampler2DShadow;
uniform float uTime, uFogD, uFade, uHurt, uLin, uExp; uniform vec3 uFog, uDynP, uDynC, uLampP, uLampC;
float hash(vec2 p){ p = fract(p * vec2(123.34, 345.45)); p += dot(p, p + 34.345); return fract(p.x * p.y); }
float noise(vec2 p){ vec2 i = floor(p), f = fract(p); f = f * f * (3. - 2. * f); return mix(mix(hash(i), hash(i + vec2(1., 0.)), f.x), mix(hash(i + vec2(0., 1.)), hash(i + vec2(1., 1.)), f.x), f.y); }
float lum(vec3 c){ return dot(c, vec3(.3, .59, .11)); }
vec3 unE(vec3 s){ vec3 x = s * s; return .5 * x / max(1. - x, .02); }
vec3 enE(vec3 e){ e = max(e, 0.); return sqrt(e / (e + .5)); }
float flick(vec3 P){ float a = dot(P.xz, vec2(.21, .27)); return .9 + .2 * noise(vec2(uTime * 5.5, a)) * noise(vec2(uTime * 2.1 + 9., a * 1.7)) + .06 * sin(uTime * 17. + a * 9.) * noise(vec2(uTime * 1.3, a + 40.)); }
vec3 spot(vec3 P, vec3 N, vec3 lp, vec3 lc, float wrap){ vec3 l = lp - P; float d2 = dot(l, l) + .01; return lc * max((dot(N, l) * inversesqrt(d2) + wrap) / (1. + wrap), 0.) / (d2 + .12); }
// haze, then film
// very bright things are squeezed by their strongest colour first, so a wall right beside a flame stays warm instead of going white
vec3 film(vec3 c){ c = max(c, 0.) * uExp; float m = max(max(c.r, c.g), c.b); if (m > .3) c *= (.3 + .5 * (1. - exp((.3 - m) * 2.)) + .05 * max(m - 2.5, 0.)) / m; vec3 q = c * (2.51 * c + .15) / (c * (2.43 * c + .62) + .17); return clamp(mix(vec3(lum(q)), q, .93), 0., 1.); }`;
export const COMMON = VCOM + /* glsl */`vec4 finish(vec3 c, float dist){ c = mix(uFog, c, exp(-dist * uFogD)); if (uLin > .5) return vec4(enE(c), 1.); c = film(c); c = mix(c, vec3(.82, .78, .72) * (.25 + c), uHurt * .4); c = pow(c, vec3(.4545)) * uFade; c = mix(c, c * c * (3. - 2. * c), .22); return vec4(c + (hash(gl_FragCoord.xy + fract(uTime)) - .5) / 255., 1.); }`;
// the one shadow that moves: cast by whatever stands in front of the strongest flame, and it stays in that room
const TAP = LOW ? 'float v = texture(tSh, s);' : 'float k = uShT * (1. + .6 * hash(gl_FragCoord.xy)); float v = .25 * (texture(tSh, s + vec3(k, k * .4, 0.)) + texture(tSh, s + vec3(-k * .4, k, 0.)) + texture(tSh, s + vec3(-k, -k * .4, 0.)) + texture(tSh, s + vec3(k * .4, -k, 0.)));';
export const SHADOW = /* glsl */`
uniform sampler2DShadow tSh; uniform mat4 uShM; uniform vec3 uShP, uShC, uShL, uShH; uniform float uShK, uShT;
float shade(vec3 P, vec3 N, float have){ if (uShK < .01 || any(lessThan(P, uShL)) || any(greaterThan(P, uShH))) return 1.; vec3 l = uShP - P; float d2 = dot(l, l); float e = lum(uShC) * max(dot(N, l) * inversesqrt(d2 + 1e-4), 0.) / (d2 + .45); if (e < .002) return 1.; vec4 q = uShM * vec4(P + N * .022, 1.); if (q.w <= .05) return 1.; vec3 s = q.xyz / q.w; if (s.x < .005 || s.x > .995 || s.y < .005 || s.y > .995 || s.z > 1.) return 1.; ${TAP} return 1. - (1. - v) * uShK * .94 * min(e / (have + .0005), 1.); }`;
export const SPEC = /* glsl */`
float ggx(vec3 N, vec3 L, vec3 v, float r){ vec3 h = normalize(L + v + 1e-4); float nh = max(dot(N, h), 0.), lh = max(dot(L, h), .1), a = max(r * r, .012), a2 = a * a, d = nh * nh * (a2 - 1.) + 1.0001; return min(a2 / (d * d * max(.1, lh * lh) * (a * 4. + 2.)), 30.); }
uniform samplerCube tE; uniform vec3 uRL, uRH, uRC;
// what the room looks like from here, as if its walls were a box
vec3 seen(vec3 P, vec3 R, float r){ vec3 q = R + vec3(1e-4, 2e-4, 1.5e-4), a = (uRH - P) / q, b = (uRL - P) / q, m = max(a, b); float t = clamp(min(min(m.x, m.y), m.z), .05, 40.); return unE(textureLod(tE, P + R * t - uRC, r * 6.).rgb); }
vec3 bump(vec3 N, vec3 P, vec2 uv, vec2 n){ vec3 a = dFdx(P), b = dFdy(P); vec2 s = dFdx(uv), t = dFdy(uv); vec3 p = cross(b, N), q = cross(N, a), T = p * s.x + q * t.x, B = p * s.y + q * t.y; return normalize(N * sqrt(max(1. - dot(n, n), .06)) + T * inversesqrt(dot(T, T) + 1e-14) * n.x + B * inversesqrt(dot(B, B) + 1e-14) * n.y); }`;

const NONE = new THREE.DataTexture(new Uint8Array([128, 128, 128, 255]), 1, 1); NONE.needsUpdate = true; const NCUBE = new THREE.CubeTexture(Array.from({ length: 6 }, () => { const c = document.createElement('canvas'); c.width = c.height = 1; return c; })); NCUBE.needsUpdate = true;
export const roomU = () => ({ tL: { value: NONE }, tD: { value: NONE }, uLs: { value: new THREE.Vector2(1, 1) }, tE: { value: NCUBE }, uRL: { value: V(-9, -9, -9) }, uRH: { value: V(9, 9, 9) }, uRC: { value: V() } });
// ---------------------------------------------------------------- what does not move: light comes from the bake
export const statMat = ru => new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, defines: { RIPS: LOW ? 2 : 4 }, uniforms: { ...U, ...ru }, vertexShader: VCOM + /* glsl */`
in vec4 nrm, tint; in vec2 luv, lm; uniform sampler2D tL, tD; uniform vec2 uLs; out vec3 vP, vN, vR; out vec2 vU, vM; out vec4 vT, vL, vD; flat out float vF;
void main(){ vec4 w = modelMatrix * vec4(position, 1.); vP = w.xyz; vR = position; vN = mat3(modelMatrix) * nrm.xyz; vU = luv; vT = tint; vF = nrm.w; vM = lm / 32. * uLs; vL = vD = vec4(0.); if (vF > .5) { ivec2 i = ivec2(lm / 32.); vL = texelFetch(tL, i, 0); vD = texelFetch(tD, i, 0); } gl_Position = projectionMatrix * viewMatrix * w; }`, fragmentShader: COMMON + SPEC + SHADOW + /* glsl */`
uniform sampler2DArray tA, tN; uniform sampler2D tL, tD; uniform vec4 uRip[RIPS]; in vec3 vP, vN, vR; in vec2 vU, vM; in vec4 vT, vL, vD; flat in float vF; out vec4 o;
uniform mat4 modelMatrix;
void main(){
  float L = floor(vT.a * 255. + .5), pl = step(99.5, L); vec3 q = vec3(vU, pl > .5 ? 8. : L); vec4 l = vF > .5 ? vL : texture(tL, vM), d = vF > .5 ? vD : texture(tD, vM), a = texture(tA, q), n = texture(tN, q, d.a * 2.6);
  if (L > 199.) { o = finish(vT.rgb * vT.rgb * 8., distance(cameraPosition, vP)); return; } if (pl > .5) { a.a = clamp(vU.x, .06, 1.); n = vec4(.5, .5, 1., 1.); }
  vec3 N0 = normalize(vN), v = cameraPosition - vP; float dist = length(v); v /= max(dist, .001); vec3 N = pl > .5 ? N0 : bump(N0, vP, vU, n.xy * 2. - 1.);
  // where it is wetter than stone can drink, water stands: dark, flat, a mirror, with a ring for every drop that falls in
  float wet = 0.; if (pl < .5) N = normalize(mix(N, N0, d.a * .5)); if (d.a > .6 && N0.y > .9 && L < 99.) { float up = (d.a - .76) * 5. + (.80 - n.z) * 1.1 + (noise(vP.xz * 9.) - .5) * .30 + (noise(vP.xz * 27.) - .5) * .10; wet = smoothstep(0., max(.05, min(fwidth(up), .5)), up); if (wet > .01) { vec3 W = N0; W.xz += (vec2(noise(vP.xz * 2.3 + uTime * .11), noise(vP.xz * 2.3 + 31. - uTime * .09)) - .5) * .012; for (int i = 0; i < RIPS; i++) { vec2 e = vP.xz - uRip[i].xz; float t = uTime - uRip[i].w, q = length(e); if (t < 0. || t > 2.4 || abs(vP.y - uRip[i].y) > .15) continue; float x = (q - t * .34) * 52.; W.xz += e / max(q, .02) * sin(x) * exp(-x * x * .035) * exp(-t * 1.7) * .20 * smoothstep(0., .03, q); } N = normalize(mix(N, normalize(W), wet)); } }
  vec3 D = mat3(modelMatrix) * (d.xyz * 2. - 1.); float dl = min(length(D), .97); D /= max(length(D), .001); float n0 = max(dot(N0, D), .14), n1 = max(dot(N, D), 0.);
  vec3 E = unE(l.rgb) * flick(vP); E *= shade(vP, N0, lum(E)); vec3 Ed = E * dl / n0; float ao = n.z; vec3 El = E * mix(1., min(n1 / n0, 2.6), dl);
  // l.a: grime and soot. d.a: damp
  float r = a.a, met = pl > .5 ? step(109.5, L) : abs(q.z - 6.) < .5 ? 1. - smoothstep(.46, .72, r) : 0.; vec3 alb = (pl > .5 ? vT.rgb * vT.rgb : a.rgb * a.rgb * vT.rgb * 2.) * (.25 + 1.05 * l.a); alb *= 1. - .36 * min(d.a, .8) * (1. - met); r = mix(max(r - d.a * .32, min(r, .31)), .03, wet); alb *= 1. - .22 * wet; ao = mix(ao, 1., wet);
  El += spot(vP, N, uDynP, uDynC, .1) + spot(vP, N, uLampP, uLampC, .25); vec3 F0 = mix(vec3(.04), alb * 1.25, met), c = alb * El * ao * (1. - met * .62);
  float nv = max(dot(N, v), 0.), f5 = 1. - nv; f5 *= f5 * f5 * f5 * f5; vec3 F = F0 + (max(vec3(1. - r), F0) - F0) * f5 + wet * .035; c += Ed * n1 * ggx(N, D, v, r) * F * ao * (1. - wet); vec3 R = reflect(-v, N); c += seen(vP, R, r) * F * ao * ao * (1. - r * .35) * (1. - met * .45);
  // fire and sparks that are there only for a moment, seen in water and in polished iron
  if (uDynC.r + uDynC.g > .01) { vec3 w = uDynP - vP; float h = max(dot(w, R), 0.), e = dot(w, w) - h * h, k = 1.6 + 40. * r * r; c += uDynC * 1.6 * exp(-e * 9. / k) / k * F * ao; }
  o = finish(c, dist); }` });

// cobwebs and stains: a grey picture says where there is something
export const cardMat = ru => new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, uniforms: { ...U, ...ru }, transparent: true, depthWrite: false, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -2, vertexShader: VCOM + /* glsl */`
in vec4 nrm, tint; in vec2 luv, lm; uniform sampler2D tL; out vec3 vP, vE; out vec2 vU; out vec4 vT; void main(){ vec4 w = modelMatrix * vec4(position, 1.); vP = w.xyz; vU = luv; vT = tint; vE = unE(texelFetch(tL, ivec2(lm / 32.), 0).rgb) * flick(vP); gl_Position = projectionMatrix * viewMatrix * w; }`, fragmentShader: COMMON + /* glsl */`
uniform sampler2D tC; in vec3 vP, vE; in vec2 vU; in vec4 vT; out vec4 o; void main(){ float a = texture(tC, vU).r * vT.a; if (a < .01) discard; o = vec4(finish(vT.rgb * vT.rgb * vE, distance(cameraPosition, vP)).rgb, a); }` });

// ---------------------------------------------------------------- what moves: light comes from the nearest measured points of the room
export const AMB = /* glsl */`uniform vec3 uAC[6], uAD, uAL; vec3 amb(vec3 n){ vec3 q = n * n; return q.x * uAC[n.x > 0. ? 0 : 1] + q.y * uAC[n.y > 0. ? 2 : 3] + q.z * uAC[n.z > 0. ? 4 : 5]; }`;
export const ambU = () => ({ uAC: { value: Array.from({ length: 6 }, () => V(.05, .05, .05)) }, uAD: { value: V(0, 1, 0) }, uAL: { value: V() } });
export const solidMat = (o = {}) => new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, side: o.two ? THREE.DoubleSide : THREE.FrontSide, alphaToCoverage: !!o.saw, defines: { ...(o.saw ? { SAW: LOW ? 4 : 8 } : {}) }, uniforms: { ...U, ...roomU(), ...ambU(), uHeat: { value: 0 }, uSpin: { value: 0 } }, vertexShader: VCOM + /* glsl */`
in vec4 nrm, tint; in vec2 luv; out vec3 vP, vN; out vec2 vU; out vec4 vT; out vec3 vI, vJ;
#ifdef USE_INSTANCING
in vec3 lit, lid;
#endif
void main(){ vec4 p = vec4(position, 1.); vec3 n = nrm.xyz; vI = vec3(-1.); vJ = vec3(0.);
#ifdef USE_INSTANCING
  p = instanceMatrix * p; n = mat3(instanceMatrix) * n; vI = lit; vJ = lid;
#endif
  vec4 w = modelMatrix * p; vP = w.xyz; vN = mat3(modelMatrix) * n; vU = luv; vT = tint; gl_Position = projectionMatrix * viewMatrix * w; }`, fragmentShader: COMMON + SPEC + SHADOW + AMB + /* glsl */`
uniform sampler2DArray tA, tN; uniform float uHeat, uSpin; in vec3 vP, vN; in vec2 vU; in vec4 vT; in vec3 vI, vJ; out vec4 o;
#ifdef SAW
// how far out the edge of the blade reaches, at a point between one tooth and the next
float tooth(float f){ f = fract(f); return f < .30 ? mix(1., .962, f / .30) : f < .56 ? mix(.962, .915, (f - .30) / .26) : f < .74 ? mix(.915, .872, (f - .56) / .18) : f < .86 ? .87 : f < .96 ? mix(.868, .92, (f - .86) / .10) : mix(.92, 1., (f - .96) / .04); }
#endif
void main(){
  float L = floor(vT.a * 255. + .5), glow = step(200., L); vec3 v = cameraPosition - vP; float dist = length(v); v /= max(dist, .001);
  if (glow > .5) { o = finish(vT.rgb * vT.rgb * 8., dist); return; }
#ifdef SAW
  // a ground steel blade, seen with an open shutter: everything on it is smeared along the turn
  if (abs(L - 112.) < .5) { float R = length(vU), A = atan(vU.y, vU.x) / 6.28318, cov = 0., rust = 0., slot = 0., mark = 0.; vec2 e = vU / max(R, .001); float jt = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453);
    for (int i = 0; i < SAW; i++) { float a = A + ((float(i) + jt) / float(SAW) - .5) * uSpin; cov += step(R, tooth(a * 30.)); float w = a * 6.28318; vec2 p = vec2(cos(w), sin(w)) * R; rust += noise(p * 5.5 + 3.) * .58 + noise(p * 19.) * .42; float b = (fract(a * 6. - .17 - (.86 - R) * .42) - .5) * R * 1.047, h = length(vec2(b, R - .645)); slot += max(step(abs(b), .0075) * step(.645, R) * step(R, .87), step(h, .018)); }
    float k = 1. / float(SAW); cov *= k; rust *= k; slot *= k; if (cov < .04) discard; float s1 = noise(vec2(R * 420., A * 2.)), s2 = noise(vec2(R * 70., 4.)), hot = smoothstep(.62, .84, R); rust = smoothstep(.66, .84, rust + (.42 - R) * .26 + s2 * .10); float tip = smoothstep(.875, .90, R);
    vec3 N = normalize(gl_FrontFacing ? vN : -vN), X = dFdx(vP), Y = dFdy(vP); vec2 a = dFdx(vU), b = dFdy(vU); float det = a.x * b.y - a.y * b.x; vec3 T = (X * b.y - Y * a.y) / (det + sign(det) * 1e-9), B = (Y * a.x - X * b.x) / (det + sign(det) * 1e-9), out3 = normalize(T * e.x + B * e.y + 1e-9), rnd3 = normalize(cross(N, out3) + 1e-9);
    vec3 steel = vec3(.66, .64, .62) * (.70 + .34 * s1 + .18 * s2); steel = mix(steel, vec3(.42, .33, .23), hot * .28 * (1. - tip)); steel = mix(steel, vec3(.72, .70, .67), tip * .7); vec3 E = amb(N) * flick(vP); float sh = shade(vP, N, lum(E)); E = E * sh + spot(vP, N, uDynP, uDynC, .15) + spot(vP, N, uLampP, uLampC, .25);
    // grooves run round the axle, so light smears outward from it: the bow tie every blade wears
    vec3 D = normalize(uAD + 1e-4), H = normalize(D + v + 1e-4); vec3 q = vec3(dot(H, rnd3) / .17, dot(H, out3) / .75, max(dot(H, N), .05)); float g = exp(-(q.x * q.x + q.y * q.y) / (q.z * q.z)) * step(0., dot(N, D)) * (.7 + .6 * s1); vec3 en = vec3(0.); for (int i = -1; i < 2; i++) en += seen(vP, reflect(-v, normalize(N + out3 * (float(i) * .24 + (s1 - .5) * .10))), .30); en /= 3.;
    float nv = max(dot(N, v), 0.), f5 = 1. - nv; f5 *= f5 * f5 * f5 * f5; vec3 F = steel + (1. - steel) * f5 * .7, c = F * (en * 1.2 + uAL * sh * g * 2.6 + E * .42); vec3 l2 = uDynP - vP; c += F * uDynC / (dot(l2, l2) + .3) * exp(-pow(dot(normalize(normalize(l2 + 1e-4) + v), rnd3) / .11, 2.)) * .5; c = mix(c, vec3(.15, .062, .028) * (.6 + .8 * s2) * E * 1.1, rust * .75 * (1. - tip * .7)); c *= 1. - .94 * slot; c *= .55 + .45 * smoothstep(.30, .40, R); o = vec4(finish(c, dist).rgb, cov); return; }
#endif
  // 100 and up: smooth stuff, with the gloss in the picture coordinate
  float plain = step(100., L); vec3 q = vec3(vU, plain > .5 ? 8. : L); vec4 a = texture(tA, q), n = texture(tN, q); vec3 N0 = normalize(gl_FrontFacing ? vN : -vN), N = N0; float r = a.a, met = 0., ao = n.z; vec3 alb = a.rgb * a.rgb * vT.rgb * 2.;
  if (plain > .5) { r = clamp(vU.x, .06, 1.); met = step(110., L); alb = vT.rgb * vT.rgb; ao = 1.; } else { N = bump(N0, vP, vU, n.xy * 2. - 1.); if (abs(L - 6.) < .5) { met = 1. - smoothstep(.46, .72, r); } }
  bool one = vI.x < 0.; vec3 E = one ? amb(N) : vI * max(1. + dot(vJ, N), .05); E *= flick(vP); float s = shade(vP, N0, lum(E)); E *= s; E += spot(vP, N, uDynP, uDynC, .15) + spot(vP, N, uLampP, uLampC, .25);
  vec3 F0 = mix(vec3(.045), alb * 1.2, met); float nv = max(dot(N, v), 0.), f5 = 1. - nv; f5 *= f5 * f5 * f5 * f5; vec3 F = F0 + (max(vec3(1. - r), F0) - F0) * f5;
  vec3 c = alb * E * ao * (1. - met * .55), D = normalize((one ? uAD : vJ) + 1e-4), Lc = one ? uAL : vI * (1. + length(vJ)); c += Lc * s * max(dot(N, D), 0.) * ggx(N, D, v, r) * F * ao; vec3 ld = uDynP - vP; c += uDynC / (dot(ld, ld) + .3) * ggx(N, normalize(ld + 1e-4), v, r) * F * .5; c += seen(vP, reflect(-v, N), r) * F * ao * ao * (1. - met * .4);
  c += vec3(2.4, .5, .08) * uHeat * uHeat * (.4 + .6 * a.r);
  o = finish(c, dist); }` });

// ---------------------------------------------------------------- loading
export const LOAD = { n: 0, all: 0 }; export const get = async (u, how) => { LOAD.all++; const r = await fetch(u); if (!r.ok) throw new Error(u); const b = await r[how](); LOAD.n++; return b; };
export const img = async u => { const b = await get(u, 'blob'); if (self.createImageBitmap) try { return await createImageBitmap(b, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' }); } catch { } return await new Promise((ok, no) => { const i = new Image(); i.onload = () => ok(i); i.onerror = no; i.src = URL.createObjectURL(b); }); };
export async function picture(u, o = {}) { const t = new THREE.Texture(await img(u)); t.flipY = false; t.generateMipmaps = o.mip !== false; t.minFilter = o.mip === false ? THREE.LinearFilter : THREE.LinearMipmapLinearFilter; t.magFilter = THREE.LinearFilter; t.wrapS = t.wrapT = o.wrap ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping; t.anisotropy = o.an || 1; t.needsUpdate = true; return t; }
export const TRI = (() => { const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute([-1, -1, 0, 3, -1, 0, -1, 3, 0], 3)); g.boundingSphere = new THREE.Sphere(V(), 1e9); return g; })();
export class Pass {        // draw one picture-sized triangle
  constructor(frag, uniforms = {}, o = {}) { this.u = uniforms; this.m = new THREE.RawShaderMaterial({ glslVersion: THREE.GLSL3, uniforms, vertexShader: 'in vec3 position; out vec2 vUv; void main(){ vUv = position.xy * .5 + .5; gl_Position = vec4(position.xy, 0., 1.); }', fragmentShader: 'precision highp float; precision highp int; precision highp sampler2D; precision highp sampler2DArray; in vec2 vUv;\n' + frag, depthTest: false, depthWrite: false, ...(o.add ? { blending: THREE.CustomBlending, blendEquation: THREE.AddEquation, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor, blendSrcAlpha: THREE.OneFactor, blendDstAlpha: THREE.OneFactor } : { blending: THREE.NoBlending }) }); this.s = new THREE.Scene(); const q = new THREE.Mesh(TRI, this.m); q.frustumCulled = false; this.s.add(q); this.c = new THREE.Camera(); }
  run(r, rt, layer = 0) { const x = r.xr.enabled, ac = r.autoClear, was = r.getRenderTarget(); r.xr.enabled = false; r.autoClear = false; r.setRenderTarget(rt, layer); r.render(this.s, this.c); r.setRenderTarget(was); r.autoClear = ac; r.xr.enabled = x; }
}
// every surface goes into two stacks of pictures: colour with roughness, slope with shade
export async function loadSurfaces(r, base, hi, onStep) {
  const d = `${base}/tex/${hi ? 'hi' : 'lo'}/`, W = hi ? 2048 : 1024, H = W / 2, n = LAYERS.length; let done = 0; BLOCKS = await (await fetch(`${base}/tex/blocks.json`)).json();
  const mk = () => { const t = new THREE.WebGLArrayRenderTarget(W, H, n, { depthBuffer: false, minFilter: THREE.LinearMipmapLinearFilter, magFilter: THREE.LinearFilter, wrapS: THREE.RepeatWrapping, wrapT: THREE.RepeatWrapping, generateMipmaps: true, anisotropy: Math.min(hi ? 8 : 2, r.capabilities.getMaxAnisotropy()) }); t.texture.mipmapsAutoUpdate = false; return t; }, A = mk(), N = mk();
  const pa = new Pass('uniform sampler2D c, n; out vec4 o; void main(){ vec2 u = vec2(vUv.x, 1. - vUv.y); o = vec4(texture(c, u).rgb, texture(n, vec2(clamp(u.x * .5, .0008, .4992), .8 + clamp(u.y, .002, .998) * .2)).r); }', { c: { value: null }, n: { value: null } }), pn = new Pass('uniform sampler2D n; out vec4 o; void main(){ vec2 u = vec2(vUv.x, clamp(1. - vUv.y, .001, .999)); o = vec4(texture(n, vec2(u.x, u.y * .4)).r, texture(n, vec2(u.x, .4 + u.y * .4)).r, texture(n, vec2(.5 + clamp(u.x * .5, .0008, .4992), .8 + clamp(u.y, .002, .998) * .2)).r, 1.); }', { n: { value: null } });
  let left = n; await Promise.all(LAYERS.map(async (k, i) => { const [c, m] = await Promise.all([picture(`${d}${k}_c.webp`, { mip: false }), picture(`${d}${k}_n.webp`, { mip: false })]); left--; pa.u.c.value = c; pa.u.n.value = m; pn.u.n.value = m; A.texture.mipmapsAutoUpdate = N.texture.mipmapsAutoUpdate = !left; pa.run(r, A, i); pn.run(r, N, i); c.dispose(); m.dispose(); c.image.close?.(); m.image.close?.(); onStep?.(++done / n); }));
  U.tA.value = A.texture; U.tN.value = N.texture; }
