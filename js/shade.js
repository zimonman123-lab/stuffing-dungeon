// The shadow of everything that moves. One flame at a time: the one that lights you best.
import * as THREE from 'three';
import { V, U, NOW } from './gfx.js';
import { setBone } from './doll.js';
const _a = V(), _b = V(), O = V(), UP = V(0, 1, 0), HALF = new THREE.Matrix4().set(.5, 0, 0, .5, 0, .5, 0, .5, 0, 0, .5, .5, 0, 0, 0, 1);
export class Shade {
  constructor(r, low) {
    const n = this.n = low ? 512 : 1280, d = new THREE.DepthTexture(n, n, THREE.UnsignedIntType); d.compareFunction = THREE.LessEqualCompare; d.minFilter = d.magFilter = THREE.LinearFilter; this.rt = new THREE.WebGLRenderTarget(n, n, { depthTexture: d, depthBuffer: true, generateMipmaps: false, format: THREE.RedFormat, type: THREE.UnsignedByteType }); r.initRenderTarget(this.rt); U.tSh.value = d; U.uShT.value = 1.1 / n; this.cam = new THREE.PerspectiveCamera(124, 1, .06, 16); this.cam.layers.set(3); this.k = 0; this.low = low; this.L = null; this.t = 0;
    this.solid = new THREE.ShaderMaterial({ side: THREE.DoubleSide, vertexShader: 'void main(){ gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }', fragmentShader: 'void main(){ gl_FragColor = vec4(1.); }' }); this.was = []; }
  // how much this flame does for somebody standing at p
  worth(R, l, p, W) { const d = _b.copy(R.toW(_a.copy(l.p))).sub(p), q = d.length(); if (q > 9) return 0; const s = (l.c.x + l.c.y + l.c.z) / (q * q + .45); if (s < .02) return 0; d.multiplyScalar(1 / q); const h = W.ray(p, d, q - .35); return h ? s * .15 : s; }
  pick(G) { const R = G.room, p = G.focus; let best = null, bs = 0; const mine = this.L && this.L.R === R ? this.worth(R, this.L.l, p, G.W) : 0; for (const l of R.lights) { const s = this.worth(R, l, p, G.W); if (s > bs) { bs = s; best = l; } } if (best && (!this.L || this.L.R !== R || best !== this.L.l && bs > mine * 1.5 + .02)) this.next = { R, l: best }; }
  draw(r, G, dt) {
    const R = G.room; if (!R?.lights?.length || !R.toW) return; if ((this.t -= dt) < 0) { this.t = .22; this.pick(G); } const K = 1 - Math.exp(-dt * 11);
    if (this.next) { this.k += (0 - this.k) * K * 1.6; if (this.k < .04 || !this.L) { this.L = this.next; this.next = null; this.k = 0; } } else this.k += (1 - this.k) * K; const L = this.L; if (!L) { U.uShK.value = 0; return; }
    const c = this.cam, S = L.R; S.toW(c.position.copy(L.l.p)); if (L.l.f) c.position.y += .06; const to = _a.copy(G.focus).setY(G.focus.y - .5), mid = _b.set((S.wl.x + S.wh.x) / 2, S.wl.y + .5, (S.wl.z + S.wh.z) / 2); to.lerp(mid, .22); if (to.distanceToSquared(c.position) < .3) to.y -= 1; const w = _b.copy(to).sub(c.position); c.up.set(0, 1, 0); if (Math.abs(w.y) > .98 * w.length()) c.up.set(1, 0, 0); c.lookAt(to); c.updateMatrixWorld(true); U.uShP.value.copy(c.position); U.uShC.value.copy(L.l.c).multiplyScalar(1.12); U.uShL.value.copy(S.wl).addScalar(-.02); U.uShH.value.copy(S.wh).addScalar(.02); U.uShM.value.copy(HALF).multiply(c.projectionMatrix).multiply(c.matrixWorldInverse); U.uShK.value = this.k;
    // only what is close enough to matter, and the head you cannot see from inside
    const was = this.was; was.length = 0; for (const m of NOW.cast) { if (!m.visible) continue; const s = m.boundingSphere || m.geometry.boundingSphere || (m.geometry.computeBoundingSphere(), m.geometry.boundingSphere); m.boundingSphere ? _a.copy(s.center) : _a.copy(s.center).applyMatrix4(m.matrixWorld); if (_a.distanceTo(c.position) > 10 + s.radius) continue; was.push(m, m.material); m.layers.enable(3); m.material = m.depth || this.solid; }
    const me = G.me, own = me && G.alive && me.g.visible; if (own) { setBone(me.doll.B[0], me.hp, me.headQ, O); } NOW.pass = true; const x = r.xr.enabled, t = r.getRenderTarget(); r.xr.enabled = false; r.setRenderTarget(this.rt); r.clear(); r.render(G.scene, c); r.setRenderTarget(t); r.xr.enabled = x; NOW.pass = false; if (own) me.doll.hide(0); for (let i = 0; i < was.length; i += 2) { was[i].material = was[i + 1]; was[i].layers.disable(3); }
  }
}
