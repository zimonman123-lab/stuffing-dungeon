// Only what you can see through the doors gets drawn. From the room you are in, look through each doorway, and through the doorway behind that one, for as long as they line up.
import * as THREE from 'three';
import { V } from './common.js';
const F = new THREE.Frustum(), M = new THREE.Matrix4(), P = Array.from({ length: 26 }, () => new THREE.Plane()), n = V(), a = V(), b = V(), l = V();
// where room R begins. first the opening, a hand wider than it really is, because your eyes sit a little apart. then with the frame around it
const quad = (R, x, y0, y1) => [[-x, y0], [x, y0], [x, y1], [-x, y1]].map(([x, y]) => R.toW(V(x, y, 0))), door = R => R.way ||= [quad(R, 1.27, -.07, 2.78), quad(R, 1.8, -.3, 3.4)];
const out = (q, k) => { for (let i = 0; i < k; i++) { const p = P[i]; if (q.every(c => p.distanceToPoint(c) < 0)) return true; } return false; };
// ends: doors you can see, with a room behind them that is too far to draw. [the room it belongs to, are we looking out of it?]
export function look(rooms, home, eye, cam, see, ends) {
  if (ends) ends.length = 0;
  see.clear(); F.setFromProjectionMatrix(M.multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse)); F.planes.forEach((p, i) => P[i].copy(p));
  const go = (R, from, k, d) => { see.add(R); for (let i = -1; i < (R.next?.length || 0); i++) { const N = i < 0 ? R.prev : R.next[i]; if (!N || N === from) continue; const D = i < 0 ? R : N; D.toL(l.copy(eye));
    // standing in the doorway you see both sides
    if (Math.abs(l.z) < .8 && Math.abs(l.x) < 1.8 && l.y > -.6 && l.y < 3.4 && d < 4) { go(N, R, k, d + 1); continue; } const [q, w] = door(D); if (out(w, k)) continue; if (d > 3) { ends?.push([D, i < 0]); continue; }
    n.copy(q[0]).add(q[2]).multiplyScalar(.5); for (let e = 0; e < 4; e++) { const p = P[k + e]; a.copy(q[e]).sub(eye); b.copy(q[(e + 1) % 4]).sub(eye); p.normal.crossVectors(a, b).normalize(); p.constant = -p.normal.dot(eye); if (p.distanceToPoint(n) < 0) p.negate(); } go(N, R, k + 4, d + 1); } };
  for (const R of rooms) if (R === home || R.inside(eye, .3)) go(R, null, 6, 0); return see; }
