// Numbers that every shader reads.
import * as THREE from 'three';
// a phone, a headset, or a computer that has no graphics chip gets the lighter version
export const Q = new URLSearchParams(location.search), LOW = Q.has('low') || !Q.has('high') && (/OculusBrowser|Quest|Pico|Android|iPhone|iPad/i.test(navigator.userAgent) || navigator.maxTouchPoints > 1 && matchMedia('(pointer: coarse)').matches);
export const V = (x = 0, y = 0, z = 0) => new THREE.Vector3(x, y, z);
export const U = {
  uTime: { value: 0 }, uFog: { value: V(.004, .003, .003) }, uFogD: { value: .022 }, uFade: { value: 1 }, uHurt: { value: 0 }, uLin: { value: 0 }, uExp: { value: 1 },
  uDynP: { value: V(0, -99, 0) }, uDynC: { value: V() }, uLampP: { value: V() }, uLampC: { value: V(.03, .026, .022) },
  tSh: { value: null }, uShM: { value: new THREE.Matrix4() }, uShP: { value: V(0, -99, 0) }, uShC: { value: V() }, uShK: { value: 0 }, uShT: { value: 1 / 512 }, uShL: { value: V() }, uShH: { value: V() },
  tA: { value: null }, tN: { value: null }, tF: { value: null }, tC: { value: null }, uTrap: { value: 0 }, uRip: { value: Array.from({ length: LOW ? 2 : 4 }, () => new THREE.Vector4(0, -99, 0, -99)) },
};
