// Moving round: walking at eye height (drag to look, keys or the on-screen
// stick to move, click or tap a floor to go there) with walls that stop
// you and floors and ground that carry you, or orbiting the house.

import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { acceleratedRaycast, computeBoundsTree } from 'three-mesh-bvh';

THREE.BufferGeometry.prototype.computeBoundsTree = computeBoundsTree;
THREE.Mesh.prototype.raycast = acceleratedRaycast;

const EYE = 1.62;      // m above the feet
const RADIUS = 0.28;   // how close to a wall you can stand
const STEP = 0.45;     // the highest step you walk up without noticing
const WALK = 1.5;      // m/s
const RUN = 4.0;

export class Mover {
  constructor(camera, dom, { terrain, solids, floors, furniture = [], onMode }) {
    this.camera = camera;
    this.dom = dom;
    this.terrain = terrain;     // Terrain (height lookup) or null
    this.furniture = furniture; // of those, what you cannot step up onto either
    this.solids = solids;       // meshes that stop you (walls, columns: not glass)
    this.floors = floors;       // meshes you can stand on (all the house)
    this.onMode = onMode || (() => {});
    for (const m of new Set([...solids, ...floors])) {
      if (m.geometry && !m.geometry.boundsTree) m.geometry.computeBoundsTree();
    }
    this.ray = new THREE.Raycaster();
    this.ray.firstHitOnly = true;
    this.yaw = 0;
    this.pitch = 0;
    this.feet = new THREE.Vector3();
    this.vy = 0;
    this.keys = new Set();
    this.stick = new THREE.Vector2();
    this.goal = null;      // a point to walk to
    this.flight = null;    // a camera move in progress
    this.mode = 'walk';
    this.orbit = new OrbitControls(camera, dom);
    this.orbit.enableDamping = true;
    this.orbit.maxPolarAngle = Math.PI * 0.495;
    this.orbit.minDistance = 2;
    this.orbit.maxDistance = 400;
    this.orbit.enabled = false;
    this._bind();
  }

  // ---- input -------------------------------------------------------------------

  _bind() {
    const el = this.dom;
    let drag = null;
    el.addEventListener('pointerdown', (e) => {
      if (this.mode !== 'walk') return;
      el.setPointerCapture(e.pointerId);
      drag = { id: e.pointerId, x: e.clientX, y: e.clientY, x0: e.clientX, y0: e.clientY, t: performance.now(), moved: false };
      el.classList.add('looking');
    });
    el.addEventListener('pointermove', (e) => {
      if (!drag || e.pointerId !== drag.id || this.mode !== 'walk') return;
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      drag.x = e.clientX; drag.y = e.clientY;
      if (Math.hypot(e.clientX - drag.x0, e.clientY - drag.y0) > 6) drag.moved = true;
      const k = (e.pointerType === 'touch' ? 0.0045 : 0.0032);
      this.yaw += dx * k;
      this.pitch = THREE.MathUtils.clamp(this.pitch - dy * k, -1.35, 1.35);  // drag the view: down looks up
      this.flight = null;
    });
    const up = (e) => {
      if (!drag || e.pointerId !== drag.id) return;
      const held = performance.now() - drag.t;
      if (!drag.moved && held < 450 && this.mode === 'walk') this.onTap && this.onTap(e.clientX, e.clientY);
      if (!drag.moved && held >= 450) this.onHold && this.onHold(e.clientX, e.clientY);
      drag = null;
      el.classList.remove('looking');
    };
    el.addEventListener('pointerup', up);
    el.addEventListener('pointercancel', up);
    el.addEventListener('wheel', (e) => {
      if (this.mode !== 'walk') return;
      e.preventDefault();
      this.camera.fov = THREE.MathUtils.clamp(this.camera.fov + e.deltaY * 0.02, 20, 85);
      this.camera.updateProjectionMatrix();
    }, { passive: false });
    window.addEventListener('keydown', (e) => {
      if (e.target && /INPUT|TEXTAREA|SELECT/.test(e.target.tagName)) return;
      const k = e.key.toLowerCase();
      if (['w', 'a', 's', 'd', 'arrowup', 'arrowdown', 'arrowleft', 'arrowright', 'shift', 'q', 'e'].includes(k)) {
        this.keys.add(k);
        if (k.startsWith('arrow')) e.preventDefault();
        this.goal = null; this.flight = null;
        if (this.mode !== 'walk' && k !== 'shift') this.setMode('walk');
      }
    });
    window.addEventListener('keyup', (e) => this.keys.delete(e.key.toLowerCase()));
    window.addEventListener('blur', () => this.keys.clear());
  }

  // ---- modes and placing -------------------------------------------------------

  setMode(mode) {
    if (mode === this.mode) return;
    this.mode = mode;
    if (mode === 'orbit') {
      const dir = new THREE.Vector3();
      this.camera.getWorldDirection(dir);
      const hit = this._cast(this.camera.position, dir, 200, this.floors);
      this.orbit.target.copy(hit ? hit.point : this.camera.position.clone().addScaledVector(dir, 25));
      this.orbit.enabled = true;
      this.orbit.update();
    } else {
      this.orbit.enabled = false;
      this.placeAt(this.camera.position, this.camera.position.clone().add(this._forward()));
    }
    this.onMode(mode);
  }

  _forward() {
    const d = new THREE.Vector3();
    this.camera.getWorldDirection(d);
    return d;
  }

  lookFrom(eye, target) {
    const d = target.clone().sub(eye);
    this.yaw = Math.atan2(-d.x, -d.z);
    this.pitch = -Math.atan2(d.y, Math.hypot(d.x, d.z));
  }

  // stand (eye at ``eye``, roughly), looking at ``target``
  placeAt(eye, target) {
    this.feet.set(eye.x, eye.y - EYE, eye.z);
    const g = this.groundUnder(this.feet.x, this.feet.z, this.feet.y + 1.0);
    if (g !== null && Math.abs(g - this.feet.y) < 3) this.feet.y = g;
    this.vy = 0;
    this.lookFrom(new THREE.Vector3(eye.x, this.feet.y + EYE, eye.z), target);
    this._apply();
  }

  // glide the camera to a viewpoint, then walk (or orbit) from there
  flyTo(eye, target, mode) {
    const from = { p: this.camera.position.clone(), q: this.camera.quaternion.clone() };
    const m = new THREE.Matrix4().lookAt(eye, target, new THREE.Vector3(0, 1, 0));
    const q = new THREE.Quaternion().setFromRotationMatrix(m);
    this.orbit.enabled = false;
    const reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    this.flight = { from, to: { p: eye.clone(), q }, target: target.clone(), t: reduce ? 1 : 0, mode };
    this.goal = null;
  }

  // ---- the world -----------------------------------------------------------------

  _cast(origin, dir, far, objects) {
    this.ray.set(origin, dir);
    this.ray.far = far;
    const hits = this.ray.intersectObjects(objects, false);
    return hits.length ? hits[0] : null;
  }

  // the highest floor or ground at (x, z) at or below ``from`` (feet height)
  groundUnder(x, z, from) {
    let g = this.terrain ? this.terrain.heightAt(x, z) : 0;
    const hit = this._cast(new THREE.Vector3(x, from, z), new THREE.Vector3(0, -1, 0), 30, this.floors);
    if (hit && hit.face) {
      const n = hit.face.normal.clone().transformDirection(hit.object.matrixWorld);
      if (Math.abs(n.y) > 0.5) g = Math.max(g, hit.point.y);
    }
    return g;
  }

  // is there a piece of furniture at (x, z), higher than a rug and lower
  // than a hanging lamp?
  _furnished(x, z) {
    return !!this._cast(new THREE.Vector3(x, this.feet.y + 1.4, z), new THREE.Vector3(0, -1, 0), 1.3, this.furniture);
  }

  // how far you can go from the feet along ``dir`` (horizontal, unit)
  _clear(dir, dist) {
    let best = dist;
    for (const h of [STEP + 0.05, 1.0, 1.55]) {
      const o = this.feet.clone();
      o.y += h;
      const hit = this._cast(o, dir, dist + RADIUS, this.solids);
      if (hit) best = Math.min(best, Math.max(0, hit.distance - RADIUS));
    }
    // furniture: tabletops and seats are thin, and would pass between those
    // heights, so look down on the spot ahead instead (unless you already
    // stand in something, and are on your way out of it)
    if (best > 0 && this.furniture.length && !this._furnished(this.feet.x, this.feet.z)) {
      const reach = Math.min(best, dist) + RADIUS * 0.8;
      for (const a of [-0.7, 0, 0.7]) {
        const c = Math.cos(a), n = Math.sin(a);
        if (this._furnished(this.feet.x + (dir.x * c - dir.z * n) * reach, this.feet.z + (dir.x * n + dir.z * c) * reach)) return 0;
      }
    }
    return best;
  }

  // ---- each frame ----------------------------------------------------------------

  update(dt) {
    dt = Math.min(dt, 0.1);
    if (this.flight) return this._fly(dt);
    if (this.mode === 'orbit') { this.orbit.update(); return; }
    const k = this.keys;
    const fwd = (k.has('w') || k.has('arrowup') ? 1 : 0) - (k.has('s') || k.has('arrowdown') ? 1 : 0) + this.stick.y;
    const side = (k.has('d') ? 1 : 0) - (k.has('a') ? 1 : 0) + this.stick.x;
    this.yaw += ((k.has('arrowleft') || k.has('q') ? 1 : 0) - (k.has('arrowright') || k.has('e') ? 1 : 0)) * 1.6 * dt;
    const f = new THREE.Vector3(-Math.sin(this.yaw), 0, -Math.cos(this.yaw));
    const r = new THREE.Vector3(Math.cos(this.yaw), 0, -Math.sin(this.yaw));
    const move = f.multiplyScalar(fwd).add(r.multiplyScalar(side));
    let speed = k.has('shift') ? RUN : WALK;
    if (this.goal) {
      const to = this.goal.clone().sub(this.feet);
      to.y = 0;
      const d = to.length();
      if (d < 0.15) this.goal = null;
      else { move.copy(to.normalize()); speed = Math.min(RUN, Math.max(WALK, d * 1.2)); }
    }
    const len = Math.min(1, move.length());
    if (len > 1e-3) {
      const dir = move.normalize();
      const want = speed * len * dt;
      const can = this._clear(dir, want);
      if (can > 1e-4) this.feet.addScaledVector(dir, can);
      if (can < want * 0.5) {
        // slide along the wall: try the two halves of the turn
        for (const turn of [0.6, -0.6, 1.2, -1.2]) {
          const d2 = dir.clone().applyAxisAngle(new THREE.Vector3(0, 1, 0), turn);
          const c2 = this._clear(d2, (want - can) * Math.cos(turn));
          if (c2 > 1e-3) { this.feet.addScaledVector(d2, c2); break; }
        }
        if (this.goal && can < 1e-3) this.goal = null;
      }
    }
    const g = this.groundUnder(this.feet.x, this.feet.z, this.feet.y + STEP + 0.1);
    if (g >= this.feet.y - 0.02) { this.feet.y = THREE.MathUtils.damp(this.feet.y, g, 18, dt); this.vy = 0; }
    else { this.vy -= 9.8 * dt; this.feet.y = Math.max(g, this.feet.y + this.vy * dt); }
    this._apply();
  }

  _apply() {
    this.camera.position.set(this.feet.x, this.feet.y + EYE, this.feet.z);
    this.camera.quaternion.setFromEuler(new THREE.Euler(-this.pitch, this.yaw, 0, 'YXZ'));
  }

  _fly(dt) {
    const fl = this.flight;
    fl.t = Math.min(1, fl.t + dt / 1.6);
    const e = fl.t < 0.5 ? 4 * fl.t ** 3 : 1 - (-2 * fl.t + 2) ** 3 / 2;
    this.camera.position.lerpVectors(fl.from.p, fl.to.p, e);
    this.camera.quaternion.slerpQuaternions(fl.from.q, fl.to.q, e);
    if (fl.t >= 1) {
      this.flight = null;
      if (fl.mode === 'orbit') {
        this.mode = 'walk'; // so setMode does its work
        this.setMode('orbit');
        this.orbit.target.copy(fl.target);
        this.orbit.update();
      } else {
        this.mode = 'walk';
        this.orbit.enabled = false;
        this.placeAt(fl.to.p, fl.target);
        this.onMode('walk');
      }
    }
  }

  // walk to a point clicked on the floor or ground
  goTo(point) {
    this.goal = point.clone();
    this.flight = null;
  }
}
