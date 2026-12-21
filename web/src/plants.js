// Everything planted: one instanced mesh per model variant and material.
// Trees and grass near the camera are meshes; further off they are
// impostors (a card facing the camera, showing the plant from the nearest
// of the bearings it was rendered from, lit through its normal sheet).
// Shrubs and rocks are meshes out to a distance and then not drawn.

import * as THREE from 'three';
import { addIndoor, fromBlender, patch } from './world.js';

const FIELDS = 6; // x, y, z, turn, scale, variant

function hash01(i) {
  let h = Math.imul(i ^ 0x9e3779b9, 0x85ebca6b);
  h ^= h >>> 13; h = Math.imul(h, 0xc2b2ae35); h ^= h >>> 16;
  return (h >>> 0) / 4294967296;
}

// Alpha-tested leaves and blades thin out with distance, as the texture's
// smaller mipmaps average their alpha toward nothing. Raising alpha with the
// mip level keeps them as full as they are up close.
// (Too much and a sparse canopy closes into a block: trees' cards get none.)
const alphaByMip = (k) => `
  #ifdef USE_MAP
  {
    vec2 awDx = dFdx(awTexel), awDy = dFdy(awTexel);
    float awMip = max(0.0, 0.5 * log2(max(dot(awDx, awDx), dot(awDy, awDy))));
    diffuseColor.a *= 1.0 + min(awMip, 4.0) * ${k.toFixed(3)};
  }
  #endif
  #include <alphatest_fragment>`;

export function keepFoliageFull(mat, k = 0.15) {
  patch(mat, 'aw-alpha', (shader) => {
    shader.fragmentShader = shader.fragmentShader.replace('#include <alphatest_fragment>', `
      #ifdef USE_MAP
        vec2 awTexel = vMapUv * vec2(textureSize(map, 0));
      #endif
      ${alphaByMip(k)}`);
  });
}

function impostorMaterial(color, normal, imp, alphaK) {
  const mat = new THREE.MeshStandardMaterial({ map: color, normalMap: normal, alphaTest: 0.5, roughness: 0.85, metalness: 0, side: THREE.DoubleSide });
  const [w, h] = imp.size_m;
  const [cw, ch] = imp.cell_px;
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.awSize = { value: new THREE.Vector2(w, h) };
    shader.uniforms.awGrid = { value: new THREE.Vector2(imp.bearings, imp.rows) };
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', `#include <common>
        attribute float aTurn;
        attribute float aVariant;
        uniform vec2 awSize;
        uniform vec2 awGrid;
        varying vec2 vCell;
        varying vec3 vFrames;   // frame a, frame b, how far toward b
        varying float vRow;
        varying vec3 vRightV;
        varying vec3 vUpV;`)
      .replace('#include <beginnormal_vertex>', `
        vec3 awCentre = (modelMatrix * instanceMatrix * vec4(0.0, 0.0, 0.0, 1.0)).xyz;
        vec3 awToCam = cameraPosition - awCentre;
        vec3 awF = normalize(vec3(awToCam.x, 0.0, awToCam.z) + vec3(1e-5, 0.0, 0.0));
        vec3 awRight = normalize(cross(-awF, vec3(0.0, 1.0, 0.0)));
        vec3 objectNormal = awF;
        // the bearing the camera sees the tree from, in the tree's own turn
        // (Blender's plan: x = X, y = -Z), in eighths
        float awBearing = atan(-awToCam.z, awToCam.x) - aTurn;
        float awK = fract(awBearing / 6.283185307 + 1.0) * awGrid.x;
        float awK0 = floor(awK);
        vFrames = vec3(awK0, mod(awK0 + 1.0, awGrid.x), awK - awK0);
        vRow = aVariant;
        vCell = vec2(position.x + 0.5, position.y);
        vRightV = normalize((viewMatrix * vec4(awRight, 0.0)).xyz);
        vUpV = normalize((viewMatrix * vec4(0.0, 1.0, 0.0, 0.0)).xyz);`)
      .replace('#include <begin_vertex>', `
        vec3 transformed = awRight * (position.x * awSize.x) + vec3(0.0, 1.0, 0.0) * (position.y * awSize.y);`);
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', `#include <common>
        uniform vec2 awGrid;
        varying vec2 vCell;
        varying vec3 vFrames;
        varying float vRow;
        varying vec3 vRightV;
        varying vec3 vUpV;
        vec2 awUv;`)
      .replace('#include <map_fragment>', `
        // the nearer of the two bearings (a dithered dissolve between them
        // speckles a distant canopy into noise)
        float awFrame = vFrames.z < 0.5 ? vFrames.x : vFrames.y;
        awUv = vec2((awFrame + clamp(vCell.x, 0.002, 0.998)) / awGrid.x, 1.0 - (vRow + 1.0 - clamp(vCell.y, 0.002, 0.998)) / awGrid.y);
        vec4 sampledDiffuseColor = texture2D(map, awUv);
        diffuseColor *= sampledDiffuseColor;`)
      .replace('#include <alphatest_fragment>', alphaK > 0 ? `
        vec2 awTexel = vCell * vec2(${cw.toFixed(1)}, ${ch.toFixed(1)});
        ${alphaByMip(alphaK)}` : '#include <alphatest_fragment>')
      .replace('#include <normal_fragment_maps>', `
        vec3 mapN = texture2D(normalMap, awUv).xyz * 2.0 - 1.0;
        // round the flat card a little: a canopy is roughly a dome
        vec2 awD = vec2(vCell.x - 0.5, vCell.y - 0.62) * vec2(1.6, 1.4);
        vec3 awDome = normalize(vec3(awD, sqrt(max(0.05, 1.0 - dot(awD, awD)))));
        mapN = normalize(mix(mapN, awDome, 0.35));
        vec3 awN = normalize(cross(vRightV, vUpV));
        normal = normalize(mat3(vRightV, vUpV, awN) * mapN);`);
  };
  mat.customProgramCacheKey = () => `aw-impostor-${imp.bearings}-${imp.rows}-${cw}-${ch}-${alphaK}`;
  return mat;
}

// The files keep coordinates as 16-bit fractions of one, which cannot hold
// metres: put through a node's scale as they are, whatever is over a metre
// tall wraps round and stretches its faces from top to bottom.
function inMetres(geometry) {
  const geo = geometry.clone();
  for (const name of ['position', 'normal']) {
    const a = geo.getAttribute(name);
    if (!a || a.array instanceof Float32Array) continue;
    const out = new Float32Array(a.count * 3);
    for (let i = 0; i < a.count; i++) { out[3 * i] = a.getX(i); out[3 * i + 1] = a.getY(i); out[3 * i + 2] = a.getZ(i); }
    geo.setAttribute(name, new THREE.BufferAttribute(out, 3));
  }
  return geo;
}

export class Plants {
  constructor(scene, scene_json, quality) {
    this.scene = scene;
    this.defs = scene_json.plants || {};
    this.index = (scene_json.scatter && scene_json.scatter.models) || [];
    this.quality = quality;
    this.models = {};
    this.group = new THREE.Group();
    this.group.name = 'plants';
    scene.add(this.group);
    this.last = null;
    this.lastTime = 0;
  }

  // the instance records, by model
  setScatter(buf) {
    const f = new Float32Array(buf);
    for (const chunk of this.index) {
      const def = this.defs[chunk.model];
      if (!def) continue;
      const m = this.models[chunk.model] || (this.models[chunk.model] = { def, recs: [], variants: [], impostor: null, loading: null, loaded: false });
      for (let i = 0; i < chunk.count; i++) {
        const o = (chunk.offset + i) * FIELDS;
        m.recs.push({ x: f[o], y: f[o + 1], z: f[o + 2], turn: f[o + 3], s: f[o + 4], v: Math.round(f[o + 5]) % Math.max(1, def.variants.length), id: chunk.offset + i });
      }
    }
    for (const m of Object.values(this.models)) {
      for (const r of m.recs) r.pos = fromBlender(r.x, r.y, r.z);
    }
  }

  // impostor sheets (small; loaded up front)
  async loadImpostors(f) {
    await Promise.all(Object.values(this.models).map(async (m) => {
      const imp = m.def.impostor;
      if (!imp) return;
      const [c, n] = await Promise.all([f.texture(imp.color, { repeat: false, anisotropy: 4 }), f.texture(imp.normal, { repeat: false, anisotropy: 4 })]);
      c.colorSpace = THREE.SRGBColorSpace;
      const g = new THREE.PlaneGeometry(1, 1).translate(0, 0.5, 0);
      const n_ = m.recs.length;
      g.setAttribute('aTurn', new THREE.InstancedBufferAttribute(new Float32Array(n_), 1));
      g.setAttribute('aVariant', new THREE.InstancedBufferAttribute(new Float32Array(n_), 1));
      const mesh = new THREE.InstancedMesh(g, impostorMaterial(c, n, imp, m.def.kind === 'tree' ? 0 : 0.25), n_);
      mesh.count = 0;
      mesh.frustumCulled = false;
      mesh.receiveShadow = true;
      mesh.name = `${m.def.id}-impostors`;
      this.group.add(mesh);
      m.impostor = mesh;
    }));
  }

  // the models themselves; trees only when first needed
  async loadModel(f, m) {
    if (m.loading) return m.loading;
    m.loading = (async () => {
      const gltf = await f.gltf(m.def.glb);
      gltf.scene.updateMatrixWorld(true);
      const byVariant = m.def.variants.map(() => []);
      gltf.scene.traverse((o) => {
        if (!o.isMesh) return;
        let p = o, vi = -1;
        while (p && vi < 0) { const mt = /_v(\d+)$/.exec(p.name || ''); if (mt) vi = +mt[1]; p = p.parent; }
        if (vi < 0 || vi >= byVariant.length) return;
        const geo = inMetres(o.geometry).applyMatrix4(o.matrixWorld);
        const mat = o.material;
        const info = (m.def.materials || {})[mat.name] || {};
        if (info.foliage || mat.transparent || mat.alphaTest > 0) {
          mat.transparent = false;
          mat.depthWrite = true;
          mat.alphaTest = 0.5;
          mat.side = THREE.DoubleSide;
          mat.alphaToCoverage = this.quality.msaa > 0;
          if (!mat.userData.awKeys) keepFoliageFull(mat);
        }
        mat.roughness = info.roughness ?? mat.roughness;
        mat.metalness = 0;
        byVariant[vi].push({ geo, mat });
      });
      const counts = m.def.variants.map(() => 0);
      for (const r of m.recs) counts[r.v]++;
      m.variants = byVariant.map((parts, vi) => parts.map(({ geo, mat }) => {
        const im = new THREE.InstancedMesh(geo, mat, Math.max(1, counts[vi]));
        im.count = 0;
        im.frustumCulled = false;
        im.castShadow = m.def.kind === 'tree' || m.def.kind === 'rock';
        im.receiveShadow = true;
        im.name = `${m.def.id}-v${vi}`;
        this.group.add(im);
        return im;
      }));
      m.loaded = true;
      if (this.roof) this._shade(m);
      this.last = null; // place them on the next update
    })();
    return m.loading;
  }

  // potted plants stand under the house's roofs: give the models that do
  // the same dimmed sky light as the rooms (see addIndoor)
  shadeUnder(roof) {
    this.roof = roof;
    for (const m of Object.values(this.models)) if (m.loaded) this._shade(m);
  }

  _shade(m) {
    if (!m.recs.some((r) => this.roof.under(r.pos) > 0.5)) return;
    for (const mat of new Set(m.variants.flat().map((im) => im.material))) {
      if (mat.userData.awIndoor) continue;
      mat.userData.awIndoor = true;
      addIndoor(mat, this.roof);
    }
  }

  // which instances are drawn how, for a camera at ``eye``
  update(eye, f, force = false) {
    const now = performance.now();
    if (!force && this.last && this.last.distanceToSquared(eye) < 4 && now - this.lastTime < 1500) return;
    this.last = eye.clone();
    this.lastTime = now;
    const q = this.quality;
    const mtx = new THREE.Matrix4();
    const quat = new THREE.Quaternion();
    const up = new THREE.Vector3(0, 1, 0);
    const scl = new THREE.Vector3();
    for (const m of Object.values(this.models)) {
      const kind = m.def.kind;
      const near = kind === 'tree' ? q.treeNear : kind === 'grass' ? q.grassNear : kind === 'rock' ? 1e9 : q.shrubNear;
      const fill = m.def.variants.map(() => 0);
      let far = 0;
      const want = [];
      for (const r of m.recs) {
        const d = r.pos.distanceTo(eye);
        // a ragged edge between meshes and cards, so there is no line to see
        const isNear = d < near * (0.75 + 0.5 * hash01(r.id));
        if (isNear) want.push(r);
        else if (m.impostor) {
          mtx.makeScale(r.s, r.s, r.s).setPosition(r.pos);
          m.impostor.setMatrixAt(far, mtx);
          m.impostor.geometry.attributes.aTurn.array[far] = r.turn;
          m.impostor.geometry.attributes.aVariant.array[far] = r.v;
          far++;
        }
      }
      if (want.length && !m.loaded) {
        this.loadModel(f, m);
        if (m.impostor) { // until the mesh arrives, the near ones stay cards
          for (const r of want) {
            mtx.makeScale(r.s, r.s, r.s).setPosition(r.pos);
            m.impostor.setMatrixAt(far, mtx);
            m.impostor.geometry.attributes.aTurn.array[far] = r.turn;
            m.impostor.geometry.attributes.aVariant.array[far] = r.v;
            far++;
          }
        }
      } else if (m.loaded) {
        for (const r of want) {
          quat.setFromAxisAngle(up, r.turn);
          mtx.compose(r.pos, quat, scl.set(r.s, r.s, r.s));
          for (const im of m.variants[r.v]) im.setMatrixAt(fill[r.v], mtx);
          fill[r.v]++;
        }
        m.variants.forEach((parts, vi) => parts.forEach((im) => { im.count = fill[vi]; im.instanceMatrix.needsUpdate = true; }));
      }
      if (m.impostor) {
        m.impostor.count = far;
        m.impostor.instanceMatrix.needsUpdate = true;
        m.impostor.geometry.attributes.aTurn.needsUpdate = true;
        m.impostor.geometry.attributes.aVariant.needsUpdate = true;
      }
    }
  }

  // load everything that is not a tree straight away (small files)
  async loadSmall(f) {
    await Promise.all(Object.values(this.models).filter((m) => m.def.kind !== 'tree').map((m) => this.loadModel(f, m)));
  }
}
