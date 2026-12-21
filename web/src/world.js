// Loading the scene the web build wrote (scene.json and its files) into
// three.js: the house, the ground, the sky and its sun. Plants are in
// plants.js. Blender's coordinates (+Z up) become three.js's (+Y up):
// (x, y, z) -> (x, z, -y).

import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { HDRLoader } from 'three/examples/jsm/loaders/HDRLoader.js';

export const fromBlender = (x, y, z) => new THREE.Vector3(x, z, -y);

// ---- fetching with a running byte count -------------------------------------

export class Fetcher {
  // packed: file endings the host was sent as base64 text (NAME.b64.txt),
  // because it serves only web file types (web.pack_as_text)
  constructor(sizes, onProgress, packed = []) {
    this.sizes = sizes || {};
    this.total = Object.values(this.sizes).reduce((a, b) => a + b, 0);
    this.got = 0;
    this.onProgress = onProgress || (() => {});
    this.packed = packed;
  }

  async bytes(url) {
    if (this.packed.some((e) => url.endsWith(e))) return this.unpack(url);
    const res = await fetch(url);
    if (!res.ok) throw new Error(`${url}: ${res.status}`);
    if (!res.body || !res.body.getReader) {
      const buf = await res.arrayBuffer();
      this.got += buf.byteLength;
      this.onProgress(this.got, this.total);
      return buf;
    }
    const reader = res.body.getReader();
    const parts = [];
    let n = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      parts.push(value);
      n += value.byteLength;
      this.got += value.byteLength;
      this.onProgress(this.got, this.total);
    }
    const out = new Uint8Array(n);
    let o = 0;
    for (const p of parts) { out.set(p, o); o += p.byteLength; }
    return out.buffer;
  }

  async unpack(url) {
    const res = await fetch(`${url}.b64.txt`);
    if (!res.ok) throw new Error(`${url}: ${res.status}`);
    let text;
    if (res.body && res.body.getReader) {
      const reader = res.body.getReader();
      const dec = new TextDecoder();
      const parts = [];
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        parts.push(dec.decode(value, { stream: true }));
        this.got += value.byteLength * 0.75; // base64: four characters to three bytes
        this.onProgress(this.got, this.total);
      }
      text = parts.join('') + dec.decode();
    } else {
      text = await res.text();
    }
    text = text.trim();
    const out = Uint8Array.fromBase64 ? Uint8Array.fromBase64(text) : Uint8Array.from(atob(text), (c) => c.charCodeAt(0));
    return out.buffer;
  }

  async json(url) {
    return JSON.parse(new TextDecoder().decode(await this.bytes(url)));
  }

  // a blob: URL for a file, for an <img> (it may arrive packed as text)
  async url(url) {
    const type = url.endsWith('.webp') ? 'image/webp' : url.endsWith('.jpg') ? 'image/jpeg' : 'image/png';
    return URL.createObjectURL(new Blob([await this.bytes(url)], { type }));
  }

  async image(url) {
    const blob = new Blob([await this.bytes(url)], { type: url.endsWith('.webp') ? 'image/webp' : 'image/png' });
    const img = new Image();
    img.src = URL.createObjectURL(blob);
    await img.decode();
    return img;
  }

  async texture(url, { srgb = false, repeat = true, anisotropy = 8, flipY = true } = {}) {
    const tex = new THREE.Texture(await this.image(url));
    tex.flipY = flipY;
    tex.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    if (repeat) tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
    tex.anisotropy = anisotropy;
    tex.needsUpdate = true;
    return tex;
  }

  async gltf(url) {
    return new GLTFLoader().parseAsync(await this.bytes(url), '');
  }
}

// ---- sky ------------------------------------------------------------------------

export async function loadSky(f, sky, renderer) {
  const hdr = new HDRLoader().setDataType(THREE.HalfFloatType).parse(await f.bytes(sky.env));
  const env = new THREE.DataTexture(hdr.data, hdr.width, hdr.height, THREE.RGBAFormat, hdr.type);
  env.colorSpace = THREE.LinearSRGBColorSpace;
  env.mapping = THREE.EquirectangularReflectionMapping;
  env.minFilter = env.magFilter = THREE.LinearFilter;
  env.generateMipmaps = false;
  env.flipY = true;
  env.needsUpdate = true;
  const pmrem = new THREE.PMREMGenerator(renderer);
  const envMap = pmrem.fromEquirectangular(env).texture;
  pmrem.dispose();
  env.dispose();

  // The background: radiance stored as log2 in 8 bits (see web.py), drawn on
  // a dome that follows the camera, so the tone mapping treats it like
  // everything else in the frame.
  const bgTex = await f.texture(sky.background, { repeat: false, anisotropy: 1 });
  bgTex.wrapS = THREE.RepeatWrapping;
  // no mipmaps: where the longitude wraps from 1 to 0 they would draw a
  // seam down the sky, and the sky has no fine detail to alias
  bgTex.generateMipmaps = false;
  bgTex.minFilter = THREE.LinearFilter;
  const [lo, hi] = sky.background_log2_range;
  const dome = new THREE.Mesh(
    new THREE.SphereGeometry(4000, 64, 32),
    new THREE.ShaderMaterial({
      uniforms: { sky: { value: bgTex }, lo: { value: lo }, hi: { value: hi } },
      vertexShader: `
        varying vec3 vDir;
        void main() {
          vDir = position;
          vec4 p = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
          gl_Position = p.xyww;  // on the far plane
        }`,
      fragmentShader: `
        uniform sampler2D sky; uniform float lo, hi;
        varying vec3 vDir;
        #define RECIPROCAL_PI2 0.15915494309189535
        #define RECIPROCAL_PI 0.3183098861837907
        void main() {
          vec3 d = normalize(vDir);
          // three.js's equirect convention (the same as Cycles' for this
          // axis swap), with the image's first row at the top
          vec2 uv = vec2(atan(d.z, d.x) * RECIPROCAL_PI2 + 0.5, asin(clamp(d.y, -1.0, 1.0)) * RECIPROCAL_PI + 0.5);
          vec3 c = texture2D(sky, vec2(uv.x, 1.0 - uv.y)).rgb;
          gl_FragColor = vec4(exp2(mix(vec3(lo), vec3(hi), c)), 1.0);
          #include <tonemapping_fragment>
          #include <colorspace_fragment>
        }`,
      side: THREE.BackSide,
      depthWrite: false,
      fog: false,
    }),
  );
  dome.frustumCulled = false;
  dome.renderOrder = -1;
  dome.name = 'sky';
  return { envMap, dome };
}

export function makeSun(sky, sun) {
  const e = sky ? sky.sun_irradiance_rgb : [3, 2.85, 2.6];
  const lum = 0.2126 * e[0] + 0.7152 * e[1] + 0.0722 * e[2];
  const light = new THREE.DirectionalLight(new THREE.Color(e[0] / lum, e[1] / lum, e[2] / lum), lum);
  const d = sky ? sky.sun_direction : sun.direction;
  light.userData.dir = fromBlender(d[0], d[1], d[2]).normalize();
  light.castShadow = true;
  light.shadow.bias = -0.0002;
  light.shadow.normalBias = 0.03;
  return light;
}

// ---- materials ------------------------------------------------------------------

function srgbColor(c) {
  return new THREE.Color().setRGB(c[0], c[1], c[2], THREE.SRGBColorSpace);
}

export async function makeMaterials(f, defs, quality) {
  const out = {};
  await Promise.all(Object.entries(defs).map(async ([name, m]) => {
    const glass = (m.transmission || 0) > 0;
    const params = {
      name,
      color: srgbColor(m.color),
      roughness: m.roughness ?? (m.translucent ? 0.15 : 0.7),
      metalness: m.metallic || 0,
    };
    let mat;
    if (glass && quality.glass) {
      // a pane has two faces and three.js draws one: twice the reflection
      mat = new THREE.MeshPhysicalMaterial({ ...params, transmission: m.transmission, ior: m.ior || 1.5, thickness: 0.012, specularIntensity: 1, specularColor: new THREE.Color(2, 2, 2) });
    } else if (glass || m.translucent) {
      mat = new THREE.MeshPhysicalMaterial({ ...params, transparent: true, opacity: Math.max(0.12, m.color[3] ?? 0.25), depthWrite: false, ior: m.ior || 1.5, specularColor: new THREE.Color(2, 2, 2) });
    } else {
      mat = new THREE.MeshStandardMaterial(params);
    }
    const t = m.texture;
    if (t) {
      const k = 1 / t.tile_m;
      const load = async (key, srgb) => {
        if (!t.maps[key]) return null;
        // glTF UVs run v downward: flipY off matches Blender's orientation
        const tex = await f.texture(t.maps[key], { srgb, anisotropy: quality.anisotropy, flipY: false });
        tex.repeat.set(k, k);
        return tex;
      };
      const [map, normal, arm, height] = await Promise.all([load('color', true), load('normal'), load('arm'), load('height')]);
      if (map) { mat.map = map; mat.color.set(0xffffff); }
      if (normal) mat.normalMap = normal;
      if (arm) {
        mat.aoMap = arm;
        mat.aoMapIntensity = 1;
        mat.roughnessMap = arm;
        mat.roughness = 1;
      }
      if (height && t.relief_m) {
        mat.bumpMap = height;
        mat.bumpScale = t.relief_m * 40;
      }
      mat.userData.macro = t.macro;
    }
    if (m.glow) { // lampshades and bulbs: the renders' emission strength
      mat.emissive = srgbColor(m.color);
      mat.emissiveIntensity = m.glow;
    }
    // a roof's shadow starts at its top: from its underside, three's default,
    // the shadow's bias lets a line of sun in along the tops of the walls
    mat.shadowSide = THREE.DoubleSide;
    mat.userData.glass = glass;
    out[name] = mat;
  }));
  return out;
}

// Several changes to one material's shader, each with its own key.
export function patch(mat, key, fn) {
  const prev = mat.onBeforeCompile;
  const keys = (mat.userData.awKeys = [...(mat.userData.awKeys || []), key]);
  mat.onBeforeCompile = (shader, r) => { prev.call(mat, shader, r); fn(shader, r); };
  mat.customProgramCacheKey = () => keys.join('|');
  mat.needsUpdate = true;
}

// Ground seen from a distance: two slow noises vary its brightness and tint,
// as the Blender material does (shade, scrub, damper ground).
export function addMacroVariation(mat) {
  patch(mat, 'aw-ground', (shader) => {
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', '#include <common>\nvarying vec2 vGround;')
      .replace('#include <worldpos_vertex>', '#include <worldpos_vertex>\nvGround = (modelMatrix * vec4(transformed, 1.0)).xz;');
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', `#include <common>
        varying vec2 vGround;
        float awHash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
        float awNoise(vec2 p) {
          vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
          return mix(mix(awHash(i), awHash(i + vec2(1, 0)), f.x), mix(awHash(i + vec2(0, 1)), awHash(i + vec2(1, 1)), f.x), f.y);
        }
        float awFbm(vec2 p) { return 0.55 * awNoise(p) + 0.3 * awNoise(p * 2.1 + 7.3) + 0.15 * awNoise(p * 4.3 + 1.7); }`)
      .replace('#include <map_fragment>', `#include <map_fragment>
        float swell = mix(0.78, 1.12, awFbm(vGround * 0.035));
        float patchy = smoothstep(0.42, 0.68, awFbm(vGround * 0.012 + 13.0)) * 0.8;
        diffuseColor.rgb *= swell;
        diffuseColor.rgb *= mix(vec3(1.0), vec3(0.42, 0.46, 0.26), patchy);`);
  });
}

// Real ground: the aerial photograph gives the colour (a near one over the
// surveyed square, a coarser one beyond), and the close-up texture only its
// light and dark, as in Blender (landscape.ground_from_photo). In the garden
// beds, the gravel (``gravel``: its material) instead (landscape.ground_beds).
export async function addGroundPhoto(mat, ground, f, quality, gravel = null) {
  const load = async (g, srgb = true) => {
    const t = await f.texture(g.file, { srgb, repeat: false, anisotropy: quality.anisotropy });
    t.wrapS = t.wrapT = THREE.ClampToEdgeWrapping;
    return t;
  };
  const beds = ground.beds && gravel && gravel.map ? ground.beds : null;
  const [near, far, bedMask] = await Promise.all([load(ground.near), load(ground.far), beds ? load(beds, false) : null]);
  const box = (g) => new THREE.Vector4(g.box[0], g.box[1], 1 / (g.box[2] - g.box[0]), 1 / (g.box[3] - g.box[1]));
  const uniforms = {
    awNear: { value: near }, awFar: { value: far },
    awNearBox: { value: box(ground.near) }, awFarBox: { value: box(ground.far) },
    awDetailLum: { value: ground.detail_lum || 0.2 },
  };
  const bedsGlsl = beds ? `
        {
          vec2 ub = (vAwPlan - awBedsBox.xy) * awBedsBox.zw;
          float bed = (ub.x > 0.0 && ub.y > 0.0 && ub.x < 1.0 && ub.y < 1.0) ? texture2D(awBeds, ub).r : 0.0;
          if (bed > 0.0) diffuseColor.rgb = mix(diffuseColor.rgb, texture2D(awGravel, vAwPlan * awGravelK).rgb, bed);
        }` : '';
  if (beds) {
    Object.assign(uniforms, { awBeds: { value: bedMask }, awBedsBox: { value: box(beds) }, awGravel: { value: gravel.map }, awGravelK: { value: gravel.map.repeat.x } });
  }
  patch(mat, 'aw-photo', (shader) => {
    Object.assign(shader.uniforms, uniforms);
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', '#include <common>\nvarying vec2 vAwPlan;')
      .replace('#include <project_vertex>', `#include <project_vertex>
        { vec3 awW = (modelMatrix * vec4(transformed, 1.0)).xyz; vAwPlan = vec2(awW.x, -awW.z); }`);
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', `#include <common>
        varying vec2 vAwPlan;
        uniform sampler2D awNear, awFar;
        uniform vec4 awNearBox, awFarBox;
        uniform float awDetailLum;${beds ? `
        uniform sampler2D awBeds, awGravel;
        uniform vec4 awBedsBox;
        uniform float awGravelK;` : ''}`)
      .replace('#include <map_fragment>', `#include <map_fragment>
        {
          vec2 un = (vAwPlan - awNearBox.xy) * awNearBox.zw;
          vec2 uf = (vAwPlan - awFarBox.xy) * awFarBox.zw;
          vec3 photo = texture2D(awFar, uf).rgb;
          vec2 edge = min(un, 1.0 - un);
          float inNear = smoothstep(0.0, 0.01, min(edge.x, edge.y));
          if (inNear > 0.0) photo = mix(photo, texture2D(awNear, un).rgb, inNear);
          float lum = dot(diffuseColor.rgb, vec3(0.2126, 0.7152, 0.0722));
          diffuseColor.rgb = photo * (0.25 + 0.75 * lum / awDetailLum);
        }${bedsGlsl}`);
  });
}

// The sea: a plane at sea level out past the horizon's haze, dark water with
// a moving chop of a few crossing swells that catch the sky.
export function makeSea(seaZ) {
  const R = 40000;
  const g = new THREE.PlaneGeometry(2 * R, 2 * R, 1, 1).rotateX(-Math.PI / 2);
  const mat = new THREE.MeshPhysicalMaterial({ color: new THREE.Color(0.006, 0.03, 0.045), roughness: 0.06, metalness: 0, ior: 1.333, specularIntensity: 1 });
  const time = { value: 0 };
  mat.userData.time = time;
  patch(mat, 'aw-sea', (shader) => {
    shader.uniforms.awTime = time;
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', '#include <common>\nvarying vec3 vAwSea;')
      .replace('#include <project_vertex>', '#include <project_vertex>\nvAwSea = (modelMatrix * vec4(transformed, 1.0)).xyz;');
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', `#include <common>
        varying vec3 vAwSea;
        uniform float awTime;
        vec2 awWave(vec2 p, vec2 dir, float k, float a, float speed) {
          float ph = dot(p, dir) * k + awTime * speed;
          return dir * (a * k * cos(ph));  // slope of a * sin(ph)
        }`)
      .replace('#include <normal_fragment_maps>', `#include <normal_fragment_maps>
        {
          vec2 p = vAwSea.xz;
          float fade = exp(-length(vAwSea - cameraPosition) / 900.0);  // far off, the chop averages out
          vec2 s = awWave(p, normalize(vec2(0.8, 0.6)), 0.09, 0.35, 0.9)
                 + awWave(p, normalize(vec2(-0.3, 0.95)), 0.23, 0.12, 1.5)
                 + awWave(p, normalize(vec2(0.95, -0.2)), 0.61, 0.04, 2.3)
                 + awWave(p, normalize(vec2(-0.7, -0.7)), 1.7, 0.012, 3.1);
          vec3 nW = normalize(vec3(-s.x * fade, 1.0, -s.y * fade));
          normal = normalize((viewMatrix * vec4(nW, 0.0)).xyz);
        }`);
  });
  const sea = new THREE.Mesh(g, mat);
  sea.position.y = seaZ;
  sea.receiveShadow = true;
  sea.name = 'sea';
  sea.frustumCulled = false;
  return sea;
}

// ---- indoors ----------------------------------------------------------------------

// Where the house roofs the ground over, seen from above: how much each spot
// is covered (blurred, so it fades out past the eaves and toward the
// windows) and how high its roof is. The house's materials read it to take
// most of the sky's light away indoors, which Cycles does by tracing and a
// browser cannot. The sun still comes in through the glass by the shadow map.
export function roofMap(meshes, { cell = 0.25, blurM = 1.0, pad = 3 } = {}) {
  const box = new THREE.Box3();
  for (const m of meshes) box.expandByObject(m);
  const x0 = box.min.x - pad, z0 = box.min.z - pad;
  const nx = Math.ceil((box.max.x - box.min.x + 2 * pad) / cell);
  const nz = Math.ceil((box.max.z - box.min.z + 2 * pad) / cell);
  const y0 = box.min.y, span = Math.max(1, box.max.y - box.min.y);
  const ray = new THREE.Raycaster();
  ray.firstHitOnly = true;
  ray.far = span + 2;
  const o = new THREE.Vector3(), down = new THREE.Vector3(0, -1, 0);
  let cover = new Float32Array(nx * nz);
  let top = new Float32Array(nx * nz).fill(-1);
  for (let j = 0; j < nz; j++) {
    for (let i = 0; i < nx; i++) {
      ray.set(o.set(x0 + (i + 0.5) * cell, box.max.y + 1, z0 + (j + 0.5) * cell), down);
      const hit = ray.intersectObjects(meshes, false)[0];
      if (hit) { cover[j * nx + i] = 1; top[j * nx + i] = hit.point.y; }
    }
  }
  const r = Math.max(1, Math.round(blurM / cell));
  const pass = (src, horiz, op) => {
    const out = new Float32Array(src.length);
    for (let j = 0; j < nz; j++) {
      for (let i = 0; i < nx; i++) {
        let acc = op === 'max' ? -1 : 0, n = 0;
        for (let k = -r; k <= r; k++) {
          const ii = horiz ? i + k : i, jj = horiz ? j : j + k;
          if (ii < 0 || jj < 0 || ii >= nx || jj >= nz) continue;
          const v = src[jj * nx + ii];
          if (op === 'max') acc = Math.max(acc, v); else { acc += v; n++; }
        }
        out[j * nx + i] = op === 'max' ? acc : acc / n;
      }
    }
    return out;
  };
  for (let k = 0; k < 2; k++) cover = pass(pass(cover, true, 'mean'), false, 'mean');
  top = pass(pass(top, true, 'max'), false, 'max');
  const px = new Uint8Array(nx * nz * 4);
  for (let k = 0; k < nx * nz; k++) {
    px[4 * k] = Math.round(255 * cover[k]);
    px[4 * k + 1] = top[k] < 0 ? 0 : Math.round(255 * Math.min(1, Math.max(0, (top[k] - y0) / span)));
    px[4 * k + 3] = 255;
  }
  const tex = new THREE.DataTexture(px, nx, nz, THREE.RGBAFormat);
  tex.magFilter = tex.minFilter = THREE.LinearFilter;
  tex.needsUpdate = true;
  // how far under a roof a point is, 0 to 1, as the shader works it out
  const under = (p) => {
    const i = Math.floor((p.x - x0) / cell), j = Math.floor((p.z - z0) / cell);
    if (i < 0 || j < 0 || i >= nx || j >= nz || top[j * nx + i] < 0) return 0;
    return cover[j * nx + i] * THREE.MathUtils.smoothstep(top[j * nx + i] - p.y, 0.05, 0.45);
  };
  return {
    under,
    awRoof: { value: tex },
    awRoofBox: { value: new THREE.Vector4(x0, z0, 1 / (nx * cell), 1 / (nz * cell)) },
    awRoofY: { value: new THREE.Vector2(y0, span) },
  };
}

// Indoors, the sky's diffuse light falls to ``diffuse`` of what it is
// outside, and its reflections to ``specular``: per colour, as most of it
// has come off redwood and cream plaster on the way and lost its blue.
export function addIndoor(mat, { awRoof, awRoofBox, awRoofY }, diffuse = [0.35, 0.28, 0.215], specular = [0.42, 0.38, 0.33]) {
  const vec = (c) => `vec3(${c.map((v) => v.toFixed(3)).join(', ')})`;
  patch(mat, 'aw-indoor', (shader) => {
    Object.assign(shader.uniforms, { awRoof, awRoofBox, awRoofY });
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', '#include <common>\nvarying vec3 vAwPos;')
      .replace('#include <project_vertex>', `#include <project_vertex>
        vec4 awWp = vec4(transformed, 1.0);
        #ifdef USE_INSTANCING
          awWp = instanceMatrix * awWp;
        #endif
        vAwPos = (modelMatrix * awWp).xyz;`);
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', `#include <common>
        varying vec3 vAwPos;
        uniform sampler2D awRoof;
        uniform vec4 awRoofBox;
        uniform vec2 awRoofY;`)
      .replace('#include <lights_fragment_maps>', `#include <lights_fragment_maps>
        {
          vec4 awR = texture2D(awRoof, (vAwPos.xz - awRoofBox.xy) * awRoofBox.zw);
          float awUnder = smoothstep(0.05, 0.45, awRoofY.x + awR.g * awRoofY.y - vAwPos.y);
          float awIn = awR.r * awUnder;
          iblIrradiance *= mix(vec3(1.0), ${vec(diffuse)}, awIn);
          radiance *= mix(vec3(1.0), ${vec(specular)}, awIn);
        }`);
  });
}

// The lamps of the furnished rooms: a few point lights, always the ones
// nearest the eye, since every light costs every pixel. They fade in and
// out as they change places, or change at once when the eye jumps.
// ``watts`` is the renders' radiant power. The light falls off more gently
// than from a true point: these lamps are paper and glass a foot or more
// across, so a wall beside one is not scorched, and the far side of the
// room gets back some of what the walls would have sent it.
const FALLOFF = 1.2, LAMP_GAIN = 1.3, JUMP = 3;
export class Lamps {
  constructor(scene, lamps, n) {
    this.lamps = lamps.map((l) => ({ pos: fromBlender(...l.at), color: new THREE.Color(...l.color), power: (LAMP_GAIN * l.watts) / (4 * Math.PI) }));
    this.slots = [];
    this.eye = null;
    for (let i = 0; i < Math.min(n, this.lamps.length); i++) {
      const light = new THREE.PointLight(0xffffff, 0, 6.5, FALLOFF);
      scene.add(light);
      this.slots.push({ light, lamp: null, level: 0 });
    }
  }

  update(eye, dt) {
    const near = [...this.lamps].sort((a, b) => a.pos.distanceToSquared(eye) - b.pos.distanceToSquared(eye)).slice(0, this.slots.length);
    const jumped = !this.eye || this.eye.distanceTo(eye) > JUMP;
    this.eye = (this.eye || new THREE.Vector3()).copy(eye);
    if (jumped) for (const s of this.slots) if (!near.includes(s.lamp)) { s.lamp = null; s.level = 0; }
    const lit = new Set(this.slots.map((s) => s.lamp));
    const waiting = near.filter((l) => !lit.has(l));
    for (const s of this.slots) {
      const keep = s.lamp && near.includes(s.lamp);
      if (!keep && s.level < 0.02 && waiting.length) {
        s.lamp = waiting.shift();
        s.light.position.copy(s.lamp.pos);
        s.light.color.copy(s.lamp.color);
      }
      const goal = s.lamp && near.includes(s.lamp) ? 1 : 0;
      s.level = jumped ? goal : THREE.MathUtils.damp(s.level, goal, 6, dt);
      s.light.intensity = s.lamp ? s.lamp.power * s.level : 0;
    }
  }
}

// ---- house ------------------------------------------------------------------------

export async function loadHouse(f, house, materials) {
  const gltf = await f.gltf(house.file);
  const root = gltf.scene;
  const meshes = [];
  root.traverse((o) => {
    if (!o.isMesh) return;
    const name = o.material && o.material.name;
    const m = materials[name];
    if (m) o.material = m;
    o.castShadow = !(m && m.userData.glass);
    o.receiveShadow = true;
    // the arm map's AO channel reads the first UV set
    meshes.push(o);
  });
  return { root, meshes };
}

// ---- terrain ----------------------------------------------------------------------

export class Terrain {
  constructor(buf) {
    const head = new Uint32Array(buf, 0, 2);
    const nx = head[0], ny = head[1];
    const f = new Float32Array(buf, 8);
    this.nx = nx; this.ny = ny;
    this.xs = f.subarray(0, nx);
    this.ys = f.subarray(nx, nx + ny);
    this.z = f.subarray(nx + ny, nx + ny + nx * ny);
  }

  static search(a, v) {
    let lo = 0, hi = a.length - 1;
    if (v <= a[0]) return 0;
    if (v >= a[hi]) return hi - 1;
    while (hi - lo > 1) { const m = (lo + hi) >> 1; if (a[m] <= v) lo = m; else hi = m; }
    return lo;
  }

  // height at Blender (x, y)
  height(x, y) {
    const { xs, ys, z, nx } = this;
    const i = Terrain.search(xs, x), j = Terrain.search(ys, y);
    const fx = Math.min(1, Math.max(0, (x - xs[i]) / (xs[i + 1] - xs[i])));
    const fy = Math.min(1, Math.max(0, (y - ys[j]) / (ys[j + 1] - ys[j])));
    const z00 = z[j * nx + i], z10 = z[j * nx + i + 1], z01 = z[(j + 1) * nx + i], z11 = z[(j + 1) * nx + i + 1];
    return (z00 * (1 - fx) + z10 * fx) * (1 - fy) + (z01 * (1 - fx) + z11 * fx) * fy;
  }

  // three.js world (X, Z) -> Y
  heightAt(X, Z) { return this.height(X, -Z); }

  mesh(material) {
    const { nx, ny, xs, ys, z } = this;
    const pos = new Float32Array(nx * ny * 3);
    const uv = new Float32Array(nx * ny * 2);
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        const k = j * nx + i;
        pos[3 * k] = xs[i]; pos[3 * k + 1] = z[k]; pos[3 * k + 2] = -ys[j];
        // metres, as in Blender, with v turned as glTF turns it, so that one
        // texture setting (flipY off) suits the ground and the house alike
        uv[2 * k] = xs[i]; uv[2 * k + 1] = -ys[j];
      }
    }
    const idx = new Uint32Array((nx - 1) * (ny - 1) * 6);
    let o = 0;
    for (let j = 0; j < ny - 1; j++) {
      for (let i = 0; i < nx - 1; i++) {
        const a = j * nx + i, b = a + 1, c = a + nx, d = c + 1;
        // counter-clockwise seen from above (+Y)
        idx[o++] = a; idx[o++] = b; idx[o++] = c;
        idx[o++] = b; idx[o++] = d; idx[o++] = c;
      }
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    g.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
    g.setIndex(new THREE.BufferAttribute(idx, 1));
    g.computeVertexNormals();
    g.computeBoundingSphere();
    const m = new THREE.Mesh(g, material);
    m.receiveShadow = true;
    m.name = 'terrain';
    return m;
  }
}
