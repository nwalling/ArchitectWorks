// The explorer: loads scene.json and everything it names, then lets you
// walk or orbit. See world.js (house, ground, sky), plants.js and walk.js.

import * as THREE from 'three';
import { Fetcher, fromBlender, loadSky, makeSun, makeMaterials, addMacroVariation, addGroundPhoto, makeSea, loadHouse, Terrain, roofMap, addIndoor, Lamps } from './world.js';
import { Plants } from './plants.js';
import { Mover } from './walk.js';

const $ = (id) => document.getElementById(id);
const coarse = window.matchMedia && window.matchMedia('(pointer: coarse)').matches;

// treeNear, grassNear, shrubNear: how far off (m) a plant is still a mesh;
// past that a tree or a tuft of grass is a card, and a shrub is not drawn
const QUALITY = {
  high: { pixelRatio: Math.min(window.devicePixelRatio || 1, 2), msaa: 4, shadow: 4096, shadowSpan: 70, glass: true, anisotropy: 8, treeNear: 32, grassNear: 5.5, shrubNear: 30, lamps: 6 },
  fast: { pixelRatio: Math.min(window.devicePixelRatio || 1, 1.25), msaa: 0, shadow: 2048, shadowSpan: 45, glass: false, anisotropy: 4, treeNear: 18, grassNear: 3.5, shrubNear: 16, lamps: 3 },
};

// Blender's AgX with its "Medium High Contrast" look: three.js has AgX but
// none of the looks, so the look (more contrast about middle grey, in AgX's
// log space, before the curve) goes into the custom tone-mapping slot.
const AGX_LOOK_CONTRAST = 1.2;
THREE.ShaderChunk.tonemapping_pars_fragment = THREE.ShaderChunk.tonemapping_pars_fragment.replace(
  'vec3 CustomToneMapping( vec3 color ) { return color; }',
  THREE.ShaderChunk.tonemapping_pars_fragment
    .match(/vec3 AgXToneMapping\( vec3 color \) \{[\s\S]*?\n\}/)[0]
    .replace('vec3 AgXToneMapping(', 'vec3 CustomToneMapping(')
    .replace('color = agxDefaultContrastApprox( color );', `color = clamp( ( color - 0.6060606 ) * ${AGX_LOOK_CONTRAST.toFixed(3)} + 0.6060606, 0.0, 1.0 );
	color = agxDefaultContrastApprox( color );`),
);

function savedQuality() {
  try { return localStorage.getItem('aw-quality'); } catch { return null; }
}

function fmtMB(n) { return (n / 1e6).toFixed(1); }

function showError(msg) {
  $('err').textContent = msg;
  $('bytes').textContent = '';
}

async function main() {
  let qname = savedQuality() || (coarse || Math.min(innerWidth, innerHeight) < 600 ? 'fast' : 'high');
  let q = { ...QUALITY[qname] };

  const sceneRes = await fetch('scene.json');
  if (!sceneRes.ok) throw new Error('scene.json is missing');
  const S = await sceneRes.json();
  const f = new Fetcher(S.files, (got, total) => {
    const pct = total ? Math.min(100, (100 * got) / total) : 0;
    $('bar').firstElementChild.style.width = `${pct.toFixed(1)}%`;
    $('bytes').textContent = total ? `${fmtMB(Math.min(got, total))} of ${fmtMB(total)} MB` : `${fmtMB(got)} MB`;
  }, S.packed || []);

  // ---- text ------------------------------------------------------------------
  const name = (S.building.name || 'House').split(' (')[0];
  $('name').textContent = name;
  document.querySelector('#load h2').textContent = name;
  $('sub').textContent = S.caption || '';
  $('truth').innerHTML = '';
  for (const line of S.truth || []) {
    const li = document.createElement('li');
    li.textContent = line;
    $('truth').append(li);
  }
  $('credits').textContent = S.credits || '';

  // ---- renderer --------------------------------------------------------------
  const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(q.pixelRatio);
  renderer.setSize(innerWidth, innerHeight);
  renderer.toneMapping = THREE.CustomToneMapping;
  renderer.toneMappingExposure = 1.0;
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;
  $('view').append(renderer.domElement);
  q.anisotropy = Math.min(q.anisotropy, renderer.capabilities.getMaxAnisotropy());

  const scene = new THREE.Scene();
  const FOV = 62;
  const camera = new THREE.PerspectiveCamera(FOV, innerWidth / innerHeight, 0.08, 20000);
  const haze = S.haze || { rgb: [0.6, 0.65, 0.7], density: 1.5e-4, law: 'exp' };
  if (haze.law === 'exp') {
    // the Blender renders' law (landscape.add_haze): of a surface's light,
    // exp(-k d) reaches an eye d metres away; three's FogExp2 squares k d
    THREE.ShaderChunk.fog_fragment = THREE.ShaderChunk.fog_fragment.replace('fogDensity * fogDensity * vFogDepth * vFogDepth', 'fogDensity * vFogDepth');
  }
  scene.fog = new THREE.FogExp2(new THREE.Color(haze.rgb[0], haze.rgb[1], haze.rgb[2]), haze.density);

  // ---- load ------------------------------------------------------------------
  const skyP = S.sky ? loadSky(f, S.sky, renderer) : Promise.resolve(null);
  const matsP = makeMaterials(f, S.materials, q);
  const terrainP = S.terrain ? f.bytes(S.terrain.file).then((b) => new Terrain(b)) : Promise.resolve(null);
  const scatterP = S.scatter && S.scatter.file ? f.bytes(S.scatter.file) : Promise.resolve(null);
  const [sky, mats, terrain, scatterBuf] = await Promise.all([skyP, matsP, terrainP, scatterP]);
  const house = await loadHouse(f, S.house, mats);
  scene.add(house.root);
  // the flues' turbine ventilators turn in the breeze, each round its own axis
  const turbines = [];
  house.root.traverse((o) => { if (/\.turbine$/.test((o.userData && o.userData.name) || '')) turbines.push(o); });
  turbines.forEach((t, i) => { t.userData.spin = 1.9 + 0.45 * i; });

  if (sky) {
    scene.environment = sky.envMap;
    scene.add(sky.dome);
  } else {
    scene.background = new THREE.Color(0.55, 0.65, 0.8);
  }
  const sun = makeSun(S.sky, S.sun);
  scene.add(sun, sun.target);
  sun.shadow.mapSize.set(q.shadow, q.shadow);

  let ground = null;
  if (terrain) {
    const gm = mats.M_GroundGrass ? mats.M_GroundGrass : new THREE.MeshStandardMaterial({ color: 0x9c8a55, roughness: 1 });
    if (gm.userData.macro) addMacroVariation(gm);
    if (S.ground) await addGroundPhoto(gm, S.ground, f, q, S.ground.beds ? mats[S.ground.beds.material] : null);
    ground = terrain.mesh(gm);
    scene.add(ground);
  }
  const sea = S.ground && S.ground.sea_z != null ? makeSea(S.ground.sea_z) : null;
  if (sea) scene.add(sea);

  const plants = new Plants(scene, S, q);
  if (scatterBuf) {
    plants.setScatter(scatterBuf);
    await Promise.all([plants.loadImpostors(f), plants.loadSmall(f)]);
  }

  // glass: transmission (high) or plain see-through (fast); both kept
  const glassAlt = new Map();
  for (const m of house.meshes) {
    const mat = m.material;
    if (!mat.userData.glass || glassAlt.has(mat)) continue;
    const alt = q.glass
      ? new THREE.MeshPhysicalMaterial({ color: mat.color, roughness: mat.roughness, metalness: 0, transparent: true, opacity: 0.22, depthWrite: false, ior: mat.ior, specularColor: mat.specularColor, name: mat.name })
      : new THREE.MeshPhysicalMaterial({ color: mat.color, roughness: mat.roughness, metalness: 0, transmission: 1, ior: mat.ior, thickness: 0.012, specularColor: mat.specularColor, name: mat.name });
    alt.userData.glass = true;
    glassAlt.set(mat, alt);
    glassAlt.set(alt, mat);
  }

  // ---- moving ----------------------------------------------------------------
  const solids = house.meshes.filter((m) => !m.material.userData.glass);
  // furniture stops you, and is not to be stood on; a rug does neither
  const furniture = new Set();
  house.root.traverse((o) => { if (/^interior\./.test((o.userData && o.userData.aw_element) || '')) o.traverse((c) => { if (c.isMesh) furniture.add(c); }); });
  const mover = new Mover(camera, renderer.domElement, {
    terrain,
    solids,
    furniture: solids.filter((m) => furniture.has(m)),
    floors: solids.filter((m) => !furniture.has(m)),
    onMode: (mode) => {
      $('m-walk').setAttribute('aria-pressed', String(mode === 'walk'));
      $('m-orbit').setAttribute('aria-pressed', String(mode === 'orbit'));
    },
  });
  const pickables = [...house.meshes, ...(ground ? [ground] : [])];

  // indoors, the roofs keep most of the sky's light out (the Mover has
  // indexed the house for ray casts by now, which this uses)
  const t0 = performance.now();
  const roof = roofMap(solids.filter((m) => !furniture.has(m)));
  const dimmed = new Set();
  for (const m of [...solids, ...(ground ? [ground] : [])]) {
    if (dimmed.has(m.material)) continue;
    dimmed.add(m.material);
    addIndoor(m.material, roof);
  }
  plants.shadeUnder(roof); // the potted ones
  const lamps = S.interior ? new Lamps(scene, S.interior.lamps, q.lamps) : null;
  const indoorStops = S.interior ? S.interior.exposure || 0 : 0;
  let inside = 0;
  const eyeWas = new THREE.Vector3(Infinity, 0, 0);
  console.info(`roof map: ${(performance.now() - t0).toFixed(0)} ms`);
  const ray = new THREE.Raycaster();
  ray.firstHitOnly = true;
  const ndc = new THREE.Vector2();
  function pick(x, y, objects) {
    const r = renderer.domElement.getBoundingClientRect();
    ndc.set(((x - r.left) / r.width) * 2 - 1, -((y - r.top) / r.height) * 2 + 1);
    ray.setFromCamera(ndc, camera);
    ray.far = 300;
    const hits = ray.intersectObjects(objects, false).filter((h) => !(h.object.material && h.object.material.userData.glass));
    return hits[0] || null;
  }

  // a ring where you clicked
  const ring = new THREE.Mesh(new THREE.RingGeometry(0.22, 0.3, 40).rotateX(-Math.PI / 2), new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0, depthWrite: false, fog: false }));
  ring.renderOrder = 2;
  scene.add(ring);
  let ringT = 0;

  mover.onTap = (x, y) => {
    const h = pick(x, y, pickables);
    if (!h || !h.face) return;
    const n = h.face.normal.clone().transformDirection(h.object.matrixWorld);
    if (n.y < 0.6 || h.distance > 120) return;
    mover.goTo(h.point);
    ring.position.copy(h.point).addScaledVector(n, 0.02);
    ringT = 1;
    hideHint();
  };

  // long-press a part: where it came from
  const tag = $('tag');
  mover.onHold = (x, y) => {
    const h = pick(x, y, house.meshes);
    if (!h) { tag.hidden = true; return; }
    let o = h.object;
    while (o && !(o.userData && o.userData.aw_element)) o = o.parent;
    const u = o ? o.userData : null;
    if (!u) { tag.hidden = true; return; }
    let src = {};
    try { src = JSON.parse(u.aw_source || '{}'); } catch { src = {}; }
    tag.innerHTML = '';
    const b = document.createElement('b');
    b.textContent = `${u.aw_element} · ${String(u.aw_component || '').replace(/^SM_[A-Z]+_/, '')}`;
    const s1 = document.createElement('span');
    const basis = u.aw_basis === 'assumed' ? 'assumed (not on the drawings)' : `${u.aw_basis || ''}${u.aw_confidence ? `, ${u.aw_confidence} confidence` : ''}`;
    s1.textContent = `${basis}${src.sheet ? ` · sheet: ${src.sheet}` : ''}`;
    tag.append(b, s1);
    if (src.quote || src.note) {
      const s2 = document.createElement('span');
      s2.style.display = 'block';
      s2.textContent = src.quote ? `"${src.quote}"` : src.note;
      tag.append(s2);
    }
    tag.hidden = false;
    const r = tag.getBoundingClientRect();
    tag.style.left = `${Math.min(innerWidth - r.width - 12, Math.max(12, x + 14))}px`;
    tag.style.top = `${Math.min(innerHeight - r.height - 12, Math.max(12, y + 14))}px`;
    clearTimeout(tag._t);
    tag._t = setTimeout(() => { tag.hidden = true; }, 6000);
  };

  // ---- viewpoints ------------------------------------------------------------
  const views = (S.viewpoints || []).map((v) => ({
    ...v,
    eye: fromBlender(...v.position),
    at: fromBlender(...v.target),
  }));
  const nav = $('views');
  nav.innerHTML = '';
  views.forEach((v, i) => {
    const btn = document.createElement('button');
    btn.className = `panel${v.inside ? ' inside' : ''}`;
    btn.textContent = v.label;
    btn.id = `view-${v.id}`;
    btn.addEventListener('click', () => go(i));
    nav.append(btn);
  });
  function mark(i) {
    [...nav.children].forEach((b, k) => b.setAttribute('aria-current', String(k === i)));
    const b = nav.children[i];
    if (b) nav.scrollTo({ left: b.offsetLeft - (nav.clientWidth - b.offsetWidth) / 2, behavior: 'smooth' });
  }
  let current = -1;
  function go(i, now = false) {
    const v = views[i];
    if (!v) return;
    mark(i);
    current = i;
    // a photograph's viewpoint brings its own angle of view (across the
    // width); the others the explorer's usual one
    const vfov = v.hfov
      ? THREE.MathUtils.radToDeg(2 * Math.atan(Math.tan(THREE.MathUtils.degToRad(v.hfov) / 2) / camera.aspect))
      : FOV;
    camera.fov = THREE.MathUtils.clamp(vfov, 20, 85);
    camera.updateProjectionMatrix();
    const mode = v.fly ? 'orbit' : 'walk';
    if (now) {
      camera.position.copy(v.eye);
      camera.lookAt(v.at);
      if (mode === 'walk') { mover.setMode('walk'); mover.placeAt(v.eye, v.at); }
      else { mover.mode = 'walk'; mover.setMode('orbit'); mover.orbit.target.copy(v.at); mover.orbit.update(); }
    } else {
      mover.flyTo(v.eye, v.at, mode);
    }
    try { history.replaceState(null, '', `#${v.id.replace(/[^a-z0-9-]/gi, '-')}`); } catch { /* sandboxed */ }
  }

  // ---- the photograph taken from a viewpoint, laid over the view -------------
  // Its width is the view's (the viewpoint brings the photograph's angle of
  // view across), its middle the view's middle, turned level by its roll.
  // Shown only while standing where it was taken and looking its way:
  // half see-through, then whole, then off.
  const photo = $('photo');
  const bPhoto = $('b-photo');
  let photoStep = 0;
  const PHOTO_OPACITY = [0, 0.5, 1];
  bPhoto.addEventListener('click', () => {
    photoStep = (photoStep + 1) % PHOTO_OPACITY.length;
    bPhoto.setAttribute('aria-pressed', String(photoStep > 0));
  });
  const look = new THREE.Vector3();
  const want = new THREE.Vector3();
  function photoFrame() {
    const v = views[current];
    let here = false;
    if (v && v.photo) {
      camera.getWorldDirection(look);
      want.copy(v.at).sub(v.eye).normalize();
      here = camera.position.distanceTo(v.eye) < 0.4 && look.angleTo(want) < THREE.MathUtils.degToRad(1.5);
    }
    bPhoto.hidden = !here;
    const show = here && photoStep > 0;
    if (show && photo.dataset.src !== v.photo) {
      photo.dataset.src = v.photo;
      photo.alt = 'The photograph taken from here';
      f.url(v.photo).then((u) => { if (photo.dataset.src === v.photo) photo.src = u; });
    }
    photo.hidden = !show;
    if (show) {
      photo.style.opacity = String(PHOTO_OPACITY[photoStep]);
      photo.style.transform = `translateY(-50%) rotate(${-(v.roll || 0)}deg)`;
    }
  }

  // ---- tools -----------------------------------------------------------------
  $('m-walk').addEventListener('click', () => mover.setMode('walk'));
  $('m-orbit').addEventListener('click', () => mover.setMode('orbit'));
  $('b-about').addEventListener('click', () => {
    const open = $('about').hidden;
    $('about').hidden = !open;
    $('b-about').setAttribute('aria-expanded', String(open));
  });
  function setQuality(name_) {
    qname = name_;
    try { localStorage.setItem('aw-quality', name_); } catch { /* private window */ }
    Object.assign(q, QUALITY[name_]);
    renderer.setPixelRatio(q.pixelRatio);
    sun.shadow.mapSize.set(q.shadow, q.shadow);
    if (sun.shadow.map) { sun.shadow.map.dispose(); sun.shadow.map = null; }
    for (const m of house.meshes) {
      const alt = glassAlt.get(m.material);
      if (alt && ((q.glass && !m.material.transmission) || (!q.glass && m.material.transmission))) m.material = alt;
    }
    plants.update(camera.position, f, true);
    $('q-high').setAttribute('aria-pressed', String(name_ === 'high'));
    $('q-low').setAttribute('aria-pressed', String(name_ === 'fast'));
  }
  $('q-high').addEventListener('click', () => setQuality('high'));
  $('q-low').addEventListener('click', () => setQuality('fast'));
  setQuality(qname);

  // the on-screen stick, on touch screens
  if (coarse) {
    const stick = $('stick');
    stick.hidden = false;
    const knob = stick.firstElementChild;
    let sid = null;
    const move = (e) => {
      const r = stick.getBoundingClientRect();
      const dx = (e.clientX - (r.left + r.width / 2)) / (r.width / 2);
      const dy = (e.clientY - (r.top + r.height / 2)) / (r.height / 2);
      const l = Math.hypot(dx, dy), k = l > 1 ? 1 / l : 1;
      mover.stick.set(dx * k, -dy * k);
      knob.style.transform = `translate(${dx * k * 34}px, ${dy * k * 34}px)`;
    };
    stick.addEventListener('pointerdown', (e) => { sid = e.pointerId; stick.setPointerCapture(sid); move(e); hideHint(); if (mover.mode !== 'walk') mover.setMode('walk'); });
    stick.addEventListener('pointermove', (e) => { if (e.pointerId === sid) move(e); });
    const end = (e) => { if (e.pointerId !== sid) return; sid = null; mover.stick.set(0, 0); knob.style.transform = ''; };
    stick.addEventListener('pointerup', end);
    stick.addEventListener('pointercancel', end);
    $('hint').textContent = 'Drag to look · the stick to walk · tap the ground to go there';
  }
  let hintGone = false;
  function hideHint() {
    if (hintGone) return;
    hintGone = true;
    $('hint').classList.add('gone');
  }
  setTimeout(hideHint, 12000);
  window.addEventListener('keydown', hideHint, { once: true });

  addEventListener('resize', () => {
    camera.aspect = innerWidth / innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(innerWidth, innerHeight);
  });

  // ---- start -----------------------------------------------------------------
  const start = views.findIndex((v) => `#${v.id}` === location.hash);
  go(start >= 0 ? start : 0, true);
  plants.update(camera.position, f, true);

  const timer = new THREE.Timer();
  timer.connect(document);
  const focus = new THREE.Vector3();
  const fwd = new THREE.Vector3();
  function frame() {
    timer.update();
    const dt = Math.min(0.1, timer.getDelta());
    mover.update(dt);
    plants.update(camera.position, f);
    // the sun's shadow covers the ground round where you are looking
    camera.getWorldDirection(fwd);
    fwd.y = 0;
    if (fwd.lengthSq() < 1e-6) fwd.set(0, 0, -1);
    fwd.normalize();
    const span = q.shadowSpan;
    focus.copy(mover.mode === 'orbit' ? mover.orbit.target : camera.position).addScaledVector(fwd, mover.mode === 'orbit' ? 0 : span * 0.45);
    const snap = (2 * span) / q.shadow * 4;
    focus.x = Math.round(focus.x / snap) * snap;
    focus.z = Math.round(focus.z / snap) * snap;
    focus.y = terrain ? terrain.heightAt(focus.x, focus.z) : 0;
    sun.target.position.copy(focus);
    sun.position.copy(focus).addScaledVector(sun.userData.dir, 300);
    const sc = sun.shadow.camera;
    if (sc.right !== span) {
      sc.left = -span; sc.right = span; sc.top = span; sc.bottom = -span;
      sc.near = 50; sc.far = 600;
      sc.updateProjectionMatrix();
    }
    if (sky) sky.dome.position.copy(camera.position);
    if (sea) sea.material.userData.time.value += dt;
    for (const t of turbines) t.rotation.y += dt * t.userData.spin;
    if (ringT > 0) {
      ringT = Math.max(0, ringT - dt * 0.8);
      ring.material.opacity = ringT * 0.85;
      ring.visible = ringT > 0;
    }
    if (lamps) lamps.update(camera.position, dt);
    if (indoorStops) {
      // your eyes adjust: a second or so to the rooms' light and back, but
      // at once when you jump to another view
      const now = THREE.MathUtils.smoothstep(roof.under(camera.position), 0.35, 0.85);
      inside = eyeWas.distanceTo(camera.position) > 3 ? now : THREE.MathUtils.damp(inside, now, 2.5, dt);
      eyeWas.copy(camera.position);
      renderer.toneMappingExposure = 2 ** (indoorStops * inside);
    }
    renderer.render(scene, camera);
    photoFrame();
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
  $('load').classList.add('done');
  setTimeout(() => { $('load').hidden = true; }, 900);
  window.__aw = { THREE, renderer, scene, camera, mover, plants, views, go, S };
}

main().catch((err) => {
  console.error(err);
  showError(`Could not load the scene: ${err.message || err}`);
});
