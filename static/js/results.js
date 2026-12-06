// Results panel: case chips + one stage that shows either the rendered video or a three.js viewer
// (local scene crop + animated SMPL-X body). Data per case in static/viewer/<case>/ (export_viewer_data.py):
// meta.json, scene.glb, body.bin.gz (uint16 positions quantised to the motion's box); shared faces.bin.gz.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const ORDER = ['beanbag_h0', 'bathtub_h2', 'bike_h0', 'sofa_h0', 'treadmill', 'roman_chair_h0', 'pull_up', 'climb_shelf', 'bunkbed_h0',
  'office_ladder_h0', 'tall_ladder_h0', 'washing_hand_h0', 'play_drums_h0', 'pool_shot_hall_h2', 'jeep', 'bangkok', 'gym_bike_h0', 'gym_bike_h1'];
const $ = id => document.getElementById(id);
let INDEX = {}, current = null, mode = 'video';

// ---------- data helpers ----------
async function bytes(url) {
  const buf = new Uint8Array(await (await fetch(url)).arrayBuffer());
  if (buf[0] === 0x1f && buf[1] === 0x8b && 'DecompressionStream' in window) {   // gzip (servers usually do not add Content-Encoding for .gz)
    const ds = new Blob([buf]).stream().pipeThrough(new DecompressionStream('gzip'));
    return new Uint8Array(await new Response(ds).arrayBuffer());
  }
  return buf;
}
let FACES = null;
async function faces() { if (!FACES) { const b = await bytes('static/viewer/faces.bin.gz'); FACES = new Uint16Array(b.buffer, b.byteOffset, b.byteLength / 2); } return FACES; }
const cache = {};
async function loadCase(c) {
  if (cache[c]) return cache[c];
  const meta = await (await fetch(`static/viewer/${c}/meta.json`)).json();
  const [b, f, gltf] = await Promise.all([bytes(`static/viewer/${c}/body.bin.gz`), faces(), new GLTFLoader().loadAsync(`static/viewer/${c}/scene.glb`, e => { if (current === c) $('r-loading').textContent = `Loading 3D… ${(e.loaded / 1e6).toFixed(1)}${e.total ? ' / ' + (e.total / 1e6).toFixed(1) : ''} MB`; })]);
  const q = new Uint16Array(b.buffer, b.byteOffset, b.byteLength / 2), n = meta.n_verts, F = meta.frames;
  if (meta.delta) { const L = n * 3; for (let i = L; i < q.length; i++) q[i] = (q[i] + q[i - L]) & 0xffff; }   // frame-to-frame deltas (uint16, mod 2^16)
  const pos = new Float32Array(q.length);
  for (let i = 0; i < q.length; i++) { const k = i % 3; pos[i] = meta.qmin[k] + q[i] * meta.qscale[k]; }
  return (cache[c] = { meta, pos, faces: f, scene: gltf.scene, n, F });
}

// ---------- three.js viewer ----------
const canvas = $('r-canvas');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.outputColorSpace = THREE.SRGBColorSpace;
const scene = new THREE.Scene(); scene.background = new THREE.Color(0xf2f1f5);
const camera = new THREE.PerspectiveCamera(50, 4 / 3, 0.02, 200); camera.up.set(0, 0, 1);   // data is z-up (scan world frame)
const controls = new OrbitControls(camera, canvas); controls.enableDamping = true; controls.dampingFactor = 0.1;
scene.add(new THREE.HemisphereLight(0xffffff, 0x8a8494, 1.6));
const key = new THREE.DirectionalLight(0xffffff, 2.2); key.position.set(2, -3, 5); scene.add(key);
const bodyMat = new THREE.MeshStandardMaterial({ color: new THREE.Color().setRGB(0.456, 0.352, 0.716), roughness: 0.5, metalness: 0.06 });   // the paper's P1 lavender
let bodyMesh = null, sceneObj = null, data = null, t = 0, playing = true, last = performance.now();

function setScene(d) {
  if (sceneObj) scene.remove(sceneObj); if (bodyMesh) { scene.remove(bodyMesh); bodyMesh.geometry.dispose(); }
  sceneObj = d.scene;
  sceneObj.traverse(o => { if (o.isMesh) {
    const col = d.meta.textured ? null : o.geometry.attributes.color, hasCol = !!col;   // textured synthetic scenes: keep their glTF materials
    if (hasCol && !o.geometry.userData.linearised) {   // trimesh writes the scan's sRGB colours as-is; glTF vertex colours are linear -> convert once
      const c = new Float32Array(col.count * 3), tmp = new THREE.Color();
      for (let i = 0; i < col.count; i++) { tmp.setRGB(col.getX(i), col.getY(i), col.getZ(i), THREE.SRGBColorSpace); c[3 * i] = tmp.r; c[3 * i + 1] = tmp.g; c[3 * i + 2] = tmp.b; }
      o.geometry.setAttribute('color', new THREE.BufferAttribute(c, 3)); o.geometry.userData.linearised = true;
    }
    if (hasCol) o.material = new THREE.MeshBasicMaterial({ vertexColors: true });   // scans carry baked light: show colours unlit
    else if (!(d.meta.textured && o.material && o.material.map)) o.material = new THREE.MeshStandardMaterial({ color: 0xc8c8cd, roughness: 0.9 });   // textured synthetic scenes keep their glTF materials
  } });
  scene.add(sceneObj);
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(d.n * 3), 3).setUsage(THREE.DynamicDrawUsage));
  g.setIndex(new THREE.BufferAttribute(new Uint32Array(d.faces), 1));
  bodyMesh = new THREE.Mesh(g, bodyMat); scene.add(bodyMesh);
  data = d; t = 0; resetView(); poseAt(0);
}
function resetView() {
  if (!data) return; const c = data.meta.camera;
  camera.fov = c.fov; camera.position.set(...c.position); controls.target.set(...c.target); camera.updateProjectionMatrix(); controls.update();
}
function poseAt(time) {
  const { pos, n, F, meta } = data; const f = Math.min(time * meta.fps, F - 1), i0 = Math.floor(f), i1 = Math.min(i0 + 1, F - 1), a = f - i0;
  const out = bodyMesh.geometry.attributes.position.array, o0 = i0 * n * 3, o1 = i1 * n * 3;
  for (let k = 0; k < n * 3; k++) out[k] = pos[o0 + k] * (1 - a) + pos[o1 + k] * a;
  bodyMesh.geometry.attributes.position.needsUpdate = true; bodyMesh.geometry.computeVertexNormals();
  const dur = (F - 1) / meta.fps; $('v-seek').value = Math.round(1000 * time / dur); $('v-time').textContent = time.toFixed(1) + ' s';
}
function resize() {
  const r = canvas.parentElement.getBoundingClientRect(); if (!r.width) return;
  renderer.setSize(r.width, r.height, false); camera.aspect = r.width / r.height; camera.updateProjectionMatrix();
}
new ResizeObserver(resize).observe(canvas.parentElement);
function loop(now) {
  requestAnimationFrame(loop); const dt = Math.min(0.1, (now - last) / 1000); last = now;
  if (mode !== '3d' || !data) return;
  if (playing) { const dur = (data.F - 1) / data.meta.fps; t = (t + dt) % (dur + 0.8); poseAt(Math.min(t, dur)); }   // short hold on the last frame
  controls.update(); renderer.render(scene, camera);
}
requestAnimationFrame(loop);

// ---------- UI ----------
async function show3d(c) {
  $('r-loading').hidden = false; $('r-loading').textContent = 'Loading 3D…';
  try { const d = await loadCase(c); if (current === c && mode === '3d') { setScene(d); resize(); } $('r-loading').hidden = true; }
  catch (e) { $('r-loading').textContent = '3D data not available for this case.'; console.error(e); }
}
function select(c) {
  current = c; const m = INDEX[c] || { title: c, prompt: '' };
  document.querySelectorAll('.case-chip').forEach(b => b.classList.toggle('is-active', b.dataset.case === c));
  $('r-title').textContent = m.title; $('r-tag').textContent = m.synthetic ? 'synthetic scene' : 'ScanNet++ scan';
  $('r-prompt').textContent = m.prompt;
  const v = $('r-video'); v.onerror = () => { if (current === c && mode === 'video') setMode('3d'); };   // no rendered video yet -> 3D
  v.src = `static/videos/${c}.mp4`; if (mode === 'video') v.play().catch(() => {});
  if (mode === '3d') show3d(c);
}
function setMode(m) {
  mode = m; $('mode-video').classList.toggle('is-selected', m === 'video'); $('mode-3d').classList.toggle('is-selected', m === '3d');
  $('r-video').hidden = m !== 'video'; $('r-3d').hidden = m !== '3d'; $('r-bar').hidden = m !== '3d';
  if (m === 'video') $('r-video').play().catch(() => {}); else { $('r-video').pause(); show3d(current); }
}
$('mode-video').onclick = () => setMode('video'); $('mode-3d').onclick = () => setMode('3d');
$('v-play').onclick = () => { playing = !playing; $('v-play').innerHTML = `<span class="icon"><i class="fas fa-${playing ? 'pause' : 'play'}"></i></span>`; };
$('v-seek').oninput = e => { if (!data) return; playing = false; $('v-play').innerHTML = '<span class="icon"><i class="fas fa-play"></i></span>'; t = (data.F - 1) / data.meta.fps * e.target.value / 1000; poseAt(t); };
$('v-reset').onclick = resetView;
document.addEventListener('keydown', e => { if (mode === '3d' && e.key === ' ' && e.target === document.body) { e.preventDefault(); $('v-play').click(); } });

(async () => {
  try { (await (await fetch('static/viewer/index.json')).json()).forEach(x => INDEX[x.case] = x); } catch (e) {}
  $('case-chips').innerHTML = ORDER.map(c => `<button class="case-chip${(INDEX[c] || {}).synthetic ? ' is-syn' : ''}" data-case="${c}">${(INDEX[c] || { title: c }).title}</button>`).join('');
  document.querySelectorAll('.case-chip').forEach(b => b.onclick = () => select(b.dataset.case));
  select(ORDER[0]);
})();
