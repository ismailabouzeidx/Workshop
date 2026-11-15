// Workshop's editor view: three.js drawing what the simulation owner describes.
//
// Python (desktop/display_view.py) sends a scene payload per scene version and poses
// as physics moves; this page draws them and reports clicks and camera moves back
// through a Qt WebChannel object named `bridge`. MuJoCo and Blender are Z-up, three.js
// is Y-up: MuJoCo content lives under a group rotated into Y-up, and the display glTF
// arrives Y-up from Blender's exporter.
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { KTX2Loader } from 'three/addons/loaders/KTX2Loader.js';
import { HDRLoader } from 'three/addons/loaders/HDRLoader.js';
import { EXRLoader } from 'three/addons/loaders/EXRLoader.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { GTAOPass } from 'three/addons/postprocessing/GTAOPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { SMAAPass } from 'three/addons/postprocessing/SMAAPass.js';
import { OutlinePass } from 'three/addons/postprocessing/OutlinePass.js';
import { RectAreaLightUniformsLib } from 'three/addons/lights/RectAreaLightUniformsLib.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

// Blender's glTF exporter writes photometric light units; Workshop works in watts.
const LUMENS_PER_WATT = 683;
const Z_UP = new THREE.Matrix4().set(1, 0, 0, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1);
const yUp = (v) => new THREE.Vector3(v[0], v[2], -v[1]);
const GEOM = { PLANE: 0, HFIELD: 1, SPHERE: 2, CAPSULE: 3, ELLIPSOID: 4, CYLINDER: 5, BOX: 6, MESH: 7 };
const STUDIO = new THREE.Color(0x1b1d21);
const DAYLIGHT = new THREE.Color(0x9fb6cf);
const DEFAULT_SUN = [0.3, -0.3, -1.0];
const FRUSTUM_POINTS = 18;  // Four rays, four image edges and the up tick, two ends each.

let bridge = {
  ready() {}, loaded() {}, failed(message) { console.error(message); },
  selected(id) { console.log('selected', id); }, cameraMoved() {},
};

const renderer = new THREE.WebGLRenderer({ antialias: false, powerPreference: 'high-performance', preserveDrawingBuffer: true });
renderer.setPixelRatio(window.devicePixelRatio || 1);
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.toneMapping = THREE.AgXToneMapping;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFShadowMap;
document.body.appendChild(renderer.domElement);
RectAreaLightUniformsLib.init();
const pmrem = new THREE.PMREMGenerator(renderer);
const studioLight = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;

const scene = new THREE.Scene();
const perspective = new THREE.PerspectiveCamera(45, 1, 0.02, 2000);
const orthographic = new THREE.OrthographicCamera(-1, 1, 1, -1, -500, 2000);
let camera = perspective;
const view = { lookat: [0, 0, 1], distance: 7, azimuth: 120, elevation: -24, orthographic: false, fovy: 45 };

const target = new THREE.WebGLRenderTarget(1, 1, { type: THREE.HalfFloatType });
const composer = new EffectComposer(renderer, target);
const renderPass = new RenderPass(scene, camera);
const gtao = new GTAOPass(scene, camera, 1, 1);
gtao.updateGtaoMaterial({ radius: 0.6, distanceExponent: 1.0, thickness: 1.0, scale: 1.0, samples: 16 });
const outline = new OutlinePass(new THREE.Vector2(1, 1), scene, camera);
outline.visibleEdgeColor.set(0xff8521);
outline.hiddenEdgeColor.set(0x7a4010);
outline.edgeStrength = 4;
outline.edgeThickness = 1.2;
composer.addPass(renderPass);
composer.addPass(gtao);
composer.addPass(outline);
composer.addPass(new OutputPass());
composer.addPass(new SMAAPass());

// The sun follows what the camera looks at, so its shadow map stays sharp up close.
const sun = new THREE.DirectionalLight(0xffffff, 2.5);
sun.castShadow = true;
sun.shadow.mapSize.set(4096, 4096);
sun.shadow.bias = -0.0003;
sun.shadow.normalBias = 0.02;
scene.add(sun, sun.target);
// A second, dark sun whose shadow map holds only what moves or is lit live (layer 2):
// baked surfaces read it to take the sun's share out of their baked light where a robot
// or a live model shades them, without darkening the shadows already baked in.
const LIVE = 2;
const shade = new THREE.DirectionalLight(0xffffff, 0);
shade.castShadow = true;
shade.shadow.mapSize.set(2048, 2048);
shade.shadow.bias = -0.0003;
shade.shadow.normalBias = 0.02;
shade.shadow.camera.layers.set(LIVE);
scene.add(shade, shade.target);
let sunDirection = yUp(DEFAULT_SUN).normalize();

const mj = new THREE.Group();          // MuJoCo content, in Z-up coordinates.
mj.matrixAutoUpdate = false;
mj.matrix.copy(Z_UP);
const overlays = new THREE.Group();    // Grid, frustums and outlines, also Z-up.
overlays.matrixAutoUpdate = false;
overlays.matrix.copy(Z_UP);
scene.add(mj, overlays);
let environment = null;                // The display glTF root, already Y-up.
let extraLights = [];
let probes = [];                       // The environment as each room's probe saw it (PMREM).
const roomCopies = new Map();          // Material copies reflecting a room other than the first.
let current = null;                    // { version, geoms: [Object3D], dynamic: [index], ... }
let selectedId = null;
let showShadows = true;
const loadingManager = new THREE.LoadingManager();
// GPU-compressed textures (KTX2, Basis Universal), transcoded to what this GPU reads:
// a quarter or less of the memory of the same textures decoded to RGBA.
const ktx2 = new KTX2Loader().setTranscoderPath('./three/examples/jsm/libs/basis/').detectSupport(renderer);
const textureLoader = new THREE.TextureLoader(loadingManager);

// --- rendering on demand -----------------------------------------------------------
let pending = false;
function requestRender() {
  if (pending) return;
  pending = true;
  requestAnimationFrame(() => { pending = false; draw(); });
}
function draw() {
  placeCamera();
  aimSun();
  composer.render();
}
function resize() {
  const w = Math.max(window.innerWidth, 1), h = Math.max(window.innerHeight, 1);
  renderer.setSize(w, h);
  composer.setSize(w, h);
  gtao.setSize(w, h);
  outline.setSize(w, h);
  requestRender();
}
window.addEventListener('resize', resize);

// --- camera: MuJoCo's free camera (lookat, distance, azimuth, elevation) in Z-up ----
function forward() {
  const a = THREE.MathUtils.degToRad(view.azimuth), e = THREE.MathUtils.degToRad(view.elevation);
  return [Math.cos(e) * Math.cos(a), Math.cos(e) * Math.sin(a), Math.sin(e)];
}
function placeCamera() {
  camera = view.orthographic ? orthographic : perspective;
  renderPass.camera = gtao.camera = outline.renderCamera = camera;
  perspective.fov = view.fovy || 45;
  const f = forward();
  const eye = view.lookat.map((v, i) => v - view.distance * f[i]);
  const w = renderer.domElement.width, h = renderer.domElement.height;
  if (view.orthographic) {
    const half = view.distance * Math.tan(THREE.MathUtils.degToRad(perspective.fov / 2));
    Object.assign(orthographic, { left: -half * w / h, right: half * w / h, top: half, bottom: -half });
  } else {
    perspective.aspect = w / Math.max(h, 1);
    // Close enough for a robot's feet at the camera, far enough for a 120 m park.
    perspective.near = Math.max(0.01, view.distance / 400);
    perspective.far = Math.max(500, view.distance * 50);
  }
  camera.position.copy(yUp(eye));
  camera.up.set(0, 1, 0);
  camera.lookAt(yUp(view.lookat));
  camera.updateProjectionMatrix();
}
function aimSun() {
  const focus = yUp(view.lookat);
  const radius = Math.max(6, view.distance * 1.6);
  sun.position.copy(focus).addScaledVector(sunDirection, -2 * radius);
  sun.target.position.copy(focus);
  Object.assign(sun.shadow.camera, { left: -radius, right: radius, top: radius, bottom: -radius, near: 0.1, far: 4 * radius });
  sun.shadow.camera.updateProjectionMatrix();
  shade.position.copy(sun.position);
  shade.target.position.copy(focus);
  Object.assign(shade.shadow.camera, { left: -radius, right: radius, top: radius, bottom: -radius, near: 0.1, far: 4 * radius });
  shade.shadow.camera.updateProjectionMatrix();
}
function reportCamera() {
  bridge.cameraMoved(JSON.stringify(view));
}

const pointer = { x: 0, y: 0, downX: 0, downY: 0, buttons: 0 };
renderer.domElement.addEventListener('contextmenu', (event) => event.preventDefault());
renderer.domElement.addEventListener('pointerdown', (event) => {
  try { renderer.domElement.setPointerCapture(event.pointerId); } catch { /* synthetic events */ }
  Object.assign(pointer, { x: event.clientX, y: event.clientY, downX: event.clientX, downY: event.clientY, buttons: event.buttons });
});
renderer.domElement.addEventListener('pointermove', (event) => {
  if (!(event.buttons & (2 | 4))) return;
  const h = Math.max(window.innerHeight, 1);
  const dx = (event.clientX - pointer.x) / h, dy = (event.clientY - pointer.y) / h;
  pointer.x = event.clientX; pointer.y = event.clientY;
  if (event.shiftKey) {
    // Pan in the view plane, as far as the scene moves under the cursor.
    const f = forward(), up = [0, 0, 1];
    const right = [f[1] * up[2] - f[2] * up[1], f[2] * up[0] - f[0] * up[2], f[0] * up[1] - f[1] * up[0]];
    const n = Math.hypot(...right) || 1;
    const r = right.map((v) => v / n);
    const u = [r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]];
    const scale = 2 * view.distance * Math.tan(THREE.MathUtils.degToRad(perspective.fov / 2));
    view.lookat = view.lookat.map((v, i) => v - (dx * r[i] - dy * u[i]) * scale);
  } else {
    view.azimuth -= dx * 180;
    view.elevation = Math.min(89, Math.max(-89, view.elevation - dy * 180));
  }
  requestRender();
  reportCamera();
});
renderer.domElement.addEventListener('wheel', (event) => {
  event.preventDefault();
  view.distance = Math.min(2000, Math.max(0.05, view.distance * Math.exp(event.deltaY * 0.0012)));
  requestRender();
  reportCamera();
}, { passive: false });
renderer.domElement.addEventListener('pointerup', (event) => {
  if (event.button !== 0 || Math.abs(event.clientX - pointer.downX) + Math.abs(event.clientY - pointer.downY) > 4) return;
  const rect = renderer.domElement.getBoundingClientRect();
  const ndc = new THREE.Vector2(((event.clientX - rect.left) / rect.width) * 2 - 1, -((event.clientY - rect.top) / rect.height) * 2 + 1);
  const ray = new THREE.Raycaster();
  ray.layers.enable(1);  // Invisible stand-ins for environment parts answer clicks.
  ray.setFromCamera(ndc, camera);
  for (const hit of ray.intersectObjects(mj.children, true)) {
    if (hit.object.userData.entity) { bridge.selected(hit.object.userData.entity); return; }
  }
});

// --- MuJoCo content ------------------------------------------------------------------
function setMatrix(object, values, offset, scale) {
  const p = values.slice(offset, offset + 3), m = values.slice(offset + 3, offset + 12);
  object.matrix.set(m[0], m[1], m[2], p[0], m[3], m[4], m[5], p[1], m[6], m[7], m[8], p[2], 0, 0, 0, 1);
  if (scale) object.matrix.scale(scale);
  object.matrixWorldNeedsUpdate = true;
}

async function meshGeometry(entry) {
  // Float32 positions, normals and texture coordinates per vertex, then uint32 indices.
  const buffer = await (await fetch(entry.url)).arrayBuffer();
  const n = entry.count;
  let offset = 0;
  const floats = (size) => { const a = new Float32Array(buffer, offset, n * size); offset += n * size * 4; return a; };
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(floats(3), 3));
  if (entry.normals) geometry.setAttribute('normal', new THREE.BufferAttribute(floats(3), 3));
  if (entry.uv) geometry.setAttribute('uv', new THREE.BufferAttribute(floats(2), 2));
  if (entry.indexed) geometry.setIndex(new THREE.BufferAttribute(new Uint32Array(buffer, offset, entry.triangles * 3), 1));
  geometry.computeBoundingSphere();
  return geometry;
}

async function heightGeometry(entry) {
  const heights = new Float32Array(await (await fetch(entry.url)).arrayBuffer());
  const [sx, sy, sz] = entry.size;
  const geometry = new THREE.PlaneGeometry(2 * sx, 2 * sy, entry.ncol - 1, entry.nrow - 1);
  const position = geometry.attributes.position;
  // PlaneGeometry's rows run from +y to -y; MuJoCo's first row is the lowest y.
  for (let r = 0; r < entry.nrow; r++) {
    for (let c = 0; c < entry.ncol; c++) {
      position.setZ(r * entry.ncol + c, heights[(entry.nrow - 1 - r) * entry.ncol + c] * sz);
    }
  }
  geometry.computeVertexNormals();
  return geometry;
}

function primitive(geom) {
  const [a, b, c] = geom.size;
  switch (geom.type) {
    case GEOM.PLANE: return new THREE.PlaneGeometry(2 * (a || 50), 2 * (b || 50));
    case GEOM.SPHERE: return new THREE.SphereGeometry(a, 48, 24);
    case GEOM.ELLIPSOID: return new THREE.SphereGeometry(1, 48, 24);
    case GEOM.CAPSULE: return new THREE.CapsuleGeometry(a, 2 * b, 12, 32).rotateX(Math.PI / 2);
    case GEOM.CYLINDER: return new THREE.CylinderGeometry(a, a, 2 * b, 48).rotateX(Math.PI / 2);
    case GEOM.BOX: return new THREE.BoxGeometry(2 * a, 2 * b, 2 * c);
    default: return null;
  }
}

function material(entry, textures, geom) {
  const rgba = entry ? entry.rgba : geom.rgba;
  const color = new THREE.Color().setRGB(rgba[0], rgba[1], rgba[2], THREE.SRGBColorSpace);
  const map = entry && entry.texture >= 0 ? textures[entry.texture].clone() : null;
  if (map) {
    map.needsUpdate = true;
    const [rx, ry] = entry.repeat;
    // A uniform texture repeats per meter of the surface, as MuJoCo's texuniform does.
    const scale = entry.uniform ? [2 * (geom.size[0] || 50), 2 * (geom.size[1] || 50)] : [1, 1];
    map.repeat.set(rx * scale[0], ry * scale[1]);
  }
  if (entry && entry.baked) {
    // The texture already holds this surface's lighting.
    return new THREE.MeshBasicMaterial({ map, color: 0xffffff, toneMapped: false });
  }
  const m = new THREE.MeshStandardMaterial({
    color, map, metalness: 0,
    roughness: entry ? Math.min(1, Math.max(0.05, 1 - 0.85 * entry.shininess)) : 0.7,
    transparent: rgba[3] < 1, opacity: rgba[3],
  });
  if (entry && entry.emission > 0) m.emissive = color.clone().multiplyScalar(entry.emission);
  return m;
}

async function buildMuJoCo(payload) {
  const textures = payload.textures.map((t) => {
    const texture = textureLoader.load(t.url);
    texture.flipY = false;  // MuJoCo's rows, in the order its texture coordinates expect.
    texture.colorSpace = THREE.SRGBColorSpace;
    texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
    texture.anisotropy = renderer.capabilities.getMaxAnisotropy();
    return texture;
  });
  const meshes = await Promise.all(payload.meshes.map(meshGeometry));
  const fields = await Promise.all(payload.hfields.map(heightGeometry));
  const objects = [];
  for (const geom of payload.geoms) {
    let geometry = geom.type === GEOM.MESH ? meshes[geom.mesh] : geom.type === GEOM.HFIELD ? fields[geom.hfield] : primitive(geom);
    if (!geometry) { objects.push(null); continue; }
    const object = new THREE.Mesh(geometry, material(payload.materials[geom.material], textures, geom));
    object.matrixAutoUpdate = false;
    object.userData.entity = geom.entity;
    object.userData.scale = geom.type === GEOM.ELLIPSOID ? new THREE.Vector3(...geom.size) : null;
    if (geom.proxy) {
      // Drawn by the display glTF; kept only so clicks find the entity.
      object.layers.set(1);
    }
    object.castShadow = !geom.proxy && !(payload.materials[geom.material] || {}).baked;
    object.receiveShadow = !geom.proxy;
    if (geom.dynamic && !geom.proxy) object.layers.enable(LIVE);
    setMatrix(object, geom.pose, 0, object.userData.scale);
    mj.add(object);
    objects.push(object);
  }
  return objects;
}

// --- the environment's display glTF -------------------------------------------------
// The baked light, less the sun's share where something live shades the surface (the
// dark sun's map, index 1). A lightmap that carries the suns' own light in its alpha
// (blender_display.bake_sun) gives that share exactly; older ones guess it from the
// sun's angle, at most 85% of the light so a shadow keeps the sky's.
const LIVE_SHADOW = `
  #if defined( USE_SHADOWMAP ) && NUM_DIR_LIGHT_SHADOWS > 1
    DirectionalLightShadow liveShadow = directionalLightShadows[ 1 ];
    float lit = getShadow( directionalShadowMap[ 1 ], liveShadow.shadowMapSize, liveShadow.shadowIntensity,
      liveShadow.shadowBias, liveShadow.shadowRadius, vDirectionalShadowCoord[ 1 ] );
    #ifdef BAKED_SUN
      vec3 sunIrradiance = bakedSun * bakedSunScale * directionalLights[ 0 ].color;
      lightMapIrradiance -= ( 1.0 - lit ) * min( sunIrradiance, lightMapIrradiance );
    #else
      vec3 sunIrradiance = directionalLights[ 0 ].color * saturate( dot( geometryNormal, directionalLights[ 0 ].direction ) );
      lightMapIrradiance -= ( 1.0 - lit ) * min( sunIrradiance, 0.85 * lightMapIrradiance );
    #endif
  #endif
`;
// The sun's glint on a baked surface: the specular half of three's direct light, with
// the baked sun irradiance (visibility and angle included) in place of its own.
const SUN_GLINT = `reflectedLight.directSpecular += bakedSun * bakedSunScale * directLight.color
      * BRDF_GGX( directLight.direction, geometryViewDir, geometryNormal, material ) * material.multiScatteringCompensation;`;
const bakedSunScale = { value: 0 };  // 1 / the sun's strength in its mean colour.

function bakedLights(sun) {
  // Without a baked sun, every direct light is already in the lightmap: none are added.
  if (!sun) return '#undef RE_Direct\n#undef RE_Direct_RectArea\n#include <lights_fragment_begin>';
  const begin = THREE.ShaderChunk.lights_fragment_begin;
  const gate = '#if ( NUM_DIR_LIGHTS > 0 ) && defined( RE_Direct )';
  const start = begin.indexOf(gate), end = begin.indexOf('#if ( NUM_RECT_AREA_LIGHTS > 0 )');
  const call = 'RE_Direct( directLight, geometryPosition, geometryNormal, geometryViewDir, geometryClearcoatNormal, material, reflectedLight );';
  if (start < 0 || end < start || !begin.slice(start, end).includes(call)) {
    throw new Error('three.js lights changed: the baked sun cannot be shaded');
  }
  const directional = begin.slice(start, end).replace(gate, '#if ( NUM_DIR_LIGHTS > 0 )').replace(call, SUN_GLINT);
  return '#undef RE_Direct\n#undef RE_Direct_RectArea\n'
    + 'float bakedSun = texture2D( lightMap, vLightMapUv ).a * PI;\n'
    + begin.slice(0, start) + directional + begin.slice(end);
}

// three.js shaders read four texture coordinate sets (uv, uv1–uv3), but glTF allows more and
// a mesh merged from many models can carry six. A texture read from a later set would fail
// to compile and leave the mesh undrawn, so that set moves into one the mesh leaves free.
// Returns the lightmap as this mesh reads it.
function fitTextureSets(mesh, lightmap) {
  const materials = [mesh.material].flat();
  const reads = (m) => Object.values(m).filter((v) => v?.isTexture);
  const used = new Set(materials.flatMap((m) => reads(m).map((t) => t.channel)));
  if (lightmap) used.add(lightmap.channel);
  const free = [1, 2, 3].filter((c) => !used.has(c));
  const moved = new Map();
  for (const late of [...used].filter((c) => c > 3)) {
    const values = mesh.geometry.getAttribute(`texcoord_${late}`);
    if (!values || !free.length) continue;
    const slot = free.shift();
    mesh.geometry.setAttribute(`uv${slot}`, values);
    moved.set(late, slot);
  }
  if (!moved.size) return lightmap;
  const refit = (texture) => {
    if (!moved.has(texture.channel)) return texture;
    const copy = texture.clone();  // Shares the image: the GPU holds it once.
    copy.channel = moved.get(texture.channel);
    return copy;
  };
  const refitMaterial = (m) => {
    if (!reads(m).some((t) => moved.has(t.channel))) return m;
    const copy = m.clone();
    for (const [key, value] of Object.entries(copy)) if (value?.isTexture) copy[key] = refit(value);
    return copy;
  };
  mesh.material = Array.isArray(mesh.material) ? materials.map(refitMaterial) : refitMaterial(materials[0]);
  return lightmap && refit(lightmap);
}

function bakeInto(material, lightmap) {
  // Cycles' diffuse light pass is irradiance / pi; three.js multiplies by albedo / pi.
  material.lightMap = lightmap;
  material.lightMapIntensity = Math.PI;
  const sun = !!lightmap.userData.sun;
  const maps = THREE.ShaderChunk.lights_fragment_maps
    .replace('iblIrradiance += getIBLIrradiance( geometryNormal );', '')
    .replace('irradiance += lightMapIrradiance;', LIVE_SHADOW + 'irradiance += lightMapIrradiance;');
  const lights = bakedLights(sun);
  material.onBeforeCompile = (shader) => {
    shader.uniforms.bakedSunScale = bakedSunScale;
    shader.fragmentShader = (sun ? '#define BAKED_SUN\nuniform float bakedSunScale;\n' : '') + shader.fragmentShader
      .replace('#include <lights_fragment_begin>', lights)
      .replace('#include <lights_fragment_maps>', maps);
  };
  material.customProgramCacheKey = () => (sun ? 'workshop-baked-sun' : 'workshop-baked');
  material.needsUpdate = true;
}

async function buildEnvironment(display) {
  const side = display.side;
  const lightmaps = {};
  for (const [node, entry] of Object.entries(side.lightmaps || {})) {
    const texture = await new EXRLoader().loadAsync(entry.url);
    texture.channel = entry.uv;
    texture.colorSpace = THREE.LinearSRGBColorSpace;
    // EXRLoader stores rows bottom-up while glTF counts v from the top: mirror v.
    texture.repeat.set(1, -1);
    texture.offset.set(0, 1);
    texture.userData.sun = !!entry.sun;
    texture.needsUpdate = true;
    lightmaps[node] = texture;
  }
  if (display.sky) {
    const loader = display.sky.endsWith('.exr') ? new EXRLoader() : new HDRLoader();
    const sky = await loader.loadAsync(display.sky);
    sky.mapping = THREE.EquirectangularReflectionMapping;
    scene.background = scene.environment = sky;
    scene.backgroundIntensity = scene.environmentIntensity = side.sky?.strength ?? 1;
    scene.backgroundRotation.y = scene.environmentRotation.y = side.sky?.rotation_z || 0;
  }
  renderer.toneMappingExposure = 2 ** (side.exposure || 0);
  const gltf = await new GLTFLoader().setKTX2Loader(ktx2).loadAsync(display.glb);
  const root = gltf.scene;
  const suns = [];
  root.traverse((o) => {
    if (o.isLight) {
      o.intensity /= LUMENS_PER_WATT;
      if (o.isDirectionalLight) suns.push(o);
    }
    if (!o.isMesh) return;
    let lightmap = null;
    for (let n = o; n && !lightmap; n = n.parent) lightmap = lightmaps[n.name] || null;
    lightmap = fitTextureSets(o, lightmap);
    const list = Array.isArray(o.material) ? o.material : [o.material];
    // Floors and walls seen at a slant keep their grain, as Cycles' filtering does.
    for (const m of list) {
      for (const key of ['map', 'normalMap', 'roughnessMap', 'metalnessMap', 'emissiveMap', 'aoMap']) {
        if (m[key]) m[key].anisotropy = renderer.capabilities.getMaxAnisotropy();
      }
    }
    const clear = list.some((m) => (m.transmission || 0) > 0 || (m.transparent && m.opacity < 0.5));
    for (const m of list) if (lightmap) bakeInto(m, lightmap);
    // Glass lets the sun through, as the scene's own authoring asks of Cycles.
    o.castShadow = !clear;
    o.receiveShadow = true;
    if (!lightmap && !clear) o.layers.enable(LIVE);
  });
  for (const light of suns) {
    // The editor's sun takes over the authored one, with its colour and strength.
    const from = new THREE.Vector3(), to = new THREE.Vector3();
    light.getWorldPosition(from); light.target.getWorldPosition(to);
    sunDirection = to.sub(from).normalize();
    sun.color.copy(light.color);
    sun.intensity = light.intensity;
    light.parent.remove(light);
  }
  const strength = sun.intensity * (sun.color.r + sun.color.g + sun.color.b) / 3;
  bakedSunScale.value = strength > 0 ? 1 / strength : 0;
  for (const a of side.area_lights || []) {
    // A one-sided Lambertian emitter of power P over area A has radiance P / (pi A).
    const [w, h] = a.size;
    const light = new THREE.RectAreaLight(new THREE.Color(...a.color), a.power / (Math.PI * w * h), w, h);
    light.matrixAutoUpdate = false;
    light.matrix.multiplyMatrices(Z_UP, new THREE.Matrix4().set(...a.matrix.flat()));
    extraLights.push(light);
    scene.add(light);
  }
  return root;
}

function captureProbe(position) {
  const target = new THREE.WebGLCubeRenderTarget(256, { type: THREE.HalfFloatType });
  const probe = new THREE.CubeCamera(0.05, 2000, target);
  probe.position.copy(position);
  probe.update(renderer, scene);
  const texture = pmrem.fromCubemap(target.texture).texture;
  target.dispose();
  return texture;
}

// The scene as seen from each room's probe, once, as what its surfaces reflect: indoors
// the room and its baked light, not the sky outside, which made floors and tables pale;
// and in a house the kitchen, not the living room. The first probe is above the spawn.
function captureReflections({ points, rooms }) {
  // Robots, props and overlays move; the environment stays. Every probe sees the scene
  // as the sky lights it, before any room's reflections are given out.
  const shown = [mj.visible, overlays.visible];
  mj.visible = overlays.visible = false;
  probes = points.map((p) => captureProbe(yUp(p)));
  [mj.visible, overlays.visible] = shown;
  scene.environment = probes[0];
  scene.environmentIntensity = 1;  // The capture already holds the sky's strength.
  scene.environmentRotation.set(0, 0, 0);
  if (probes.length < 2 || !rooms) return;
  const meshes = [];
  environment.traverse((o) => { if (o.isMesh) meshes.push(o); });
  for (const mesh of meshes) reflectRooms(mesh, rooms);
}

// The room whose probe a point reflects: its floor-plan cell, in workshop's x and y.
function roomOf(rooms, p) {
  const i = Math.floor((p.x - rooms.origin[0]) / rooms.step);
  const j = Math.floor((-p.z - rooms.origin[1]) / rooms.step);
  if (i < 0 || j < 0 || i >= rooms.nx || j >= rooms.ny) return 0;
  return Math.max(0, rooms.cells[j * rooms.nx + i]);
}

// A material as drawn in `room`: the first room's probe is the scene's environment; any
// other room's goes on a copy, which keeps the baked lighting's shader changes.
function roomMaterial(material, room) {
  if (room === 0) return material;
  const key = `${material.uuid}/${room}`;
  if (!roomCopies.has(key)) {
    const copy = material.clone();
    copy.onBeforeCompile = material.onBeforeCompile;
    copy.customProgramCacheKey = material.customProgramCacheKey;
    copy.envMap = probes[room];
    roomCopies.set(key, copy);
  }
  return roomCopies.get(key);
}

// How far in front of a surface its room is read: a wall's two faces belong to the two
// rooms they face, though the baked architecture is one mesh.
const ROOM_OFFSET = 0.3;

// Each surface of a mesh reflects the room it faces: a mesh within one room takes that
// room's material copies; one spanning rooms (merged architecture) has its triangles
// regrouped by room, each group drawn with its material's copy for that room.
function reflectRooms(mesh, rooms) {
  mesh.updateWorldMatrix(true, false);
  const materials = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
  if (mesh.isInstancedMesh) { reflectInstances(mesh, rooms, materials); return; }
  let geometry = mesh.geometry;
  const position = geometry.attributes.position, normal = geometry.attributes.normal;
  const count = geometry.index ? geometry.index.count : position.count;
  const vertex = (k) => (geometry.index ? geometry.index.getX(k) : k);
  const toWorldNormal = new THREE.Matrix3().getNormalMatrix(mesh.matrixWorld);
  const a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3();
  const n = new THREE.Vector3(), m = new THREE.Vector3();
  const faces = new Int8Array(count / 3);
  const seen = new Set();
  for (let f = 0; f < faces.length; f++) {
    const [i, j, k] = [vertex(3 * f), vertex(3 * f + 1), vertex(3 * f + 2)];
    a.fromBufferAttribute(position, i); b.fromBufferAttribute(position, j); c.fromBufferAttribute(position, k);
    if (normal) {
      n.fromBufferAttribute(normal, i).add(m.fromBufferAttribute(normal, j)).add(m.fromBufferAttribute(normal, k));
    } else {
      n.subVectors(c, b).cross(m.subVectors(a, b));
    }
    n.applyMatrix3(toWorldNormal).normalize();
    a.add(b).add(c).divideScalar(3).applyMatrix4(mesh.matrixWorld).addScaledVector(n, ROOM_OFFSET);
    faces[f] = roomOf(rooms, a);
    seen.add(faces[f]);
  }
  if (seen.size === 1) {
    const [room] = seen;
    const drawn = materials.map((material) => roomMaterial(material, room));
    mesh.material = Array.isArray(mesh.material) ? drawn : drawn[0];
    return;
  }
  // glTF meshes may share their geometry: regroup a copy.
  const indices = Array.from({ length: count }, (_, k) => vertex(k));
  geometry = mesh.geometry = geometry.clone();
  const groups = geometry.groups.length ? geometry.groups : [{ start: 0, count, materialIndex: 0 }];
  const order = new Uint32Array(count), drawn = [], regrouped = [];
  let at = 0;
  for (const group of groups) {
    for (const room of [...seen].sort()) {
      const start = at;
      for (let f = group.start / 3; f < (group.start + group.count) / 3; f++) {
        if (faces[f] !== room) continue;
        order[at++] = indices[3 * f]; order[at++] = indices[3 * f + 1]; order[at++] = indices[3 * f + 2];
      }
      if (at === start) continue;
      const material = roomMaterial(materials[group.materialIndex ?? 0], room);
      if (!drawn.includes(material)) drawn.push(material);
      regrouped.push([start, at - start, drawn.indexOf(material)]);
    }
  }
  geometry.setIndex(new THREE.BufferAttribute(order, 1));
  geometry.clearGroups();
  for (const [start, length, index] of regrouped) geometry.addGroup(start, length, index);
  mesh.material = drawn;
}

// Copies of a model placed across rooms (GPU instances) each reflect the room they stand
// in: the instances are split into one instanced mesh per room.
function reflectInstances(mesh, rooms, materials) {
  const matrix = new THREE.Matrix4(), point = new THREE.Vector3(), color = new THREE.Color();
  const byRoom = new Map();
  for (let k = 0; k < mesh.count; k++) {
    mesh.getMatrixAt(k, matrix);
    const room = roomOf(rooms, point.setFromMatrixPosition(matrix).applyMatrix4(mesh.matrixWorld));
    if (!byRoom.has(room)) byRoom.set(room, []);
    byRoom.get(room).push(k);
  }
  const drawnFor = (room) => {
    const drawn = materials.map((material) => roomMaterial(material, room));
    return Array.isArray(mesh.material) ? drawn : drawn[0];
  };
  if (byRoom.size === 1) { mesh.material = drawnFor([...byRoom.keys()][0]); return; }
  for (const [room, ids] of byRoom) {
    const part = new THREE.InstancedMesh(mesh.geometry, drawnFor(room), ids.length);
    ids.forEach((k, n) => {
      mesh.getMatrixAt(k, matrix);
      part.setMatrixAt(n, matrix);
      if (mesh.instanceColor) { mesh.getColorAt(k, color); part.setColorAt(n, color); }
    });
    part.name = mesh.name;
    part.position.copy(mesh.position); part.quaternion.copy(mesh.quaternion); part.scale.copy(mesh.scale);
    part.castShadow = mesh.castShadow; part.receiveShadow = mesh.receiveShadow;
    part.layers.mask = mesh.layers.mask;
    mesh.parent.add(part);
  }
  mesh.parent.remove(mesh);
}

function clear() {
  for (const object of [...mj.children]) {
    mj.remove(object);
    object.geometry?.dispose?.();
  }
  if (environment) { scene.remove(environment); environment = null; }
  for (const texture of probes) texture.dispose();
  probes = [];
  for (const copy of roomCopies.values()) copy.dispose();
  roomCopies.clear();
  for (const light of extraLights) scene.remove(light);
  extraLights = [];
}

async function load(payload) {
  clear();
  sunDirection = yUp(payload.sun || DEFAULT_SUN).normalize();
  sun.color.set(0xffffff);
  sun.intensity = payload.environment ? 3.0 : 2.5;
  renderer.toneMappingExposure = 1;
  scene.background = payload.look === 'studio' ? STUDIO : DAYLIGHT;
  scene.environment = studioLight;
  scene.environmentIntensity = payload.look === 'studio' ? 0.45 : 0.8;
  scene.backgroundIntensity = 1;
  const geoms = await buildMuJoCo(payload);
  if (payload.environment) {
    environment = await buildEnvironment(payload.environment);
    scene.add(environment);
    if (payload.probes) captureReflections(payload.probes);
  }
  current = { version: payload.version, geoms, dynamic: payload.geoms.map((g, i) => (g.dynamic ? i : -1)).filter((i) => i >= 0),
              cameras: payload.cameras, entities: payload.entities };
  frustums.geometry.setAttribute('position', new THREE.Float32BufferAttribute(new Float32Array(payload.cameras.length * FRUSTUM_POINTS * 3), 3));
  highlight();
  requestRender();
  bridge.loaded(payload.version);
}

// --- overlays ------------------------------------------------------------------------
const grid = (() => {
  const points = [], colors = [];
  const add = (a, b, c) => { points.push(...a, ...b); colors.push(...c, ...c); };
  for (let i = -20; i <= 20; i++) {
    const v = i / 2, c = i % 2 ? [0.2, 0.22, 0.25] : [0.25, 0.27, 0.3];
    add([-10, v, 0.02], [10, v, 0.02], c);
    add([v, -10, 0.02], [v, 10, 0.02], c);
  }
  add([-10, 0, 0.025], [10, 0, 0.025], [0.43, 0.24, 0.26]);
  add([0, -10, 0.025], [0, 10, 0.025], [0.27, 0.4, 0.34]);
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(points, 3));
  geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
  const lines = new THREE.LineSegments(geometry, new THREE.LineBasicMaterial({ vertexColors: true, toneMapped: false }));
  lines.visible = false;
  overlays.add(lines);
  return lines;
})();
const frustums = new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: 0x73d980, toneMapped: false }));
frustums.frustumCulled = false;
const box = new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: 0xff8521, toneMapped: false }));
box.frustumCulled = false;
overlays.add(frustums, box);

function highlight() {
  outline.selectedObjects = [];
  if (!current || !selectedId) return;
  const entity = (current.entities || {})[selectedId];
  if (entity && entity.shape === 'robot') {
    outline.selectedObjects = current.geoms.filter((g) => g && g.userData.entity === selectedId);
  }
}

function pose(message) {
  if (!current || message.version !== current.version) return;
  const g = message.geoms;
  current.dynamic.forEach((index, k) => {
    const object = current.geoms[index];
    if (object) setMatrix(object, g, 12 * k, object.userData.scale);
  });
  // Each scene camera: rays to its image corners and a tick on the image's top side.
  const position = frustums.geometry.attributes.position;
  if (position) {
    current.cameras.forEach((cam, k) => {
      const o = message.cameras.slice(12 * k, 12 * k + 3), m = message.cameras.slice(12 * k + 3, 12 * k + 12);
      const depth = 0.35, high = depth * Math.tan(THREE.MathUtils.degToRad(cam.fovy) / 2), wide = high * cam.aspect;
      const at = (x, y, z) => [0, 1, 2].map((r) => o[r] + m[3 * r] * x + m[3 * r + 1] * y + m[3 * r + 2] * z);
      const c = [at(-wide, -high, -depth), at(wide, -high, -depth), at(wide, high, -depth), at(-wide, high, -depth)];
      const top = [0, 1, 2].map((r) => (c[2][r] + c[3][r]) / 2);
      const tick = at(0, high * 1.5, -depth);
      const segments = [o, c[0], o, c[1], o, c[2], o, c[3], c[0], c[1], c[1], c[2], c[2], c[3], c[3], c[0], top, tick];
      segments.forEach((p, s) => position.setXYZ(FRUSTUM_POINTS * k + s, ...p));
    });
    position.needsUpdate = true;
  }
  box.geometry.setAttribute('position', new THREE.Float32BufferAttribute(message.outline || [], 3));
  requestRender();
}

// --- the API Python calls ------------------------------------------------------------
window.workshop = {
  async load(payload) {
    try { await load(payload); } catch (error) { bridge.failed(`The view could not load the scene: ${error.message || error}`); }
  },
  pose,
  camera(state) { Object.assign(view, state); requestRender(); },
  select(id) { selectedId = id; highlight(); requestRender(); },
  grid(on) { grid.visible = !!on; requestRender(); },
  shadows(on) { showShadows = !!on; sun.castShadow = shade.castShadow = showShadows; renderer.shadowMap.needsUpdate = true; requestRender(); },
  capture() { draw(); return renderer.domElement.toDataURL('image/png'); },
  // The environment's textures as the GPU holds them: count, bytes and formats.
  textures() {
    const seen = new Set(), formats = {};
    let bytes = 0;
    environment?.traverse((o) => {
      for (const m of [o.material].flat().filter(Boolean)) {
        for (const value of Object.values(m)) {
          // Materials share an image through several texture objects: count each once.
          if (!value?.isTexture || value.isRenderTargetTexture || seen.has(value.source)) continue;
          seen.add(value.source);
          const levels = value.mipmaps?.length ? value.mipmaps : null;
          const size = levels && value.isCompressedTexture
            ? levels.reduce((sum, level) => sum + level.data.byteLength, 0)
            : (value.image?.width || 0) * (value.image?.height || 0) * 4 * (value.generateMipmaps ? 4 / 3 : 1);
          bytes += size;
          const key = value.isCompressedTexture ? `compressed ${value.format}` : 'rgba8';
          formats[key] = (formats[key] || 0) + 1;
        }
      }
    });
    return { count: seen.size, megabytes: bytes / 2 ** 20, formats };
  },
  measure(frames = 30) {
    const gl = renderer.getContext(), px = new Uint8Array(4);
    draw(); gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
    const t0 = performance.now();
    for (let i = 0; i < frames; i++) draw();
    gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
    return { ms: (performance.now() - t0) / frames, triangles: renderer.info.render.triangles, calls: renderer.info.render.calls,
             textures: renderer.info.memory.textures, geometries: renderer.info.memory.geometries };
  },
};
window.addEventListener('error', (event) => bridge.failed(`View error: ${event.message}`));
window.addEventListener('unhandledrejection', (event) => bridge.failed(`View error: ${event.reason?.message || event.reason}`));

resize();
if (window.qt && window.QWebChannel) {
  new QWebChannel(qt.webChannelTransport, (channel) => { bridge = channel.objects.bridge; bridge.ready(); });
} else {
  bridge.ready();
}
