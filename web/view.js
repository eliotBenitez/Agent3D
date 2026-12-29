import * as T from "three";
import { OrbitControls } from "./vendor/controls/OrbitControls.js";
import { GLTFLoader } from "./vendor/loaders/GLTFLoader.js";
import { RoomEnvironment } from "./vendor/environments/RoomEnvironment.js";

const stage = document.getElementById("stage");
const renderer = new T.WebGLRenderer({ antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(2, devicePixelRatio));
stage.append(renderer.domElement);
const camera = new T.PerspectiveCamera(36, 1, 0.001, 1000);
const controls = new OrbitControls(camera, renderer.domElement);
const room = new RoomEnvironment();
const env = new T.PMREMGenerator(renderer).fromScene(room, 0.03);
room.dispose();
const loader = new GLTFLoader();
let scenes = [],
  selected = "",
  failed = [],
  wire = false,
  grid = true,
  radius = 1,
  pivot = new T.Vector3(),
  generation = 0,
  regionMode = false,
  regionCallback = null,
  regionMarker = null,
  mixers = [],
  clipList = [],
  activeClip = "",
  animPlaying = false,
  animTime = 0,
  animDuration = 0,
  animSpeed = 1,
  rafId = null,
  lastTick = 0,
  skeletonHelpers = [],
  showSkeleton = false,
  animFrameCb = () => {};
const zToY = new T.Quaternion().setFromAxisAngle(
  new T.Vector3(1, 0, 0),
  -Math.PI / 2,
);
const yToZ = zToY.clone().invert();
export function onAnimFrame(cb) {
  animFrameCb = cb || (() => {});
}
function stopLoop() {
  if (rafId !== null) {
    cancelAnimationFrame(rafId);
    rafId = null;
  }
}
function applyMixerTime(t) {
  if (!mixers.length || !animDuration) return;
  animTime = ((t % animDuration) + animDuration) % animDuration;
  for (const m of mixers) {
    m.mixer.setTime(animTime);
  }
  draw();
  animFrameCb(animTime, animDuration);
}
function animTick(now) {
  if (!animPlaying || !mixers.length) {
    rafId = null;
    return;
  }
  const dt = Math.min(0.1, Math.max(0, (now - lastTick) / 1000)) * animSpeed;
  lastTick = now;
  applyMixerTime(animTime + dt);
  rafId = requestAnimationFrame(animTick);
}
export function setPlaying(flag) {
  animPlaying = Boolean(flag) && mixers.length > 0;
  stopLoop();
  if (animPlaying) {
    lastTick = performance.now();
    rafId = requestAnimationFrame(animTick);
  }
}
export function setSpeed(mult) {
  const n = Number(mult);
  if (n > 0 && n <= 4) animSpeed = n;
}
export function seekAnim(timeSec) {
  if (!mixers.length || !animDuration) return;
  animTime = Math.max(0, Math.min(animDuration, Number(timeSec) || 0));
  for (const m of mixers) m.mixer.setTime(animTime);
  draw();
  animFrameCb(animTime, animDuration);
}
export function selectClip(name) {
  if (!clipList.some((c) => c.name === name)) return;
  activeClip = name;
  let dur = 0;
  for (const entry of mixers) {
    entry.mixer.stopAllAction();
    const clip = entry.clips.find((c) => c.name === name);
    if (clip) {
      const action = entry.mixer.clipAction(clip);
      action.reset().play();
      dur = Math.max(dur, clip.duration);
    }
  }
  animDuration = dur || 1;
  animTime = 0;
  applyMixerTime(0);
}
export function toggleSkeleton() {
  showSkeleton = !showSkeleton;
  for (const h of skeletonHelpers) h.visible = showSkeleton;
  draw();
  return showSkeleton;
}
export function getAnimInfo() {
  return {
    clips: clipList,
    activeClip,
    playing: animPlaying,
    time: animTime,
    duration: animDuration,
    hasSkeleton: skeletonHelpers.length > 0,
    showSkeleton,
  };
}
let picked = () => {};
export function onPick(f) {
  picked = f;
}
function disposeObject(root, keepTextures = new Set()) {
  const maps = new Set();
  root.traverse((m) => {
    m.shadow?.dispose();
    m.geometry?.dispose();
    if (!m.material) return;
    const materials = Array.isArray(m.material) ? m.material : [m.material];
    for (const mat of materials) {
      for (const value of Object.values(mat)) {
        if (value?.isTexture && !keepTextures.has(value)) maps.add(value);
      }
      mat.dispose();
    }
  });
  for (const map of maps) map.dispose();
}
function dispose(scene) {
  scene.userData.reflection?.dispose();
  disposeObject(scene, new Set(envCache.values()));
}
function make(model, bounds, outdoor, sky, views, setupScene) {
  const scene = new T.Scene();
  scene.environment = env.texture;
  scene.environmentIntensity = 0.68;
  const sun = new T.DirectionalLight(0xfff1de, 2.1);
  sun.position.set(3, 6, 4);
  const rim = new T.DirectionalLight(0xe4f0ff, 1.3);
  rim.position.set(-4, 3, -4);
  if (outdoor) {
    scene.environmentIntensity = 0.53;
    sun.position.set(-14, 23, 12);
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    sun.shadow.normalBias = 0.014;
    sun.shadow.bias = -0.00015;
    Object.assign(sun.shadow.camera, {
      left: -radius, right: radius, top: radius, bottom: -radius, far: 60,
    });
    sun.shadow.camera.updateProjectionMatrix();
    rim.intensity = 0.6;
  }
  const helper = new T.GridHelper(radius * 14, 84, 0x82919b, 0x64737e);
  helper.position.y = bounds.min.y - 0.002 * radius;
  helper.material.transparent = true;
  helper.material.opacity = 0.29;
  helper.name = "grid";
  scene.add(model, helper, sun, rim);
  scene.userData.model = model;
  scene.userData.outdoor = outdoor;
  model.traverse((o) => {
    if (!o.isMesh) return;
    o.castShadow = o.receiveShadow = outdoor;
    let node = o;
    while (node && !node.name.startsWith("p_")) node = node.parent;
    if (node?.userData.a3d_hidden) o.visible = false;
    o.userData.id = (node?.name || o.name).replace(/^p_/, "");
    o.material = o.material.clone();
    o.userData.baseEmissive = o.material.emissive
      ? o.material.emissive.clone()
      : new T.Color(0);
  });
  if (views) scene.userData.views = views;
  if (setupScene) setupScene(scene, sky, sun, rim);
  return scene;
}
const envCache = new Map();
export async function show(
  urls,
  reset,
  { outdoor = false, environmentUrl = null, views = null, setupScene = null } = {},
) {
  const ticket = ++generation;
  let sky = null;
  if (environmentUrl) {
    sky = envCache.get(environmentUrl);
    if (!sky) {
      sky = await new T.TextureLoader().loadAsync(environmentUrl);
      sky.colorSpace = T.SRGBColorSpace;
      sky.mapping = T.EquirectangularReflectionMapping;
      envCache.set(environmentUrl, sky);
    }
  }
  const loaded = await Promise.all(
    urls.map((url) => loader.loadAsync(url)),
  );
  const models = loaded.map((gl) => gl.scene);
  if (ticket !== generation) {
    models.forEach(dispose);
    return;
  }
  stopLoop();
  for (const entry of mixers) entry.mixer.stopAllAction();
  mixers = [];
  clipList = [];
  activeClip = "";
  animPlaying = false;
  animTime = 0;
  animDuration = 0;
  skeletonHelpers = [];
  scenes.forEach(dispose);
  regionMarker = null;
  const bounds = new T.Box3();
  for (const m of models) bounds.expandByObject(m, true);
  radius = bounds.getSize(new T.Vector3()).length() / 2;
  bounds.getCenter(pivot);
  renderer.shadowMap.enabled = outdoor;
  scenes = models.map((m) => make(m, bounds, outdoor, sky, views, setupScene));
  const clipMap = new Map();
  loaded.forEach((gl, idx) => {
    const sc = scenes[idx];
    const seenRoots = new Set();
    gl.scene.traverse((o) => {
      if (!o.isSkinnedMesh || !o.skeleton?.bones?.length) return;
      let root = o.skeleton.bones[0];
      while (root.parent && root.parent.isBone) root = root.parent;
      if (seenRoots.has(root)) return;
      seenRoots.add(root);
      const sk = new T.SkeletonHelper(root);
      sk.visible = showSkeleton;
      if (sk.material) {
        sk.material.depthTest = false;
        sk.material.transparent = true;
        sk.material.opacity = 0.85;
      }
      sk.renderOrder = 998;
      sc.add(sk);
      skeletonHelpers.push(sk);
    });
    if (gl.animations?.length) {
      const mixer = new T.AnimationMixer(gl.scene);
      mixers.push({ mixer, clips: gl.animations });
      for (const c of gl.animations) {
        if (!clipMap.has(c.name)) {
          clipMap.set(c.name, { name: c.name, duration: c.duration });
        }
      }
    }
  });
  clipList = [...clipMap.values()];
  if (reset) fit();
  paint();
  if (clipList.length) {
    selectClip(clipList[0].name);
    setPlaying(true);
  }
  let triangles = 0;
  models.at(-1).traverse((m) => {
    if (m.isMesh)
      triangles +=
        (m.geometry.index?.count || m.geometry.attributes.position.count) / 3;
  });
  document.getElementById("stats").textContent =
    triangles.toLocaleString("ru") + " треугольников";
}
export function fit(view = "iso") {
  const views = scenes[0]?.userData.views;
  const preset =
    views?.[view] ?? (view === "iso" && views ? Object.values(views)[0] : null);
  const ratio = stage.clientWidth / stage.clientHeight / (scenes.length || 1);
  camera.fov = preset?.[2].fov ?? 36;
  if (preset) {
    controls.target.fromArray(preset[1]);
    camera.position.fromArray(preset[0]);
    camera.position.sub(controls.target).multiplyScalar(Math.max(1, 1.32 / ratio)).add(controls.target);
  } else {
    const landscape = scenes[0]?.userData.outdoor && view === "iso";
    const dir = {
      iso: landscape ? [0.4, 1.12, 2] : [0.8, 0.52, 2],
      front: [0, 0, 1],
      side: [1, 0, 0],
      top: [0, 1, 0.00001],
    }[view];
    if (!dir) return;
    controls.target.copy(pivot);
    if (landscape) controls.target.y -= radius * 0.12;
    const d = landscape
      ? radius * 2.45 / Math.min(1, ratio / 1.48)
      : (radius * (view === "iso" ? 3.55 : 3.85)) / Math.min(1, ratio);
    camera.position.copy(controls.target).addScaledVector(new T.Vector3(...dir).normalize(), d);
  }
  camera.near = views ? 0.035 : radius * 0.005;
  camera.far = radius * 200;
  controls.maxDistance = radius * 80;
  controls.minDistance = views ? 0.2 : radius * 0.06;
  controls.update();
  draw();
}
function draw() {
  const w = stage.clientWidth,
    h = stage.clientHeight;
  if (!w || !h || !scenes.length) return;
  const width = w / scenes.length;
  camera.aspect = width / h;
  camera.updateProjectionMatrix();
  renderer.setScissorTest(true);
  scenes.forEach((s, i) => {
    renderer.setViewport(i * width, 0, width, h);
    renderer.setScissor(i * width, 0, width, h);
    if (s.fog) {
      const offset = Math.max(0, camera.position.distanceTo(controls.target) - 22);
      s.fog.near = 19 + offset;
      s.fog.far = 52 + offset;
    }
    s.userData.reflection?.render(renderer, camera, width, h);
    renderer.render(s, camera);
  });
}
function paint() {
  for (const s of scenes) {
    s.getObjectByName("grid").visible = grid;
    s.userData.model.traverse((o) => {
      if (!o.isMesh) return;
      o.material.wireframe = wire;
      if (failed.includes(o.userData.id)) {
        o.material.emissive.setHex(0x9e1305);
      } else {
        const base = o.userData.baseEmissive || new T.Color(0);
        o.material.emissive.copy(base);
        if (o.userData.id === selected) {
          o.material.emissive.offsetHSL(0, 0, 0.04);
          if (base.r === 0 && base.g === 0 && base.b === 0) {
            o.material.emissive.setHex(0x121909);
          }
        }
      }
    });
  }
  draw();
}
export function mark(id, errors = []) {
  selected = id;
  failed = errors;
  paint();
}
export function toggle(which) {
  if (which == "grid") grid = !grid;
  else wire = !wire;
  paint();
}
controls.addEventListener("change", draw);
new ResizeObserver(() => {
  renderer.setSize(stage.clientWidth, stage.clientHeight, false);
  draw();
}).observe(stage);
let start;
const canvas = renderer.domElement;
canvas.addEventListener("pointerdown", (e) => (start = [e.clientX, e.clientY]));
canvas.addEventListener("pointerup", (e) => {
  if (
    !start ||
    e.button !== 0 ||
    Math.hypot(e.clientX - start[0], e.clientY - start[1]) > 5 ||
    !scenes.length
  )
    return;
  const rect = canvas.getBoundingClientRect(),
    x = ((e.clientX - rect.left) * scenes.length) / rect.width,
    y = (e.clientY - rect.top) / rect.height;
  const ray = new T.Raycaster();
  ray.setFromCamera(new T.Vector2((x % 1) * 2 - 1, 1 - y * 2), camera);
  const hit = ray.intersectObject(
    scenes[Math.floor(x)]?.userData.model || scenes[0].userData.model,
    true,
  )[0];
  if (hit) {
    if (regionMode && regionCallback) {
      const worldPt = hit.point.clone().applyQuaternion(yToZ);
      const nMatrix = new T.Matrix3().getNormalMatrix(hit.object.matrixWorld);
      const worldN = (hit.face?.normal || new T.Vector3(0, 1, 0))
        .clone()
        .applyMatrix3(nMatrix)
        .normalize()
        .applyQuaternion(yToZ);
      regionCallback(hit.object.userData.id, worldPt.toArray(), worldN.toArray());
    } else {
      picked(hit.object.userData.id);
    }
  }
});
export function setRegionMode(enabled, callback) {
  regionMode = Boolean(enabled);
  regionCallback = callback || null;
  canvas.style.cursor = regionMode ? "crosshair" : "";
}
export function showRegion(worldPoint, worldNormal) {
  if (regionMarker) {
    disposeObject(regionMarker);
    regionMarker.removeFromParent();
    regionMarker = null;
  }
  if (!worldPoint || !scenes[0]) {
    draw();
    return;
  }
  const group = new T.Group();
  const ptY = new T.Vector3(...worldPoint).applyQuaternion(zToY);
  const nY = new T.Vector3(...(worldNormal || [0, 0, 1]))
    .normalize()
    .applyQuaternion(zToY);
  const markerSize = Math.max(radius * 0.045, 0.006);
  const disc = new T.Mesh(
    new T.RingGeometry(markerSize * 0.55, markerSize, 28),
    new T.MeshBasicMaterial({
      color: 0x38bdf8,
      side: T.DoubleSide,
      depthTest: false,
    }),
  );
  disc.renderOrder = 999;
  disc.quaternion.setFromUnitVectors(new T.Vector3(0, 0, 1), nY);
  const dot = new T.Mesh(
    new T.SphereGeometry(markerSize * 0.25, 16, 12),
    new T.MeshBasicMaterial({ color: 0xbbeb8b, depthTest: false }),
  );
  dot.renderOrder = 1000;
  const arrow = new T.ArrowHelper(
    nY,
    new T.Vector3(0, 0, 0),
    markerSize * 2.8,
    0x38bdf8,
    markerSize * 0.85,
    markerSize * 0.5,
  );
  group.position.copy(ptY);
  group.add(disc, dot, arrow);
  scenes[0].add(group);
  regionMarker = group;
  draw();
}
import { TransformControls } from "./vendor/controls/TransformControls.js";
const gizmo = new TransformControls(camera, canvas);
gizmo.setSize(0.75);
const helper = gizmo.getHelper();
gizmo.addEventListener("change", draw);
gizmo.addEventListener("dragging-changed", (ev) => {
  controls.enabled = !ev.value;
});
let onTransform;
gizmo.addEventListener("mouseUp", () => {
  const obj = gizmo.object;
  if (!obj || !onTransform) return;
  const basis = new T.Quaternion().setFromAxisAngle(
    new T.Vector3(1, 0, 0),
    Math.PI / 2,
  );
  const q = basis
    .clone()
    .multiply(obj.quaternion)
    .multiply(basis.clone().invert());
  onTransform(obj.position.clone().applyQuaternion(basis), q);
});
export function transform(id, mode, callback) {
  helper.removeFromParent();
  gizmo.detach();
  onTransform = callback;
  controls.enabled = true;
  if (!id || !mode) {
    draw();
    return;
  }
  const scene = scenes[0];
  const target = scene?.getObjectByName("p_" + id);
  if (!target) return;
  scene.add(helper);
  gizmo.setMode(mode);
  gizmo.attach(target);
  draw();
}
export function getMorphTargets(id) {
  const scene = scenes.at(-1);
  if (!scene || !id) return [];
  const out = [];
  const seen = new Set();
  scene.userData.model.traverse((o) => {
    if (!o.isMesh || o.userData.id !== id || !o.morphTargetDictionary) return;
    for (const [name, idx] of Object.entries(o.morphTargetDictionary)) {
      if (name.startsWith("cloth_") || seen.has(name)) continue;
      seen.add(name);
      out.push({ name, value: o.morphTargetInfluences?.[idx] ?? 0 });
    }
  });
  return out;
}
export function setMorphInfluence(id, name, value) {
  const v = Math.max(0, Math.min(1, Number(value) || 0));
  for (const scene of scenes) {
    scene.userData.model.traverse((o) => {
      if (!o.isMesh || o.userData.id !== id || !o.morphTargetDictionary) return;
      const idx = o.morphTargetDictionary[name];
      if (idx !== undefined && o.morphTargetInfluences) {
        o.morphTargetInfluences[idx] = v;
      }
    });
  }
  draw();
}
export function setCameraPose(pose) {
  if (!pose?.at || !pose?.look) return;
  const pos = new T.Vector3(...pose.at).applyQuaternion(zToY);
  const tgt = new T.Vector3(...pose.look).applyQuaternion(zToY);
  camera.position.copy(pos);
  controls.target.copy(tgt);
  if (Number.isFinite(Number(pose.fov)) && Number(pose.fov) > 1 && Number(pose.fov) < 175) {
    camera.fov = Number(pose.fov);
  }
  camera.near = Math.max(0.02, Math.min(0.25, radius * 0.002));
  camera.far = Math.max(200, radius * 200);
  controls.maxDistance = Math.max(200, radius * 80);
  controls.minDistance = 0.05;
  camera.updateProjectionMatrix();
  controls.update();
  draw();
}
export function getCameraPose() {
  const views = scenes[0]?.userData.views;
  const preset = views && Object.values(views).find(([eye, target]) =>
    camera.position.distanceToSquared(new T.Vector3(...eye)) < 1e-6 &&
    controls.target.distanceToSquared(new T.Vector3(...target)) < 1e-6
  );
  const at = camera.position.clone().applyQuaternion(yToZ).toArray();
  const look = controls.target.clone().applyQuaternion(yToZ).toArray();
  return {
    at: at.map((n) => +n.toFixed(4)),
    look: look.map((n) => +n.toFixed(4)),
    fov: +camera.fov.toFixed(2),
    ...preset?.[2],
  };
}
export function localFrame(p, q, parent) {
  if (parent) {
    const [w, x, y, z] = parent.q;
    const inverse = new T.Quaternion(x, y, z, w).invert();
    p.sub(new T.Vector3(...parent.origin)).applyQuaternion(inverse);
    q.premultiply(inverse);
  }
  return {
    translate: p.toArray(),
    rotate: new T.Euler()
      .setFromQuaternion(q, "ZYX")
      .toArray()
      .slice(0, 3)
      .map((n) => (n * 180) / Math.PI),
  };
}

export function getViewport() {
  return { scene: scenes[0], camera, mixers, draw };
}
