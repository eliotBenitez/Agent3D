import * as T from "three";

export const lodgeNames = {
  cedar: "Брус и мебель", deck: "Настил", lining: "Внутренняя отделка",
  siding: "Обшивка", bank: "Берег", stone: "Камень", boulders: "Валуны",
  bark: "Кора", ferns: "Папоротники", needles: "Хвоя", zinc: "Кровля",
  steel: "Сталь", brass: "Латунь", wool: "Ткань", leather: "Кожа",
  glass: "Остекление", lake: "Озеро", grass: "Трава", rushes: "Камыш",
  lamp: "Светильники", pages: "Страницы книг",
};

export const lodgeViews = {
  lake: [[10, 2.1, 19], [0, 3.54, 0], { fov: 33.83, aperture: 0.0105, focus: 20.7 }],
  deck: [[3.68, 2.56, 4.65], [2.03, 2.02, 1.35], { fov: 32.18, aperture: 0.0111, focus: 3.58 }],
  dock: [[-1.04, 1.2, 11.44], [-0.74, 0.53, 7.2],
    { fov: 28.68, aperture: 0.0126, focus: 2.72 }],
};

export const lodgeViewLabels = {
  lake: "С озера",
  deck: "Терраса",
  dock: "Причал",
};

export function resolveSceneProfile(spec, project) {
  if (
    spec?.scene?.world?.environment === "misty_pines" ||
    spec?.scene?.render?.water_material === "m_lake" ||
    project === "lodge"
  ) {
    return {
      outdoor: true,
      environmentUrl: "/misty_pines.jpg",
      views: lodgeViews,
      viewLabels: lodgeViewLabels,
      names: lodgeNames,
      setupScene: lightLodge,
    };
  }
  if (spec?.animation?.clips?.some((c) => c.name === "valley") || project === "valley") {
    return { outdoor: true };
  }
  const camera = spec?.scene?.camera;
  if ((spec?.shader_nodes || spec?.modifiers) && camera && !camera.ortho &&
      [...(camera.at || []), ...(camera.look || [])].length === 6 &&
      [...camera.at, ...camera.look, camera.fov ?? 36].every(Number.isFinite)) {
    const yUp = ([x, y, z]) => [x, z, -y];
    const lens = { fov: camera.fov ?? 36 };
    for (const key of ["aperture", "focus"]) {
      if (Number.isFinite(camera[key])) lens[key] = camera[key];
    }
    return {
      outdoor: false,
      views: { recipeCamera: [yUp(camera.at), yUp(camera.look), lens] },
      viewLabels: { recipeCamera: "Камера сцены" },
    };
  }
  return { outdoor: false };
}

// Reflect the scene about the mean water level. The ripple mesh supplies the
// per-fragment normals, so the reflected image follows the model and camera.
function lakeReflection(scene, mesh) {
  const target = new T.WebGLRenderTarget(1, 1, { type: T.HalfFloatType });
  const mirror = new T.PerspectiveCamera();
  const direction = new T.Vector3();
  const plane = new T.Plane(new T.Vector3(0, 1, 0), 0);
  mesh.material.onBeforeCompile = (shader) => {
    shader.uniforms.lakeImage = { value: target.texture };
    shader.vertexShader = "varying vec4 lakeClip;\n" + shader.vertexShader.replace(
      "#include <project_vertex>", "#include <project_vertex>\nlakeClip = gl_Position;",
    );
    shader.fragmentShader = "uniform sampler2D lakeImage; varying vec4 lakeClip;\n" +
      shader.fragmentShader.replace("#include <opaque_fragment>", `
        vec2 uvLake = lakeClip.xy / lakeClip.w * vec2(.5, -.5) + .5;
        vec3 nLake = inverseTransformDirection(normal, viewMatrix);
        vec2 ripple = (viewMatrix * vec4(nLake.x, 0., nLake.z, 0.)).xz;
        vec3 reflection = texture2D(lakeImage, uvLake + ripple * vec2(.07, .35)).rgb;
        float grazing = 1. - saturate(dot(normal, normalize(vViewPosition)));
        outgoingLight = mix(outgoingLight, reflection, .28 + .67 * pow(grazing, 4.));
        #include <opaque_fragment>`);
  };
  return {
    render(renderer, camera, width, height) {
      if (!mesh.visible || mesh.material.wireframe || camera.position.y <= 0) return;
      target.setSize(Math.min(1280, Math.ceil(width)), Math.min(900, height));
      mirror.copy(camera);
      mirror.position.y *= -1;
      camera.getWorldDirection(direction);
      direction.y *= -1;
      mirror.lookAt(direction.add(mirror.position));
      const clipping = renderer.clippingPlanes;
      mesh.visible = false;
      renderer.clippingPlanes = [plane];
      renderer.setRenderTarget(target);
      try {
        renderer.render(scene, mirror);
      } finally {
        renderer.setRenderTarget(null);
        renderer.clippingPlanes = clipping;
        mesh.visible = true;
      }
    },
    dispose() {
      target.dispose();
    },
  };
}

export function lightLodge(scene, sky, sun, rim) {
  scene.background = scene.environment = sky;
  scene.backgroundIntensity = 0.75;
  scene.environmentIntensity = 0.58;
  scene.fog = new T.Fog(0xa6b6c0, 19, 52);
  sun.position.set(6, 25, 9);
  sun.intensity = 1.15;
  sun.color.setHex(0xe4eeff);
  rim.intensity = 0.39;
  const model = scene.userData.model;
  for (const [x, y, z, intensity] of [
    [-0.38, 1.35, 4.45, 28], [1.9, 1.48, 2.92, 23], [-1, 5, 3.13, 30],
    [-3.31, -1.35, 2.79, 3], [3.31, -1.35, 2.79, 3],
    [-1.32, -8.84, 0.54, 1.2], [0.03, -4.97, 0.54, 1.2],
    [2.1, -1.53, 1.97, 1.25], [-3.04, -1.42, 1.53, 1.25],
  ]) {
    const lamp = new T.PointLight(0xffa45b, intensity, intensity > 5 ? 7 : 2);
    lamp.position.set(x, z, -y);
    scene.add(lamp);
  }
  model.traverse((mesh) => {
    if (!mesh.isMesh) return;
    const m = mesh.material;
    for (const tex of [m.map, m.normalMap, m.roughnessMap]) {
      if (tex) tex.anisotropy = 4;
    }
    // Let MSAA resolve the edges of cutout leaves without sorting entire cards.
    if (m.alphaTest > 0) m.alphaToCoverage = true;
    if (mesh.name === "p_glass") {
      // Thin panes use one pass so they stay visible in the lake reflection.
      mesh.castShadow = false;
      m.transmission = 0;
      m.transparent = true;
      m.opacity = 0.12;
      m.depthWrite = false;
    }
    if (mesh.name === "p_lake") {
      mesh.castShadow = false;
      scene.userData.reflection = lakeReflection(scene, mesh);
    }
  });
}
