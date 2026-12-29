import { renderRecipes } from "./recipes.js";
import { getMorphTargets, setMorphInfluence } from "./view.js";

const shapes = {
  box: "Блок",
  cone: "Конус",
  cylinder: "Цилиндр",
  torus: "Тор",
  sphere: "Сфера",
  extrude: "Профиль",
  import: "Импорт 3D",
};
const sideTitles = {
  top: "Сверху (+Z)",
  bottom: "Снизу (-Z)",
  front: "Спереди (-Y)",
  back: "Сзади (+Y)",
  left: "Слева (-X)",
  right: "Справа (+X)",
};
const regionOps = {
  cut_hole: "Отверстие",
  cut_box: "Вырез / паз",
  add_boss: "Выступ (цилиндр)",
  add_box: "Выступ (блок)",
  inset: "Смещение грани",
  bevel: "Фаска / скругление",
  bisect: "Срез плоскостью",
  shell: "Оболочка",
};
const animKinds = {
  spin: "Вращение (°/с)",
  bounce: "Прыжки (амплитуда, м)",
  follow: "По кругу (радиус, м)",
  clear_anim: "Убрать анимацию",
};
const matPresets = {
  steel: "Сталь",
  brushed_steel: "Матовая сталь",
  chrome: "Хром",
  gold: "Золото",
  brass: "Латунь",
  copper: "Медь",
  glass: "Стекло",
  water: "Вода",
  ceramic: "Керамика",
  plastic: "Пластик",
  rubber: "Резина",
  wood: "Дерево",
  walnut: "Орех",
  marble: "Мрамор",
  concrete: "Бетон",
  fabric: "Ткань",
  leather: "Кожа",
  brick: "Кирпич",
  clay: "Глина",
  neon: "Неон",
  anodized_black: "Анодированный чёрный",
  titanium: "Титан",
  frosted_glass: "Матовое стекло",
  carbon_fiber: "Карбон",
  matte_plastic: "Матовый пластик",
  velvet: "Бархат",
  terracotta: "Терракота",
  obsidian: "Обсидиан",
  emissive_cyan: "Неоновый циан",
};
const shaderTitles = {
  "": "Без шейдера",
  wood: "Дерево",
  marble: "Мрамор",
  brick: "Кирпич",
  noise: "Шум (бетон)",
  checker: "Шахматы",
  voronoi: "Вороной",
  ripple: "Рябь (вода)",
  windows: "Окна",
  wave: "Волны",
  stripes: "Полосы",
};
const scenePresets = {
  studio: "Студия",
  daylight: "Дневной свет",
  sunset: "Закат",
  night: "Ночь",
  dramatic: "Драматичный",
  product_white: "Предметный белый",
  cyberpunk: "Киберпанк",
  gallery: "Галерея",
};

export { sideTitles };

export function refreshMorphSection(ctx) {
  const { node } = ctx;
  const host = document.getElementById("morphBox");
  if (!host) return;
  host.replaceChildren();
  const chosen = ctx.getChosen();
  const morphs = getMorphTargets(chosen);
  if (!morphs.length) return;
  node("div", host, "Shape Keys (морфинг)", "hint");
  const box = node("div", host, undefined, "morph-box");
  for (const m of morphs) {
    const l = node("label", box, m.name);
    const rng = node("input", l);
    rng.type = "range";
    rng.min = "0";
    rng.max = "1";
    rng.step = "0.02";
    rng.value = String(m.value);
    rng.dataset.morph = m.name;
    rng.oninput = () => setMorphInfluence(chosen, m.name, rng.valueAsNumber);
  }
}

export function renderInspector(ctx) {
  const { $, node, clear, note, log, request, buttons, names, cycleTitles } = ctx;
  const draft = ctx.getDraft();
  const chosen = ctx.getChosen();
  const rev = ctx.getRev();
  const cur = ctx.getCurrent();
  const activeRegion = ctx.getActiveRegion();
  const regionDraft = ctx.regionDraft;
  const isImported = Object.hasOwn(draft.imports || {}, chosen);
  const o = isImported ? draft.imports[chosen] : draft.objects[chosen];
  const g = cur.geometry?.[chosen];
  clear("props");
  if (!o) return;
  $("rev").textContent = "v" + rev;

  function info(parent, key, val) {
    const row = node("div", parent, key, "info");
    node("span", row, val);
  }
  function section(title) {
    const a = node("article", $("props"));
    node("h3", a, title);
    return a;
  }
  function field(parent, key, target, index, color = false) {
    const label = node("label", parent, key),
      inp = node("input", label);
    inp.type = color ? "color" : "number";
    inp.step = "any";
    inp.required = true;
    inp.value = target[index] ?? (color ? "#c78c53" : 0);
    inp.oninput = () => {
      target[index] = color ? inp.value : inp.valueAsNumber;
      ctx.setDirty(true);
      buttons();
      note("Изменения не сохранены");
      if (color) ctx.renderTree();
    };
  }

  if (Object.keys(draft.params || {}).length) {
    const a = section("Параметры сборки");
    for (const k in draft.params) field(a, names[k] || k, draft.params, k);
  }

  const card = section(names[chosen] || chosen);
  const shape = isImported
    ? "import"
    : Array.isArray(o.shape)
      ? o.shape[0]
      : o.shape || "box";
  info(card, "Тип", shapes[shape] || shape);
  info(card, "ID", chosen);
  field(card, "Цвет", o, "color", true);
  const sw = node("div", card, undefined, "palette");
  for (const [title, hex, metal] of [
    ["Медь", "#bf7345", 0.8],
    ["Сталь", "#a8b8cb", 0.82],
    ["Графит", "#293642", 0.25],
    ["Бирюза", "#18a69b", 0.15],
    ["Янтарь", "#f0a533", 0.05],
    ["Керамика", "#faf0df", 0],
  ]) {
    const b = node("button", sw);
    b.style.background = hex;
    b.title = title;
    b.onclick = () => {
      o.color = hex;
      if (draft.mode === "solid") o.metallic = metal;
      ctx.setDirty(true);
      ctx.renderTree();
      renderInspector(ctx);
      buttons();
      note("Материал · " + title);
    };
  }
  const group = node("label", card, "Группа"),
    input = node("input", group);
  input.value = o.group || "main";
  input.pattern = "[a-z][a-z0-9_]{0,35}";
  input.onchange = () => {
    o.group = input.value;
    ctx.setDirty(true);
    buttons();
  };
  if (o.parent || o.on?.length)
    info(card, "Связь", o.parent || o.on.join(", "));
  if (draft.mode === "solid") field(card, "Металличность", o, "metallic");

  const sizes = isImported ? [] : o.size || o.shape.slice(1);
  const tags = o.size
    ? ["X", "Y", "Z"]
    : {
        box: ["X", "Y", "Z"],
        cone: ["Низ · R", "Верх · R", "Высота"],
        cylinder: ["Радиус", "Высота"],
        sphere: ["Радиус"],
        torus: ["Радиус", "Сечение"],
        extrude: ["Контур", "Высота"],
      }[shape];
  if (sizes.length && tags) {
    const geom = section("Размеры · м");
    sizes.forEach((v, i) => {
      if (typeof v === "number")
        field(geom, tags[i], o.size || o.shape, o.size ? i : i + 1);
      else if (typeof v === "string") info(geom, tags[i], v);
    });
  }

  if (draft.mode === "solid") {
    for (const [key, title] of [
      ["at", "Смещение · м"],
      ["rotate", "Поворот · °"],
    ]) {
      const a = section(title);
      const vec = o[key] || [0, 0, 0];
      for (let i = 0; i < 3; i++) {
        if (typeof vec[i] === "string") info(a, "XYZ"[i], vec[i]);
        else {
          field(a, "XYZ"[i], vec, i);
          a.lastChild.lastChild.addEventListener("input", () => {
            o[key] = vec;
          });
        }
      }
    }
  }

  if (g) {
    const a = section("Геометрия");
    info(a, "Грани", g.faces);
    info(
      a,
      g.open ? "Площадь" : "Объём",
      g.open
        ? Math.round((g.area || 0) * 1e4 * 10) / 10 + " см²"
        : Math.round(g.volume * 1e6 * 10) / 10 + " см³",
    );
    info(a, "Компоненты", g.components);
    if (g.surface_hits?.length)
      info(a, "Касания / пересечения", g.surface_hits.join(", "));
  }

  if (draft.mode !== "solid") return;

  if (!isImported) {
    const a = section("Участок и операции");
    const sideRow = node("label", a, "Грань");
    const sideSel = node("select", sideRow);
    for (const [k, label] of Object.entries(sideTitles)) {
      const opt = node("option", sideSel, label);
      opt.value = k;
    }
    sideSel.value = activeRegion?.id === chosen ? activeRegion.side : regionDraft.side;
    sideSel.onchange = () => {
      regionDraft.side = sideSel.value;
      if (activeRegion?.id === chosen) {
        activeRegion.side = sideSel.value;
        ctx.updateRegionBadge();
      }
    };
    const faceBtn = node("button", a, "Замерить грань", "smallbtn");
    faceBtn.onclick = async () => {
      try {
        const res = await request("edit", {
          action: "faces",
          expected: rev,
          data: { id: chosen, side: sideSel.value, outer: true },
        });
        const msg = `${chosen} (${sideSel.value}): ${res.count} тр., ${(res.area_m2 * 1e4).toFixed(1)} см²`;
        note(msg);
        log("Грань", msg);
      } catch (e) {
        note(e.message, true);
      }
    };
    if (activeRegion?.id === chosen && activeRegion.at) {
      info(
        a,
        "Точка (лок.)",
        activeRegion.at.map((n) => (n * 1000).toFixed(1)).join(", ") + " мм",
      );
    }
    const kindRow = node("label", a, "Операция");
    const kindSel = node("select", kindRow);
    for (const [k, label] of Object.entries(regionOps)) {
      const opt = node("option", kindSel, label);
      opt.value = k;
    }
    kindSel.value = regionDraft.kind;
    const paramBox = node("div", a, undefined, "reg-params");
    function regNum(label, key, min = 0.001) {
      const l = node("label", paramBox, label);
      const inp = node("input", l);
      inp.type = "number";
      inp.step = "any";
      inp.min = String(min);
      inp.value = String(regionDraft[key]);
      inp.oninput = () => {
        regionDraft[key] = inp.valueAsNumber;
      };
    }
    function renderRegParams() {
      paramBox.replaceChildren();
      const k = regionDraft.kind;
      if (k === "cut_hole" || k === "add_boss") {
        regNum("Радиус, м", "radius");
        regNum("Глубина/выс., м", "depth");
      } else if (k === "cut_box" || k === "add_box") {
        regNum("Ширина, м", "width");
        regNum("Высота, м", "height");
        regNum("Глубина/выс., м", "depth");
      } else if (k === "inset") {
        regNum("Отступ, м", "amount");
        regNum("Смещение, м", "depth", -10);
      } else if (k === "bevel") {
        regNum("Ширина, м", "radius");
        regNum("Сегменты", "segments", 1);
      } else if (k === "shell") {
        regNum("Стенка, м", "thickness");
      }
    }
    kindSel.onchange = () => {
      regionDraft.kind = kindSel.value;
      renderRegParams();
    };
    renderRegParams();
    const applyBtn = node("button", a, "Применить к участку", "primary smallbtn");
    applyBtn.id = "applyRegion";
    applyBtn.onclick = async () => {
      const k = regionDraft.kind;
      const payload = { id: chosen, kind: k, side: sideSel.value };
      if (activeRegion?.id === chosen && activeRegion.at)
        payload.at = activeRegion.at;
      if (k === "cut_hole" || k === "add_boss") {
        payload.radius = regionDraft.radius;
        payload.depth = regionDraft.depth;
      } else if (k === "cut_box" || k === "add_box") {
        payload.width = regionDraft.width;
        payload.height = regionDraft.height;
        payload.depth = regionDraft.depth;
      } else if (k === "inset") {
        payload.amount = regionDraft.amount;
        payload.depth = regionDraft.depth;
      } else if (k === "bevel") {
        payload.width = regionDraft.radius;
        payload.segments = Math.max(1, Math.round(regionDraft.segments));
      } else if (k === "shell") {
        payload.thickness = regionDraft.thickness;
        payload.open_top = true;
      }
      await ctx.edit("region", payload);
      ctx.clearRegion();
    };
    const ops = o.ops || [];
    if (ops.length) {
      const list = node("div", a, undefined, "ops-list");
      node("div", list, `Стек операций (${ops.length})`, "hint");
      ops.forEach((op, idx) => {
        const row = node("div", list, undefined, "op-item");
        const desc =
          op.op +
          (op.side ? " " + op.side : "") +
          (op.edges ? " " + op.edges : "") +
          (op.width ? ` ${Math.round(op.width * 1000)} мм` : "") +
          (op.shape ? ` ${op.shape[0]}` : "");
        node("span", row, `${idx + 1}. ${desc}`);
        const del = node("button", row, "×");
        del.title = "Удалить операцию";
        del.onclick = () => {
          o.ops.splice(idx, 1);
          ctx.setDirty(true);
          renderInspector(ctx);
          buttons();
          note("Операция удалена из черновика");
        };
      });
    }

    const animSec = section("Анимация и риг");
    const animRow = node("label", animSec, "Действие");
    const animSel = node("select", animRow);
    for (const [k, label] of Object.entries(animKinds)) {
      const opt = node("option", animSel, label);
      opt.value = k;
    }
    const animValRow = node("label", animSec, "Параметр");
    const animValInp = node("input", animValRow);
    animValInp.type = "number";
    animValInp.step = "any";
    animValInp.value = "180";
    animSel.onchange = () => {
      if (animSel.value === "spin") animValInp.value = "180";
      else if (animSel.value === "bounce") animValInp.value = "0.25";
      else if (animSel.value === "follow") animValInp.value = "0.5";
      animValRow.hidden = animSel.value === "clear_anim";
    };
    const applyAnimBtn = node("button", animSec, "Применить анимацию", "primary smallbtn");
    applyAnimBtn.id = "applyAnim";
    applyAnimBtn.onclick = () => {
      const kind = animSel.value;
      const payload = { kind, id: chosen };
      if (kind !== "clear_anim") payload.value = animValInp.valueAsNumber;
      ctx.edit("animate", payload);
    };
    const rigIds = Object.keys(draft.rigs || {});
    if (rigIds.length) {
      const cycRow = node("label", animSec, "Цикл рига");
      const cycSel = node("select", cycRow);
      for (const [k, label] of Object.entries(cycleTitles)) {
        const opt = node("option", cycSel, label);
        opt.value = k;
      }
      const rigBtn = node("button", animSec, "Применить цикл рига", "smallbtn");
      rigBtn.id = "applyRigPose";
      rigBtn.onclick = () =>
        ctx.edit("animate", { kind: "set_rig_pose", rig_id: rigIds[0], cycle: cycSel.value });
    }
  }

  renderRecipes(ctx, section, chosen, draft);
  const pbrSec = section("Материал PBR");
  const curMat = o.material || {};
  const mpRow = node("label", pbrSec, "Пресет");
  const mpSel = node("select", mpRow);
  node("option", mpSel, "— без смены —").value = "";
  for (const [k, label] of Object.entries(matPresets)) {
    const opt = node("option", mpSel, label);
    opt.value = k;
  }
  mpSel.value = curMat.preset || "";
  function pbrField(label, val, max = 1) {
    const l = node("label", pbrSec, label);
    const inp = node("input", l);
    inp.type = "number";
    inp.step = "0.05";
    inp.min = "0";
    inp.max = String(max);
    inp.placeholder = "авто";
    if (val !== undefined && val !== null) inp.value = String(val);
    return inp;
  }
  const roughInp = pbrField("Шероховатость", curMat.roughness, 1);
  const transInp = pbrField("Прозрачность", curMat.transmission, 1);
  const coatInp = pbrField("Лак", curMat.clearcoat, 1);
  const layers = Object.entries({
    aniso: "Анизотропия", sheen: "Бархат", subsurface: "Подповерхностное рассеяние",
    iridescence: "Иризация", dispersion: "Дисперсия", coat_roughness: "Шероховатость лака",
  }).map(([key, title]) => [key, pbrField(title, curMat[key])]);
  const emiInp = pbrField("Свечение", curMat.emission, 20);
  const shRow = node("label", pbrSec, "Шейдер");
  const shSel = node("select", shRow);
  for (const [k, label] of Object.entries(shaderTitles)) {
    const opt = node("option", shSel, label);
    opt.value = k;
  }
  shSel.value = curMat.shader || "";
  const applyMatBtn = node("button", pbrSec, "Применить материал", "primary smallbtn");
  applyMatBtn.id = "applyMat";
  applyMatBtn.onclick = () => {
    const payload = { id: chosen };
    if (mpSel.value) payload.preset = mpSel.value;
    const matPatch = {};
    for (const [key, el] of layers) if (el.value !== "") matPatch[key] = el.valueAsNumber;
    if (roughInp.value !== "") matPatch.roughness = roughInp.valueAsNumber;
    if (transInp.value !== "") matPatch.transmission = transInp.valueAsNumber;
    if (coatInp.value !== "") matPatch.clearcoat = coatInp.valueAsNumber;
    if (emiInp.value !== "") {
      matPatch.emission = emiInp.valueAsNumber;
      if (emiInp.valueAsNumber > 0 && !curMat.emissive && !mpSel.value)
        matPatch.emissive = o.color || "#ff7733";
    }
    if (shSel.value !== (curMat.shader || "")) matPatch.shader = shSel.value || null;
    if (Object.keys(matPatch).length) payload.material = matPatch;
    ctx.edit("material", payload);
  };

  const lightSec = section("Свет и фоторендер");
  const lpRow = node("label", lightSec, "Свет");
  const lpSel = node("select", lpRow);
  for (const [k, label] of Object.entries(scenePresets)) {
    const opt = node("option", lpSel, label);
    opt.value = k;
  }
  const applyLightBtn = node("button", lightSec, "Применить свет", "smallbtn");
  applyLightBtn.id = "applyLight";
  applyLightBtn.onclick = () => ctx.edit("material", { scene_preset: lpSel.value });
  const device = node("select", node("label", lightSec, "Рендер"));
  device.id = "photoBackend";
  for (const [value, title] of [["", "Из сцены"], ["cpu", "Agent3D CPU"], ["gpu", "Vulkan + CPU"]])
    node("option", device, title).value = value;
  const sppRow = node("label", lightSec, "Качество");
  const sppSel = node("select", sppRow);
  for (const [v, lbl] of [
    ["16", "16 spp · быстро"],
    ["32", "32 spp · стандарт"],
    ["64", "64 spp · высоко"],
  ]) {
    const opt = node("option", sppSel, lbl);
    opt.value = v;
  }
  sppSel.value = "16";
  const renderPhotoBtn = node("button", lightSec, "📷 Фоторендер", "primary smallbtn");
  renderPhotoBtn.id = "renderPhotoBtn";
  renderPhotoBtn.onclick = () => ctx.triggerPhotoRender(Number(sppSel.value), true, device.value);

  const hybSec = section("Сетка · UV / Скульпт / Физика");
  info(hybSec, "UV-слои", g?.uv_layers?.length ? g.uv_layers.join(", ") : "нет");
  const uvBtn = node("button", hybSec, "UV-развёртка (Smart)", "smallbtn");
  uvBtn.id = "applyUv";
  uvBtn.onclick = () =>
    ctx.edit("blender_op", { op: "uv_unwrap", id: chosen, method: "smart" });

  const morphHost = node("div", hybSec);
  morphHost.id = "morphBox";
  refreshMorphSection(ctx);

  const skBtn = node("button", hybSec, "＋ Добавить Shape Key", "smallbtn");
  skBtn.id = "addShapeKey";
  skBtn.onclick = () => {
    const idx = getMorphTargets(chosen).length + 1;
    ctx.edit("blender_op", {
      op: "shape_key",
      id: chosen,
      name: "Morph" + idx,
      kind: "inflate",
      strength: 0.35,
    });
  };

  const edRow = node("label", hybSec, "Инструмент");
  const edSel = node("select", edRow);
  for (const [k, label] of [
    ["sculpt_inflate", "Скульпт: Надуть"],
    ["sculpt_smooth", "Скульпт: Сгладить"],
    ["sculpt_pinch", "Скульпт: Сжать"],
    ["edit_subdivide", "Edit: Подразделить"],
    ["edit_decimate", "Edit: Упростить (50%)"],
    ["edit_solidify", "Edit: Толщина (10 мм)"],
    ["edit_extrude", "Edit: Выдавить верх"],
  ]) {
    const opt = node("option", edSel, label);
    opt.value = k;
  }
  const radRow = node("label", hybSec, "Радиус / сила");
  const radInp = node("input", radRow);
  radInp.type = "number";
  radInp.step = "any";
  radInp.min = "0.01";
  radInp.value = "0.14";
  const applyEdBtn = node("button", hybSec, "Применить к мешу", "primary smallbtn");
  applyEdBtn.id = "applyBlenderEdit";
  applyEdBtn.onclick = () => {
    const v = edSel.value;
    const center =
      activeRegion?.id === chosen && activeRegion.at
        ? activeRegion.at
        : g?.origin || [0, 0, 0.15];
    if (v.startsWith("sculpt_")) {
      ctx.edit("blender_op", {
        op: "sculpt",
        id: chosen,
        brush: v.replace("sculpt_", ""),
        at: center,
        radius: radInp.valueAsNumber || 0.14,
        strength: 0.45,
      });
    } else if (v === "edit_subdivide") {
      ctx.edit("blender_op", { op: "edit", id: chosen, kind: "subdivide", cuts: 1, smoothness: 0.5 });
    } else if (v === "edit_decimate") {
      ctx.edit("blender_op", { op: "edit", id: chosen, kind: "decimate", ratio: 0.5 });
    } else if (v === "edit_solidify") {
      ctx.edit("blender_op", { op: "edit", id: chosen, kind: "solidify", thickness: 0.01 });
    } else if (v === "edit_extrude") {
      ctx.edit("blender_op", { op: "edit", id: chosen, kind: "extrude_region", side: "top", depth: 0.03 });
    }
  };

  const simRow = node("div", hybSec, undefined, "sim-row");
  const rbBtn = node("button", simRow, "Rigid Body", "smallbtn");
  rbBtn.id = "applyRigidBody";
  rbBtn.onclick = () => {
    const others = Object.keys({ ...draft.objects, ...(draft.imports || {}) }).filter(
      (k) => k !== chosen,
    );
    ctx.edit("blender_op", {
      op: "rigid_body",
      active: [chosen],
      passive: others.slice(0, 4),
      frames: 48,
      fps: 24,
    });
  };
  const clBtn = node("button", simRow, "Cloth (ткань)", "smallbtn");
  clBtn.id = "applyCloth";
  clBtn.onclick = () => {
    const others = Object.keys({ ...draft.objects, ...(draft.imports || {}) }).filter(
      (k) => k !== chosen,
    );
    ctx.edit("blender_op", {
      op: "cloth",
      id: chosen,
      colliders: others.slice(0, 4),
      frames: 36,
      mode: "animate",
    });
  };

  const bOps = draft.blender_ops || [];
  if (bOps.length) {
    const blist = node("div", hybSec, undefined, "ops-list");
    node("div", blist, `Стек операций (${bOps.length})`, "hint");
    bOps.forEach((bop, idx) => {
      const row = node("div", blist, undefined, "op-item");
      const target = bop.id || (Array.isArray(bop.active) ? bop.active.length + " тел" : "");
      node("span", row, `${idx + 1}. ${bop.op}${bop.kind ? ":" + bop.kind : ""}${bop.brush ? ":" + bop.brush : ""} (${target})`);
      const del = node("button", row, "×");
      del.title = "Удалить операцию";
      del.onclick = () => ctx.edit("blender_op", { remove_index: idx });
    });
  }
}
