import {
  localFrame,
  transform,
  show,
  onPick,
  mark,
  fit,
  toggle,
  setRegionMode,
  showRegion,
  getCameraPose,
} from "./view.js";
import { refreshMorphSection, renderInspector, sideTitles } from "./inspector.js";
import { resolveSceneProfile } from "./lodge.js";
import { initFactoryLive } from "./factory-live.js";
import { initTimeline } from "./timeline.js";
import { initVision } from "./vision.js";

const $ = (id) => document.getElementById(id);
const titles = {
  joint: "Шарнирная лампа",
  flange: "Фланец",
  enclosure: "Корпус",
  rack: "Стеллаж",
  lamp: "Настольная лампа",
  character: "Персонаж",
  showcase: "Витрина",
  factory: "Фабрика роботов",
  valley: "Горная долина",
  lodge: "Дом у озера",
  physics: "Физика · Pure-Bob",
};
const names = {
  foot: "Основание",
  hub: "Нижний шарнир",
  arm: "Нижний рычаг",
  joint: "Локтевой шарнир",
  forearm: "Верхний рычаг",
  head: "Верхний шарнир",
  shade: "Плафон",
  bulb: "Лампочка",
  flange: "Фланец",
  case: "Корпус",
  shoulder: "Плечо",
  elbow: "Локоть",
  tilt: "Наклон",
  height: "Высота",
  width: "Ширина",
  stem: "Стойка",
  cap: "Крышка",
  radius: "Радиус",
  slot: "Ширина прорези",
  bolt_circle: "Радиус креплений",
  left: "Левая стенка",
  right: "Правая стенка",
  upper: "Верхняя полка",
  lower: "Нижняя полка",
  vessel: "Сосуд",
  book: "Книга",
  book_b: "Вторая книга",
  hero: "Персонаж",
  hat: "Головной убор",
  visor: "Визор",
  car: "Машина",
  ball: "Сфера",
  beacon: "Маяк",
  plinth: "Подиум",
  orb: "Сфера (стекло)",
  gear: "Шестерня",
  ribbon: "Лента (неон)",
  canopy: "Купол",
  badge: "Логотип",
  floor: "Столешница",
  drop_box: "Куб (физика)",
  pedestal: "Сфера (коллайдер)",
  drape: "Ткань (Cloth)",
  sculpt_orb: "Сфера (Sculpt)",
};
const actions = {
  set: "Параметры",
  apply: "Сборка",
  patch: "Правка детали",
  region: "Участок",
  material: "Материал / Свет",
  animate: "Анимация",
  blender_op: "Сетка/Физика",
  import_mesh: "Импорт 3D",
  rollback: "Откат",
  publish: "Предложение",
};

let proposal = null,
  mode = null,
  activeRegion = null,
  regionDraft = {
    side: "top",
    kind: "cut_hole",
    radius: 0.015,
    depth: 0.03,
    width: 0.04,
    height: 0.03,
    amount: 0.012,
    segments: 3,
    thickness: 0.008,
    at: null,
  };
let project,
  entries = [],
  rev,
  chosen,
  comparing = false,
  busy = false,
  dirty = false,
  errors = [],
  version = 0,
  draft,
  stale = false,
  activeProfile = { outdoor: false },
  historyEtag = null;

const current = () => entries[rev - 1];
const url = (path) => "/api/" + project + "/" + path;
const allNodes = () => ({ ...(draft?.objects || {}), ...(draft?.imports || {}) });
const getNode = (id) =>
  Object.hasOwn(draft?.imports || {}, id)
    ? draft.imports[id]
    : draft?.objects?.[id];

function node(tag, parent, text, cls = "") {
  const e = document.createElement(tag);
  e.className = cls;
  if (text !== undefined) e.textContent = text;
  parent.append(e);
  return e;
}
function note(message, bad = false) {
  $("notice").textContent = message;
  $("notice").className = bad ? "bad" : "";
}
function log(source, msg, bad = false) {
  const e = document.createElement("div");
  e.className = bad ? "event bad" : "event";
  node("time", e, new Date().toLocaleTimeString("ru"));
  node("b", e, source);
  node("span", e, msg);
  $("events").prepend(e);
  if ($("events").children.length > 50) $("events").lastChild.remove();
}
async function request(path, cmd, opts = {}) {
  const r = await fetch(
    url(path),
    cmd
      ? {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-Agent3D": "studio",
          },
          body: JSON.stringify(cmd),
          ...opts,
        }
      : opts,
  );
  const data = await r.json();
  if (!r.ok) throw Error(data.error);
  return data;
}
function clear(id) {
  const e = $(id);
  e.replaceChildren();
  return e;
}

let vision, timeline;

function buttons() {
  const frozen = busy || !!proposal;
  $("simStart").disabled = frozen || comparing || dirty || stale;
  $("settings").disabled = frozen;
  $("verify").hidden = busy || !!proposal;
  $("diffBtn").hidden = frozen || !vision?.hasRefs();
  $("photoBtn").disabled = frozen || draft?.mode !== "solid";
  $("importBtn").disabled = frozen || draft?.mode !== "solid";
  $("provider").disabled = frozen;
  const active = !frozen && rev === entries.length && !stale;
  for (const id of [
    "new",
    "projects",
    "compare",
    "tree",
    "history",
    "props",
    "save",
    "verify",
    "diffBtn",
    "restore",
    "manip",
  ])
    $(id).inert = frozen;
  $("reset").hidden = !dirty;
  $("reset").disabled = frozen;
  $("accept").disabled = busy || stale;
  $("reject").disabled = busy;
  $("ask").hidden = !!proposal;
  $("decision").hidden = !proposal;
  for (const id of ["send", "prompt", "provider", "add", "copy", "remove"])
    $(id).disabled = !active || dirty;
  $("manip").hidden = !active || comparing || draft?.mode !== "solid";
  $("region").disabled = !active || comparing || draft?.mode !== "solid";
  if (!active || comparing || dirty) stopTransform();

  const past = rev !== entries.length;
  $("save").disabled = busy || past || !dirty || stale;
  $("restore").disabled = busy || !past || stale;
  $("verify").disabled = busy || past || dirty;
  $("projects").disabled = busy;
  $("compare").disabled = busy || entries.length < 2;
  $("compare").classList.toggle("active", comparing);
  $("compare").textContent = comparing ? "Закрыть сравнение" : "◫  Сравнить";
  $("props").inert = past || frozen;
}

function pair() {
  return comparing
    ? [rev === entries.length ? rev - 1 : rev, entries.length]
    : [rev];
}

function renderTree() {
  const cont = clear("tree"),
    objs = allNodes();
  $("count").textContent = Object.keys(objs).length;
  const seen = new Set();
  function add(k) {
    if (seen.has(k)) return;
    const o = objs[k],
      parent = o.parent || o.on?.[0];
    if (parent && objs[parent]) add(parent);
    seen.add(k);
    const b = node(
      "button",
      cont,
      undefined,
      "row" +
        (k === chosen ? " active" : "") +
        (errors.includes(k) ? " bad" : ""),
    );
    b.dataset.id = k;
    b.title = k;
    let level = 0,
      p = parent;
    while (p && objs[p]) {
      level++;
      p = objs[p].parent || objs[p].on?.[0];
    }
    b.style.paddingLeft = 10 + Math.min(level, 6) * 10 + "px";
    if (parent) node("span", b, "└", "hint");
    node("i", b).style.background = o.color || "#c78c53";
    node("b", b, ctx.names[k] || k);
    if (errors.includes(k)) node("em", b, "!");
    else if (comparing) {
      const [a, c] = pair().map((n) => entries[n - 1]);
      const state = (e) => [
        e.spec.objects[k] || e.spec.imports?.[k],
        e.geometry?.[k]?.bounds,
      ];
      if (JSON.stringify(state(a)) !== JSON.stringify(state(c)))
        node("em", b, "Δ");
    }
    b.onclick = () => choose(k);
  }
  Object.keys(objs).forEach(add);
  mark(chosen, errors);
}

function renderHistory() {
  const h = clear("history");
  for (const e of [...entries].reverse()) {
    const b = node(
      "button",
      h,
      undefined,
      "row" + (e.revision === rev ? " active" : ""),
    );
    node("small", b, "v" + e.revision);
    node("b", b, actions[e.action] || e.action);
    node("em", b, e.actor || "");
    b.disabled = busy;
    b.onclick = () => {
      if (!busy && discard()) display(e.revision);
    };
  }
}

function discard() {
  return !dirty || confirm("Отменить несохранённые изменения?");
}

function updateRegionBadge() {
  const badge = $("regionBadge");
  badge.replaceChildren();
  if (!activeRegion) {
    badge.hidden = true;
    return;
  }
  badge.hidden = false;
  node(
    "span",
    badge,
    `Участок: ${activeRegion.id} · ${sideTitles[activeRegion.side] || activeRegion.side}` +
      (activeRegion.at
        ? ` (${activeRegion.at.map((n) => (n * 1000).toFixed(0)).join(", ")} мм)`
        : ""),
  );
  const clr = node("button", badge, "×");
  clr.title = "Сбросить участок";
  clr.onclick = clearRegion;
}

function clearRegion() {
  activeRegion = null;
  showRegion(null);
  updateRegionBadge();
}

function closestSide(normal) {
  const [x, y, z] = normal;
  const axes = [
    ["right", x],
    ["left", -x],
    ["back", y],
    ["front", -y],
    ["top", z],
    ["bottom", -z],
  ];
  axes.sort((a, b) => b[1] - a[1]);
  return axes[0][0];
}

function stopTransform() {
  if (mode) {
    transform(null);
    setRegionMode(false);
    mode = null;
    for (const k of ["translate", "rotate", "region"])
      $(k).classList.remove("active");
  }
}

async function triggerPhotoRender(spp = 24, useViewportCam = true) {
  if (busy || draft?.mode !== "solid") return;
  busy = true;
  buttons();
  const native = current().spec.scene?.render?.engine === "agent3d";
  const size = native ? "1920x1200" : "800x600";
  note(`${native ? "Agent3D" : "Фоторендер"} · ${size} · ${spp} spp…`);
  try {
    const res = await request("edit", {
      action: "render_photo",
      expected: rev,
      data: {
        size,
        spp,
        camera: useViewportCam ? getCameraPose() : undefined,
      },
    });
    $("full").src = res.url;
    $("downloadLight").href = res.url;
    $("downloadLight").download = res.filename;
    $("downloadLight").hidden = false;
    $("light").showModal();
    log("Фоторендер", `${res.filename} · ${res.size} · ${res.spp} spp`);
    note(`Готово · ${res.filename}`);
  } catch (e) {
    note(e.message, true);
    log("Ошибка", e.message, true);
  } finally {
    busy = false;
    buttons();
  }
}

async function render(reset) {
  $("simStart").hidden = true;
  $("lodgeViews").hidden = true;
  stopTransform();
  const ticket = ++version;
  const nums = pair();
  clear("labels");
  if (!comparing && !proposal) $("strip").hidden = true;
  if (comparing) nums.forEach((n) => node("span", $("labels"), "Версия " + n));
  $("loading").textContent = "Загрузка модели…";
  try {
    activeProfile = resolveSceneProfile(current()?.spec, project);
    await show(
      nums.map((n) => url(n + ".glb")),
      reset,
      activeProfile,
    );
    if (ticket === version) {
      const bar = clear("lodgeViews");
      if (activeProfile.views) {
        for (const key of Object.keys(activeProfile.views)) {
          const btn = node("button", bar, activeProfile.viewLabels?.[key] || key);
          btn.id = key;
          btn.onclick = () => fit(key);
        }
        if (project === "lodge") {
          const link = node("a", bar, "Сравнить рендеры");
          link.href = "/renders/lodge_compare.html";
          link.target = "_blank";
          link.rel = "noopener";
          link.title = "Открыть сохранённые кадры Agent3D и Cycles";
        }
        bar.hidden = false;
      }
      renderTree();
    }
    timeline.syncTimeline();
    refreshMorphSection(ctx);
    if (ticket === version) $("loading").textContent = "";
  } catch (e) {
    if (ticket === version) $("loading").textContent = "Не удалось открыть GLB";
    log("Ошибка", e.message, true);
  }
}

async function display(n, reset = true) {
  stopTransform();
  rev = n;
  dirty = false;
  stale = false;
  errors = [];
  draft = structuredClone(current().spec);
  const allKeys = Object.keys(allNodes());
  if (!allKeys.includes(chosen))
    chosen = draft.objects.shade ? "shade" : allKeys[0];
  renderHistory();
  renderTree();
  renderInspector(ctx);
  buttons();
  $("download").href = url(n + ".glb");
  $("download").download = project + "-v" + n + ".glb";
  if (current().memory) log("Память", current().memory);
  note(
    n === entries.length
      ? "Текущая версия"
      : "Просмотр истории · только чтение",
  );
  await render(reset);
}

async function refresh(force = false, reset = false) {
  const name = project;
  const headers = !force && historyEtag ? { "If-None-Match": historyEtag } : undefined;
  const r = await fetch(url("history"), headers ? { headers } : {});
  if (r.status === 304) {
    if (project !== name || (!force && busy)) return;
    $("live").textContent = "●  На связи";
    $("live").className = "";
    return;
  }
  const list = await r.json();
  if (!r.ok) throw Error(list.error);
  const etag = r.headers.get("ETag");
  if (project !== name || (!force && busy)) return;
  historyEtag = etag;
  if (proposal && !force) {
    if (list.length !== rev) {
      stale = true;
      buttons();
      note("Сцена изменилась. Отклоните устаревший вариант.", true);
    }
    return;
  }
  $("live").textContent = "●  На связи";
  $("live").className = "";
  if (!force && entries.length >= list.length) return;
  const wasHead = rev === entries.length;
  const fresh = list.slice(entries.length);
  entries = list;
  for (const e of fresh.slice(-5))
    log(
      e.actor || "Проект",
      "v" +
        e.revision +
        " · " +
        actions[e.action] +
        " · " +
        e.changed.length +
        " изм.",
    );
  if (force || (!dirty && wasHead)) await display(entries.length, reset);
  else {
    if (dirty) {
      stale = true;
      note("Есть новая версия. Выберите её в истории.", true);
    }
    renderHistory();
    buttons();
    renderTree();
    if (comparing) await render(true);
  }
}

async function edit(action, data) {
  if (busy || stale) return;
  busy = true;
  buttons();
  renderHistory();
  note("Выполняется проверка…");
  const cmd = { action, data, expected: entries.length };
  try {
    await request("edit", cmd);
    if (action === "verify") {
      note("Проверка пройдена");
      log("Контроль", "Файл v" + rev + " проверен (GLB)");
      errors = [];
      renderTree();
    } else await refresh(true);
  } catch (e) {
    const raw = e.message;
    const msg = raw.includes("forbidden surface intersection")
      ? "Запрещённое пересечение · " + raw.split(" forbidden")[0]
      : raw.includes("wrong genus")
        ? "Нарушена топология · " + raw.split(" wrong")[0]
        : raw.includes("Stale revision")
          ? "Версия устарела. Выберите актуальную версию."
          : raw;
    errors = Object.keys(allNodes()).filter((k) =>
      raw.split(/[^a-z0-9_]+/).includes(k),
    );
    renderTree();
    note(msg, true);
    log("Ошибка", msg, true);
  } finally {
    busy = false;
    buttons();
    renderHistory();
  }
}

function choose(k) {
  if (busy || proposal) return;
  stopTransform();
  if (!Object.hasOwn(allNodes(), k)) return;
  chosen = k;
  renderTree();
  renderInspector(ctx);
}
onPick(choose);

async function openProject() {
  if (!discard()) {
    $("projects").value = project;
    return;
  }
  project = $("projects").value;
  vision.clearAllRefs();
  clearRegion();
  if ($("provider").value === "silhouette") $("provider").value = "local";
  chosen = null;
  entries = [];
  historyEtag = null;
  comparing = false;
  clear("events");
  await refresh(true, true);
}

$("save").onclick = () => {
  const invalid = [...$("props").querySelectorAll("input")].find(
    (x) => !x.reportValidity(),
  );
  if (invalid || JSON.stringify(draft).includes(":null"))
    return note("Проверьте значения полей", true);
  const objChanges = Object.entries(draft.objects).filter(
    ([id, o]) =>
      JSON.stringify(o) !== JSON.stringify(current().spec.objects[id]),
  );
  const impChanges = Object.entries(draft.imports || {}).filter(
    ([id, o]) =>
      JSON.stringify(o) !== JSON.stringify(current().spec.imports?.[id]),
  );
  const changes = Object.fromEntries([...objChanges, ...impChanges]);
  const paramsChanged =
    JSON.stringify(draft.params) !== JSON.stringify(current().spec.params);
  if (paramsChanged && Object.keys(changes).length) edit("apply", draft);
  else if (paramsChanged) edit("set", draft.params);
  else if (Object.keys(changes).length) edit("patch", changes);
  else {
    dirty = false;
    buttons();
    note("Нет изменений");
  }
};
$("verify").onclick = () => edit("verify");
$("restore").onclick = () => {
  if (discard()) edit("restore", rev);
};
$("compare").onclick = () => {
  comparing = !comparing;
  buttons();
  renderTree();
  render(true);
};
for (const k of ["iso", "top", "front", "side", "fit"])
  $(k).onclick = () => fit(k === "fit" ? "iso" : k);
for (const k of ["wire", "grid"])
  $(k).onclick = () => {
    $(k).classList.toggle("active");
    toggle(k);
  };

$("region").onclick = () => {
  if (mode === "region") {
    stopTransform();
    return;
  }
  if (dirty) return note("Примените или сбросьте текущие правки.", true);
  stopTransform();
  mode = "region";
  $("region").classList.add("active");
  note("Кликните по грани 3D-модели, чтобы выбрать участок");
  setRegionMode(true, (id, worldPt, worldNormal) => {
    if (!Object.hasOwn(allNodes(), id)) return;
    chosen = id;
    const geo = current().geometry?.[id];
    const [x, y, z] = worldPt;
    let localPt = [x, y, z];
    let localN = worldNormal;
    if (geo && geo.origin && geo.q) {
      const [qw, qx, qy, qz] = geo.q;
      const rotByInv = (v) => {
        const [vx, vy, vz] = v;
        const ix = -qx, iy = -qy, iz = -qz;
        const tw = -ix * vx - iy * vy - iz * vz;
        const tx = qw * vx + iy * vz - iz * vy;
        const ty = qw * vy + iz * vx - ix * vz;
        const tz = qw * vz + ix * vy - iy * vx;
        return [
          tw * -ix + tx * qw + ty * -iz - tz * -iy,
          tw * -iy + ty * qw + tz * -ix - tx * -iz,
          tw * -iz + tz * qw + tx * -iy - ty * -ix,
        ];
      };
      localPt = rotByInv([x - geo.origin[0], y - geo.origin[1], z - geo.origin[2]]);
      localN = rotByInv(worldNormal);
    }
    const side = closestSide(localN);
    activeRegion = {
      id,
      side,
      at: localPt.map((n) => +n.toFixed(5)),
      normal: localN.map((n) => +n.toFixed(4)),
    };
    regionDraft.side = side;
    showRegion(worldPt, worldNormal);
    updateRegionBadge();
    renderTree();
    renderInspector(ctx);
    note(`Выбран участок: ${id} · ${sideTitles[side]}`);
  });
};

for (const k of ["translate", "rotate"]) {
  $(k).onclick = () => {
    if (mode === k) {
      stopTransform();
      return;
    }
    if (dirty) return note("Примените или сбросьте текущие правки.", true);
    const obj = getNode(chosen),
      key = k === "translate" ? "at" : "rotate";
    if (!obj) return;
    if (obj[key]?.some((x) => typeof x === "string"))
      return note(
        "Ось связана с параметром сборки. Измените параметр в инспекторе.",
        true,
      );
    stopTransform();
    mode = k;
    $(k).classList.add("active");
    transform(chosen, k, (p, q) => {
      obj[key] = localFrame(p, q, current().geometry[obj.parent])[k].map(
        (n) => +n.toFixed(6),
      );
      dirty = true;
      renderInspector(ctx);
      buttons();
      note("Зависимые детали пересчитаются при сохранении");
    });
  };
}

$("reset").onclick = () => display(entries.length);
$("new").onclick = async () => {
  if (!discard()) return;
  const name = prompt(
    "Имя проекта · латинские буквы, цифры и дефис",
    "scene-" + Date.now().toString().slice(-5),
  );
  if (!name) return;
  busy = true;
  buttons();
  try {
    const res = await fetch("/create", {
      method: "POST",
      headers: { "X-Agent3D": "studio", "Content-Type": "application/json" },
      body: JSON.stringify({ name }),
    });
    const data = await res.json();
    if (!res.ok) throw Error(data.error);
    dirty = false;
    node("option", $("projects"), name).value = name;
    $("projects").value = name;
    await openProject();
  } catch (e) {
    note(e.message, true);
  } finally {
    busy = false;
    buttons();
    renderHistory();
  }
};

async function addObject(type) {
  const solid = draft.mode === "solid";
  if (type === "copy" && Object.hasOwn(draft.imports || {}, chosen))
    return note("Копирование доступно для процедурных деталей.", true);
  if (!solid && !["box", "cylinder", "copy"].includes(type))
    return note("Эта сборка поддерживает блоки и цилиндры.", true);
  let n = 1;
  while (Object.hasOwn(allNodes(), type + n)) n++;
  const id = type + n;
  const shape = {
    box: [0.15, 0.15, 0.15],
    sphere: [0.08],
    cylinder: [0.08, 0.16],
    cone: [0.09, 0.025, 0.16],
    torus: [0.09, 0.023],
  };
  const obj =
    type === "copy"
      ? structuredClone(draft.objects[chosen])
      : solid
        ? { shape: [type, ...shape[type]], color: "#b8c5d3" }
        : { shape: type, size: [0.15, 0.15, 0.15], color: "#b8c5d3" };
  if (solid) {
    const g = current().geometry,
      max = Math.max(...Object.values(g).map((v) => v.bounds[1][0]));
    const ref = g[chosen];
    delete obj.parent;
    obj.at =
      type === "copy"
        ? [
            max + 0.05 + ref.origin[0] - ref.bounds[0][0],
            ...ref.origin.slice(1),
          ]
        : [max + 0.2, 0, 0.1];
  } else {
    delete obj.on;
    const list = (await request("history")).at(-1);
    if (list.revision !== rev) return note("Версия устарела", true);
    const val = (x) => (typeof x === "string" ? draft.params[x.slice(1)] : x);
    const edge = Math.max(
      ...Object.values(draft.objects)
        .filter((o) => !o.on?.length)
        .map((o) => val(o.xy?.[0] || 0) + val(o.size[0]) / 2),
    );
    obj.xy = [edge + 0.05 + val(obj.size[0]) / 2, 0];
  }
  await edit("patch", { [id]: obj });
  if (draft.objects[id]) {
    choose(id);
    fit();
  }
}

$("add").onchange = () => {
  const t = $("add").value;
  $("add").value = "";
  if (t) addObject(t);
};
$("copy").onclick = () => addObject("copy");
$("remove").onclick = () => {
  if (confirm("Удалить деталь " + chosen + "?"))
    edit("patch", { [chosen]: null });
};
$("photoBtn").onclick = () => {
  const render = current().spec.scene?.render;
  triggerPhotoRender(render?.engine === "agent3d" ? render.spp ?? 32 : 24);
};
$("importBtn").onclick = () => $("importFile").click();
$("importFile").onchange = async () => {
  const file = $("importFile").files[0];
  $("importFile").value = "";
  if (!file) return;
  if (file.size > 16000000) return note("Файл больше 16 МБ", true);
  const b64 = await new Promise((res, rej) => {
    const r = new FileReader();
    r.onload = () => res(r.result.split(",")[1]);
    r.onerror = rej;
    r.readAsDataURL(file);
  });
  await edit("import_mesh", { filename: file.name, content: b64 });
};
$("closeLight").onclick = () => $("light").close();

const ctx = {
  $,
  node,
  clear,
  note,
  log,
  request,
  buttons,
  url,
  get names() { return activeProfile.names || names; },
  regionDraft,
  getDraft: () => draft,
  getChosen: () => chosen,
  getRev: () => rev,
  getCurrent: current,
  getActiveRegion: () => activeRegion,
  getProposal: () => proposal,
  setProposal: (v) => (proposal = v),
  isBusy: () => busy,
  setBusy: (v) => (busy = v),
  setDirty: (v) => (dirty = v),
  setComparing: (v) => (comparing = v),
  setErrors: (v) => (errors = v),
  renderTree,
  renderHistory,
  updateRegionBadge,
  clearRegion,
  refresh,
  edit,
  triggerPhotoRender,
  syncTimeline: () => timeline.syncTimeline(),
  cycleTitles: {},
};

timeline = initTimeline(ctx);
initFactoryLive(ctx);
ctx.cycleTitles = timeline.cycleTitles;
vision = initVision(ctx);

$("projects").onchange = openProject;
for (const p of await (await fetch("/projects")).json())
  node("option", $("projects"), titles[p] || p).value = p;
for (const [id, title] of Object.entries(
  await (await fetch("/providers")).json(),
))
  node("option", $("provider"), title).value = id;
await openProject();
setInterval(() => {
  if (!busy)
    refresh().catch(() => {
      $("live").textContent = "●  Нет связи";
      $("live").className = "bad";
    });
}, 1500);
