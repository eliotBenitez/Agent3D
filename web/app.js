import {
  show,
  onPick,
  mark,
  fit,
  toggle,
  getCameraPose,
  setCameraPose,
  getMorphTargets,
  setMorphInfluence,
} from "./view.js";
import { resolveSceneProfile } from "./lodge.js";
import { initFactoryLive } from "./factory-live.js";
import { initTimeline } from "./timeline.js";

const $ = (id) => document.getElementById(id);
window.__agent3dGetCameraPose = getCameraPose;
window.__agent3dLastCopiedCamera = null;
window.__agent3dLastCopiedContext = null;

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
  physics: "Физика",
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
  modifier: "Модификатор",
  shader_nodes: "Граф материала",
  blender_op: "Сетка/Физика",
  import_mesh: "Импорт 3D",
  rollback: "Откат",
  publish: "Предложение",
};

let project,
  entries = [],
  rev,
  chosen,
  comparing = false,
  busy = false,
  errors = [],
  version = 0,
  spec,
  activeProfile = { outdoor: false },
  historyEtag = null,
  redoStack = [],
  activeAbort = null,
  activeOpId = null,
  selectedSpp = null;

const current = () => entries[rev - 1];
const url = (path) => "/api/" + project + "/" + path;
const allNodes = () => ({ ...(spec?.objects || {}), ...(spec?.imports || {}) });
const getNode = (id) =>
  Object.hasOwn(spec?.imports || {}, id)
    ? spec.imports[id]
    : spec?.objects?.[id];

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
  if (bad) console.warn(`[${source}] ${msg}`);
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

let timeline;

function buttons() {
  const past = rev !== entries.length;
  $("simStart").disabled = busy || comparing;
  $("verify").disabled = busy || past;
  $("photoBtn").disabled = busy || spec?.mode !== "solid";
  $("diagLayer").disabled = busy || spec?.mode !== "solid";
  $("diagBtn").disabled = busy || spec?.mode !== "solid";
  $("copyCam").disabled = !entries.length;
  $("copyContext").disabled = !entries.length;
  $("restore").disabled = busy || !past;
  $("projects").disabled = busy;
  $("compare").disabled = busy || entries.length < 2;
  $("compare").classList.toggle("active", comparing);
  $("compare").textContent = comparing ? "Закрыть сравнение" : "◫  Сравнить";
  if ($("townRedo")) $("townRedo").disabled = busy || redoStack.length === 0;
  if ($("townUndo")) $("townUndo").disabled = busy || rev <= 1;
  if ($("townCancel")) $("townCancel").disabled = !busy;
  for (const id of ["projects", "compare", "tree", "history", "verify", "restore"])
    $(id).inert = busy;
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
      if (!busy) display(e.revision);
    };
  }
}

function infoRow(parent, label, value) {
  const row = node("div", parent, undefined, "info");
  node("label", row, label);
  node("span", row, value);
}

function fmtVec(v, digits = 3) {
  if (!Array.isArray(v)) return String(v ?? "—");
  return v.map((n) => (typeof n === "number" ? n.toFixed(digits) : String(n))).join(", ");
}

function renderMorphSection() {
  const existing = $("morphSection");
  if (existing) existing.remove();
  if (!chosen) return;
  const targets = getMorphTargets(chosen);
  if (!targets.length) return;
  const sec = node("article", $("props"));
  sec.id = "morphSection";
  sec.className = "morph-box";
  node("h3", sec, "Morph-таргеты (просмотр)");
  for (const t of targets) {
    const lbl = node("label", sec, t.name);
    const rng = document.createElement("input");
    rng.type = "range";
    rng.min = "0";
    rng.max = "1";
    rng.step = "0.01";
    rng.value = String(t.value);
    rng.oninput = () => setMorphInfluence(chosen, t.name, rng.value);
    lbl.append(rng);
  }
}

function renderDetails() {
  $("rev").textContent = rev ? "v" + rev : "";
  const panel = clear("props");
  const entry = current();
  if (!entry) return;

  const obj = chosen ? getNode(chosen) : null;
  if (obj) {
    const sec = node("article", panel);
    sec.dataset.selected = chosen;
    node("h3", sec, ctx.names[chosen] || chosen);
    infoRow(sec, "ID", chosen);
    const kind = Array.isArray(obj.shape)
      ? obj.shape[0]
      : obj.shape || (Object.hasOwn(spec?.imports || {}, chosen) ? "import" : "object");
    infoRow(sec, "Тип", kind);
    const parent = obj.parent || obj.on?.[0];
    if (parent) infoRow(sec, "Родитель", parent);
    const kids = Object.entries(allNodes())
      .filter(([, v]) => (v.parent || v.on?.[0]) === chosen)
      .map(([id]) => id);
    if (kids.length) infoRow(sec, "Дочерние", kids.join(", "));
    const mat = obj.material?.preset || obj.color;
    if (mat) infoRow(sec, "Материал", String(mat));
    if (obj.at) infoRow(sec, "Позиция", fmtVec(obj.at));
    const geo = entry.geometry?.[chosen];
    if (geo?.bounds) {
      const [lo, hi] = geo.bounds;
      const sz = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
      infoRow(sec, "Габариты, м", fmtVec(sz));
      infoRow(sec, "Мин", fmtVec(lo));
      infoRow(sec, "Макс", fmtVec(hi));
    }
    if (geo?.origin) infoRow(sec, "Опора", fmtVec(geo.origin));
  }

  const sceneSec = node("article", panel);
  node("h3", sceneSec, "Сцена и версия");
  infoRow(sceneSec, "Версия", "v" + rev + " / " + entries.length);
  infoRow(sceneSec, "Действие", actions[entry.action] || entry.action);
  if (entry.actor) infoRow(sceneSec, "Автор", entry.actor);
  infoRow(sceneSec, "Режим", spec?.mode || "legacy");
  infoRow(sceneSec, "Объектов", String(Object.keys(allNodes()).length));
  const engine = spec?.scene?.render?.engine;
  if (engine) infoRow(sceneSec, "Рендер", engine);
  const statusText = errors.length
    ? "Ошибки: " + errors.join(", ")
    : "Просмотр (только чтение)";
  infoRow(sceneSec, "Статус", statusText);

  renderMorphSection();
}

async function copyCameraPose() {
  const pose = getCameraPose();
  window.__agent3dLastCopiedCamera = pose;
  const text = JSON.stringify(pose);
  try {
    await navigator.clipboard?.writeText(text);
  } catch (_) {}
  note(`Камера скопирована: ${text}`);
}

async function copyAgentContext() {
  const geo = chosen ? current()?.geometry?.[chosen] : null;
  const payload = {
    project,
    revision: rev,
    selected: chosen
      ? {
          id: chosen,
          bounds: geo?.bounds ?? null,
          origin: geo?.origin ?? null,
        }
      : null,
    camera: getCameraPose(),
  };
  window.__agent3dLastCopiedContext = payload;
  const text = JSON.stringify(payload);
  try {
    await navigator.clipboard?.writeText(text);
  } catch (_) {}
  note(`Контекст скопирован (${chosen || project})`);
}

async function triggerDiagnosticRender(layer) {
  if (busy || spec?.mode !== "solid") return;
  busy = true;
  buttons();
  note(`Рендер слоя ${layer}…`);
  try {
    const res = await request("edit", {
      action: "render_diagnostics",
      expected: entries.length,
      data: {
        layer,
        size: "480x270",
        spp: 4,
        camera: getCameraPose(),
      },
    });
    if (res.cancelled) {
      note("Операция отменена");
      return;
    }
    $("full").src = res.url;
    $("downloadLight").href = res.url;
    $("downloadLight").download = `${project}-v${rev}-${res.layer}.png`;
    $("downloadLight").hidden = false;
    $("light").showModal();
    note(`Слой ${res.layer} готов`);
  } catch (e) {
    note(e.message, true);
    log("Ошибка", e.message, true);
  } finally {
    busy = false;
    buttons();
  }
}

async function triggerPhotoRender(spp = 24, useViewportCam = true, backend = "") {
  if (busy || spec?.mode !== "solid") return;
  busy = true;
  buttons();
  const native = backend || ["agent3d", "agent3d_gpu"].includes(spec?.scene?.render?.engine);
  const size = native ? "1920x1200" : "800x600";
  note(`${native ? "Agent3D" : "Фоторендер"} · ${size} · ${spp} spp…`);
  try {
    const res = await request("edit", {
      action: "render_photo",
      expected: rev,
      data: {
        size,
        spp,
        backend: backend || undefined,
        camera: useViewportCam ? getCameraPose() : undefined,
      },
    });
    $("full").src = res.url;
    $("downloadLight").href = res.url;
    $("downloadLight").download = res.filename;
    $("downloadLight").hidden = false;
    $("light").showModal();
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
  const ticket = ++version;
  const nums = pair();
  clear("labels");
  $("strip").hidden = true;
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
        if (project === "material_lab") {
          const link = node("a", bar, "CPU и Vulkan");
          link.href = "/renders/material_lab/index.html";
          link.target = "_blank";
          link.rel = "noopener";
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
      // Named cameras, weather, quality, validation, undo/redo & diagnostic layers bar
      if (spec?.scene?.cameras || spec?.scene?.weather) {
        const cams = spec.scene.cameras || {};
        const camSel = node("select", bar);
        camSel.id = "townCamera";
        camSel.setAttribute("aria-label", "Камера сцены");
        for (const cname of Object.keys(cams)) {
          const opt = node("option", camSel, cname);
          opt.value = cname;
        }
        camSel.onchange = () => {
          const c = cams[camSel.value];
          if (c?.at && c?.look) {
            setCameraPose(c);
            note(`Камера: ${camSel.value} (${c.at.join(", ")})`);
          }
        };
        if (spec.scene.weather) {
          let weatherSeq = 0;
          const wSel = node("select", bar);
          wSel.id = "townWeather";
          wSel.setAttribute("aria-label", "Погода");
          for (const [val, lbl] of [["rainy_dusk", "Дождливые сумерки"], ["dry_day", "Сухой день"], ["night", "Ночь"]]) {
            const opt = node("option", wSel, lbl);
            opt.value = val;
          }
          wSel.value = spec.scene.weather.preset || "rainy_dusk";
          const applyWeather = async (patch) => {
            const mySeq = ++weatherSeq;
            busy = true;
            redoStack = [];
            buttons();
            note(`Применяю погоду: ${patch.preset}…`);
            try {
              const res = await request("edit", { action: "set_weather", expected: entries.length, data: patch });
              if (mySeq !== weatherSeq) return;
              await refresh(true);
              if (mySeq !== weatherSeq) return;
              note(`Погода применена: ${res?.weather?.preset || patch.preset}`);
            } catch (err) {
              if (mySeq !== weatherSeq) return;
              note(err.message, true);
              log("Погода", err.message, true);
            } finally {
              if (mySeq === weatherSeq) {
                busy = false;
                buttons();
              }
            }
          };
          wSel.onchange = () => {
            if (busy) return;
            applyWeather({ preset: wSel.value });
          };
          const windLbl = node("label", bar, "Ветер");
          windLbl.style.cssText = "display:inline-flex;align-items:center;gap:4px;font-size:11px";
          const windRng = document.createElement("input");
          windRng.id = "townWind";
          windRng.type = "range";
          windRng.min = "0";
          windRng.max = "2";
          windRng.step = "0.05";
          windRng.value = String(spec.scene.weather.wind_strength ?? 0.55);
          windRng.setAttribute("aria-label", "Сила ветра");
          windRng.style.width = "64px";
          windRng.onchange = () => {
            if (busy) return;
            applyWeather({ preset: wSel.value, wind_strength: Number(windRng.value) });
          };
          windLbl.append(windRng);
        }
        const qSel = node("select", bar);
        qSel.id = "townQuality";
        qSel.setAttribute("aria-label", "Качество");
        for (const [val, lbl] of [["4", "Превью (4 spp)"], ["8", "Финал (8 spp)"], ["16", "Высокое (16 spp)"]]) {
          const opt = node("option", qSel, lbl);
          opt.value = val;
        }
        qSel.value = String(selectedSpp ?? spec.scene?.render?.spp ?? 8);
        qSel.onchange = () => {
          selectedSpp = Number(qSel.value);
          note(`Профиль качества фоторендера: ${selectedSpp} spp`);
        };
        const vBtn = node("button", bar, "✓ Диагностика");
        vBtn.id = "townValidate";
        vBtn.onclick = async () => {
          try {
            const rep = await request("edit", { action: "validate_scene", expected: entries.length, data: {} });
            const msg = `Валидация: ${rep.ok ? "OK" : "ISSUES"} · ошибок=${rep.severities?.error ?? 0} · предупреждений=${rep.severities?.warning ?? 0} · светов=${rep.active_analytic_lights ?? 0}`;
            note(msg, !rep.ok);
          } catch (err) {
            note(err.message, true);
          }
        };
        const uBtn = node("button", bar, "↶ Отмена");
        uBtn.id = "townUndo";
        uBtn.disabled = rev <= 1;
        uBtn.onclick = async () => {
          if (rev <= 1 || busy) return;
          busy = true;
          buttons();
          try {
            const curRev = rev;
            const targetRev = rev - 1;
            await request("edit", { action: "restore", expected: entries.length, data: targetRev });
            redoStack.push(curRev);
            await refresh(true);
            note(`Откат к версии ${targetRev}`);
          } catch (err) {
            note(err.message, true);
          } finally {
            busy = false;
            buttons();
          }
        };
        const rBtn = node("button", bar, "↷ Повтор");
        rBtn.id = "townRedo";
        rBtn.disabled = redoStack.length === 0 || busy;
        rBtn.onclick = async () => {
          if (!redoStack.length || busy) return;
          busy = true;
          buttons();
          try {
            const targetRev = redoStack.pop();
            await request("edit", { action: "restore", expected: entries.length, data: targetRev });
            await refresh(true);
            note(`Повтор версии ${targetRev}`);
          } catch (err) {
            note(err.message, true);
          } finally {
            busy = false;
            buttons();
          }
        };
        const diagSel = node("select", bar);
        diagSel.id = "townDiagLayer";
        diagSel.setAttribute("aria-label", "Диагностический слой");
        for (const [val, lbl] of [
          ["albedo", "Albedo"],
          ["normal", "Normal"],
          ["depth", "Depth"],
          ["primitive", "Object ID"],
          ["variance", "Variance"],
          ["lod", "LOD"],
          ["motion", "Motion"],
          ["spp", "SPP"],
          ["history_confidence", "History Confidence"],
          ["beauty", "Beauty"],
        ]) {
          const opt = node("option", diagSel, lbl);
          opt.value = val;
        }
        const diagBtn = node("button", bar, "Слой");
        diagBtn.id = "townDiagRender";
        diagBtn.onclick = async () => {
          if (busy) return;
          busy = true;
          activeAbort = new AbortController();
          activeOpId = "diag_" + Date.now();
          buttons();
          note(`Рендер слоя ${diagSel.value}…`);
          try {
            const rep = await request(
              "edit",
              {
                action: "render_diagnostics",
                expected: entries.length,
                data: { layer: diagSel.value, size: "480x270", spp: 4, op_id: activeOpId },
              },
              { signal: activeAbort.signal },
            );
            if (rep.cancelled) {
              note("Операция отменена");
              return;
            }
            let prev = $("diagPreview");
            if (!prev) {
              prev = document.createElement("div");
              prev.id = "diagPreview";
              prev.style.cssText = "position:fixed;right:16px;bottom:16px;z-index:99;background:#111;border:1px solid #444;border-radius:6px;padding:6px;box-shadow:0 8px 24px rgba(0,0,0,0.5)";
              const hdr = node("div", prev, "");
              hdr.style.cssText = "display:flex;justify-content:space-between;align-items:center;font-size:11px;margin-bottom:4px;gap:8px";
              const title = node("span", hdr, "");
              title.id = "diagPreviewTitle";
              const closeBtn = node("button", hdr, "✕");
              closeBtn.onclick = () => prev.remove();
              const img = document.createElement("img");
              img.id = "diagPreviewImg";
              img.style.cssText = "display:block;max-width:320px;max-height:180px;border-radius:3px";
              prev.append(img);
              document.body.append(prev);
            }
            $("diagPreviewTitle").textContent = `Слой: ${rep.layer}`;
            $("diagPreviewImg").src = rep.url;
            note(`Слой ${rep.layer} готов`);
          } catch (err) {
            if (err.name === "AbortError") note("Операция отменена");
            else note(err.message, true);
          } finally {
            activeAbort = null;
            activeOpId = null;
            busy = false;
            buttons();
          }
        };
        const cBtn = node("button", bar, "✕ Стоп");
        cBtn.id = "townCancel";
        cBtn.disabled = !busy;
        cBtn.onclick = async () => {
          const oid = activeOpId;
          if (activeAbort) activeAbort.abort();
          try {
            await request("edit", { action: "cancel_op", expected: entries.length, data: { op_id: oid } });
          } catch (_) {}
          activeAbort = null;
          activeOpId = null;
          busy = false;
          buttons();
          note("Операция отменена");
        };
        const nLights = (spec.scene?.lights || []).filter((l) => (l.power ?? 0) > 0).length;
        if (nLights > 0) {
          const badge = node("span", bar, nLights > 8 ? `WebGL: превью (8/${nLights} светов; Vulkan: ${nLights})` : `Светов: ${nLights}`);
          badge.id = "webglLightBudget";
          badge.style.fontSize = "11px";
          badge.style.opacity = "0.85";
        }
        bar.hidden = false;
      }
      renderTree();
    }
    timeline.syncTimeline();
    renderMorphSection();
    if (ticket === version) $("loading").textContent = "";
  } catch (e) {
    if (ticket === version) $("loading").textContent = "Не удалось открыть GLB";
    note(e.message, true);
    log("Ошибка", e.message, true);
  }
}

async function display(n, reset = true) {
  rev = n;
  errors = [];
  spec = structuredClone(current().spec);
  const allKeys = Object.keys(allNodes());
  if (!allKeys.includes(chosen))
    chosen = allKeys.find((k) => spec.shader_nodes?.[k] && spec.modifiers?.[k]) ??
      (spec.objects?.shade ? "shade" : allKeys[0]);
  renderHistory();
  renderTree();
  renderDetails();
  buttons();
  $("download").href = url(n + ".glb");
  $("download").download = project + "-v" + n + ".glb";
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
  $("live").textContent = "●  На связи";
  $("live").className = "";
  if (!force && entries.length >= list.length) return;
  const wasHead = rev === entries.length;
  entries = list;
  if (force || wasHead) await display(entries.length, reset);
  else {
    renderHistory();
    buttons();
    renderTree();
    if (comparing) await render(true);
  }
}

async function edit(action, data) {
  if (busy) return;
  busy = true;
  buttons();
  renderHistory();
  note("Выполняется проверка…");
  const cmd = { action, data, expected: entries.length };
  try {
    await request("edit", cmd);
    if (action === "verify") {
      note("Проверка пройдена");
      errors = [];
      renderTree();
      renderDetails();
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
    renderDetails();
    note(msg, true);
    log("Ошибка", msg, true);
  } finally {
    busy = false;
    buttons();
    renderHistory();
  }
}

function choose(k) {
  if (busy) return;
  if (!Object.hasOwn(allNodes(), k)) return;
  chosen = k;
  renderTree();
  renderDetails();
}
onPick(choose);

async function openProject() {
  project = $("projects").value;
  chosen = null;
  entries = [];
  historyEtag = null;
  comparing = false;
  selectedSpp = null;
  redoStack = [];
  await refresh(true, true);
}

$("verify").onclick = () => edit("verify");
$("restore").onclick = () => edit("restore", rev);
$("copyCam").onclick = copyCameraPose;
$("copyContext").onclick = copyAgentContext;
$("diagBtn").onclick = () => triggerDiagnosticRender($("diagLayer").value);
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
$("photoBtn").onclick = () => {
  const renderCfg = current()?.spec?.scene?.render;
  const spp = selectedSpp ?? (["agent3d", "agent3d_gpu"].includes(renderCfg?.engine) ? renderCfg.spp ?? 32 : 24);
  triggerPhotoRender(spp, true);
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
  getChosen: () => chosen,
  getRev: () => rev,
  getCurrent: current,
  isBusy: () => busy,
  setBusy: (v) => (busy = v),
  setComparing: (v) => (comparing = v),
  setErrors: (v) => (errors = v),
  renderTree,
  renderHistory,
  refresh,
  edit,
  triggerPhotoRender,
  syncTimeline: () => timeline.syncTimeline(),
  cycleTitles: {},
};

timeline = initTimeline(ctx);
initFactoryLive(ctx);
ctx.cycleTitles = timeline.cycleTitles;

$("projects").onchange = openProject;
for (const p of await (await fetch("/projects")).json())
  node("option", $("projects"), titles[p] || p).value = p;
await openProject();
setInterval(() => {
  if (!busy)
    refresh().catch(() => {
      $("live").textContent = "●  Нет связи";
      $("live").className = "bad";
    });
}, 1500);
