import * as T from "three";
import { getAnimInfo, getViewport, seekAnim, setPlaying } from "./view.js";

// Bob bakes the first pose into the vertices. Replace each recorded rigid-body
// displacement while keeping the local arm swing and blinking from the mixer.
function liveFactoryView({ parts, poses, mechanisms }) {
  const { scene, camera, mixers, draw } = getViewport();
  const anchors = {
    robot: "bot_shell", foot0: "bot_sole_0", foot1: "bot_sole_1",
    head: "bot_head", antenna: "bot_socket",
  };
  const model = scene.userData.model;
  const nodes = Object.entries(parts).map(([id, body]) => ({
    mesh: model.getObjectByName("p_" + id), body,
  }));
  const groups = Object.entries(anchors).map(([body, name]) => {
    const [x, y, z] = poses[body][0];
    return {
      body, anchor: model.getObjectByName("p_" + name),
      origin: new T.Matrix4().makeTranslation(-x, -z, y),
      delta: new T.Matrix4(),
    };
  });
  function pose(matrix, [[x, y, z], [w, a, b, c]]) {
    return matrix.makeRotationFromQuaternion(q.set(a, c, -b, w)).setPosition(x, z, -y);
  }
  const q = new T.Quaternion(), inverse = new T.Matrix4();
  const drives = new Map();
  const moving = Object.entries(mechanisms).map(([id, body]) => {
    if (!drives.has(body)) {
      drives.set(body, {
        initial: pose(new T.Matrix4(), poses[body]).invert(),
        delta: new T.Matrix4(),
      });
    }
    return { mesh: model.getObjectByName("p_" + id), body };
  });
  // Roller and wheel spin follows actual travel, including reversals and stalls.
  for (const mesh of model.children) {
    if (/^p_line_(roller|drive)_/.test(mesh.name)) moving.push({ mesh, body: "roller" });
  }
  const rotors = moving.filter(({ mesh, body }) =>
    body === "roller" || mesh?.name.startsWith("p_shuttle_spoke_"));
  for (const item of rotors) {
    const { geometry } = item.mesh;
    if (!geometry.boundingBox) geometry.computeBoundingBox();
    item.center = geometry.boundingBox.getCenter(new T.Vector3());
  }
  const all = [...nodes, ...moving];
  if (all.some(({ mesh }) => !mesh) || groups.some(({ anchor }) => !anchor))
    throw Error("Не найдены детали физической модели фабрики");
  const deltas = Object.fromEntries(groups.map((g) => [g.body, g.delta]));
  const stop = new T.Mesh(
    new T.BoxGeometry(2, 2, 2),
    new T.MeshStandardMaterial({ color: 0xff412e, emissive: 0x7d1409 }),
  );
  stop.visible = false;
  scene.add(stop);
  const savedZoom = camera.zoom;
  camera.zoom *= 1.4;
  camera.updateProjectionMatrix();
  for (const { mesh } of all) mesh.matrixAutoUpdate = false;
  return {
    apply(t, state, obstacle) {
      for (const { mixer } of mixers) mixer.setTime(t);
      for (const { mesh } of nodes) mesh.updateMatrix();
      for (const { body, anchor, origin, delta } of groups) {
        pose(delta, state[body]).multiply(origin)
          .multiply(inverse.copy(anchor.matrix).invert());
      }
      for (const { mesh, body } of nodes) mesh.matrix.premultiply(deltas[body]);
      for (const [body, { delta, initial }] of drives)
        pose(delta, state[body]).multiply(initial);
      for (const { mesh, body, center } of moving) {
        if (center) {
          const roller = body === "roller";
          const dx = drives.get(roller ? "pallet" : "shuttle").delta.elements[12];
          const { x, y, z } = center;
          mesh.matrix.makeRotationZ(-dx / (roller ? 0.095 : 0.247))
            .setPosition(x + (roller ? 0 : dx), y, z)
            .multiply(inverse.makeTranslation(-x, -y, -z));
        } else mesh.matrix.copy(drives.get(body).delta);
        mesh.matrixWorldNeedsUpdate = true;
      }
      stop.visible = Boolean(obstacle);
      if (obstacle) {
        const [[x, y, z], [a, b, c]] = obstacle;
        stop.position.set(x, z, -y);
        stop.scale.set(a, c, b);
      }
      draw();
    },
    dispose() {
      camera.zoom = savedZoom;
      camera.updateProjectionMatrix();
      stop.removeFromParent();
      stop.geometry.dispose();
      stop.material.dispose();
      for (const { mesh } of all) mesh.matrixAutoUpdate = true;
    },
  };
}

const presets = {
  standard: [1.5, 1.2, 9.81, 0],
  loose: [0.005, 1.2, 9.81, 0],
  slip: [1.5, 0.1, 9.81, 0],
  moon: [1.5, 1.2, 1.62, 0],
};

export function initFactoryLive(ctx) {
  const { $, node, request, buttons } = ctx;
  ctx.onTimelineSync = (info) => {
    $("simStart").hidden = info.activeClip !== "contacts" ||
      !ctx.getCurrent()?.spec.objects?.line_pallet || Boolean(ctx.getProposal());
  };
  let session = null;
  const inputs = [
    ["grip", "Трение захвата", 2, 0.005],
    ["traction", "Трение подошв", 2, 0.01],
    ["gravity", "Гравитация", 25, 0.01],
    ["drag", "Сопротивление приводов", 100, 1],
  ].map(([id, title, max, step]) => {
    const label = node("label", $("simInputs"), title, "simLine");
    label.htmlFor = id;
    const value = node("output", label);
    const input = node("input", $("simInputs"));
    Object.assign(input, { id, type: "range", min: 0, max, step });
    const update = () => {
      value.textContent = input.value + (id === "gravity" ? " м/с²" : id === "drag" ? " %" : "");
    };
    input.oninput = () => {
      $("scenario").value = "custom";
      update();
    };
    return { input, update };
  });
  const meters = [
    ["Захват · левая губка", "ear0+left", 300],
    ["Пресс", "head+press", 250],
    ["Антенна", "head+socket", 70],
    ["Левая стопа", "sole0", 140],
    ["Правая стопа", "sole1", 140],
  ].map(([label, key, max]) => {
    const line = node("div", $("simForces"), label, "simLine");
    const text = node("span", line);
    const bar = node("progress", $("simForces"));
    bar.setAttribute("aria-label", label);
    bar.max = max;
    return (forces) => {
      const n = Math.max(0, ...Object.entries(forces)
        .filter(([pair]) => pair.split("+").includes(key) || pair === key)
        .map(([, force]) => force));
      text.textContent = n.toFixed(1);
      bar.value = n;
    };
  });
  const driveTitles = {
    pallet: "Конвейер", loader: "Левая рука", press: "Пресс",
    installer: "Правая рука", lift: "Подъёмник", shuttle: "Тележка",
  };
  const errorLabel = ({ hinge, error }) => hinge
    ? (Math.abs(error) * 180 / Math.PI).toFixed(1) + "°"
    : (Math.abs(error) * 1000).toFixed(1) + " мм";
  const drives = Object.entries(driveTitles).map(([key, title]) => {
    const line = node("div", $("simDrives"), title, "simLine");
    const bar = node("progress", line);
    bar.setAttribute("aria-label", title);
    const value = node("span", line);
    return (states) => {
      const item = states[key];
      bar.value = item.load;
      value.textContent = Math.round(item.load * 100) + " %";
      line.classList.toggle("bad", item.load >= 0.98);
      line.title = Math.abs(item.effort).toFixed(1) + (item.hinge ? " Н·м" : " Н") +
        " · Отклонение " + errorLabel(item);
    };
  });

  const events = [
    ["Магнит", "magnet"], ["Фиксация головы", "neck_lock"], ["Установка антенны", "socket_lock"],
  ].map(([label, key]) => {
    const value = node("span", node("div", $("simEvents"), label, "simLine"));
    return (times) => {
      value.textContent = key in times ? times[key].toFixed(2) + " с" : "—";
    };
  });

  function command(s, op, data = {}, fetchOpts = {}) {
    return request("edit", {
      action: "factory_live", expected: s.rev, data: { op, token: s.token, ...data },
    }, fetchOpts);
  }

  function controls(s) {
    $("simPlay").textContent = s.done ? "Повторить" : s.playing ? "Пауза" : "Пуск";
    $("simStep").disabled = s.playing || s.pending || s.done;
    $("simPush").disabled = s.done;
    let status = s.playing ? "Симуляция" : "Пауза";
    let message = s.playing ? "Расчёт в реальном времени" : "Можно перейти на один кадр вперёд.";
    if (s.stall) {
      status = "Заклинивание";
      const unit = s.stall.hinge ? " Н·м" : " Н";
      message = driveTitles[s.stall.drive] + " · " + s.stall.effort.toFixed(0) + unit +
        ". Отклонение " + errorLabel(s.stall) + ". Линия остановлена.";
    } else if (s.fell) {
      status = "Падение";
      message = "Обнаружен контакт с полом.";
    } else if (s.lostGrip) {
      status = "Потеря захвата";
      message = "Губки не удерживают голову.";
    } else if (s.missed) {
      status = "Сбой сборки";
      message = "Деталь не закреплена. Проверьте трение.";
    } else if (s.done) {
      status = s.passed ? "Цикл завершён" : "Сбой сборки";
      message = s.passed ? "Робот доставлен на тележке." : "Цикл не прошёл проверку.";
    }
    if ($("simState").textContent !== status) $("simState").textContent = status;
    if ($("simStatus").textContent !== message) $("simStatus").textContent = message;
    $("simState").classList.toggle("bad", s.fell || s.lostGrip || s.missed || (s.done && !s.passed));
  }

  function display(s, frame) {
    const t = frame.step / s.hz;
    s.view.apply(t, frame.poses, frame.obstacle);
    s.stall = frame.stall;
    s.done = Boolean(frame.stall) || frame.step === s.total;
    s.passed = frame.passed;
    if (s.done) {
      s.playing = false;
      s.budget = 0;
    }
    s.fell = frame.fell;
    s.lostGrip = t > 1.2 && t < 4.3 &&
      !frame.forces["ear0+left"] && !frame.forces["ear1+right"];
    s.missed = (t > 9 && !("neck_lock" in frame.events)) ||
      (t > 12.5 && !("socket_lock" in frame.events));
    $("simProgress").value = frame.step;
    $("simTime").textContent = t.toFixed(2) + " / " + (s.total / s.hz).toFixed(2) + " с";
    $("simDepth").textContent = frame.penetration.toFixed(2) + " мм";
    $("simDepth").classList.toggle("bad", frame.penetration >= 2);
    for (const update of drives) update(frame.drives);
    for (const update of meters) update(frame.forces);
    for (const update of events) update(frame.events);
    controls(s);
  }

  // At most one request in flight. Accumulate fractional steps across frames;
  // discard time spent in a background tab rather than skipping the experiment.
  function tick(s, now) {
    if (session !== s) return;
    s.raf = requestAnimationFrame((next) => tick(s, next));
    const elapsed = Math.max(0, Math.min(0.08, (now - s.last) / 1000));
    s.last = now;
    if (s.playing) s.budget = Math.min(96, s.budget + elapsed * s.hz * $("simSpeed").value);
    if (!s.pending && (s.reset || s.budget >= 1)) advance(s);
  }

  async function advance(s) {
    const steps = Math.floor(s.budget);
    const op = s.reset ? "reset" : "advance";
    const impulse = s.impulse || 0;
    if (!s.reset) s.impulse = 0;
    s.reset = false;
    s.budget -= steps;
    s.pending = true;
    try {
      const frame = await command(s, op, {
        steps, impulse, obstacle: $("obstacle").value || null,
        ...Object.fromEntries(inputs.map(({ input }) => [input.id, input.valueAsNumber])),
      });
      s.pending = false;
      if (s === session && !s.reset) display(s, frame);
    } catch (e) {
      if (s === session) exit(e.message);
    }
  }

  function restart() {
    session.stall = null;
    session.reset = true;
    session.impulse = 0;
    session.playing = true;
    session.done = false;
    session.budget = 0;
    controls(session);
  }

  function exit(error, { keepalive = false } = {}) {
    const s = session;
    session = null;
    cancelAnimationFrame(s.raf);
    if (s.token) command(s, "stop", {}, keepalive ? { keepalive: true } : {}).catch(() => {});
    s.view?.dispose();
    document.body.classList.remove("simulating");
    ctx.setBusy(false);
    buttons();
    seekAnim(s.saved.time);
    setPlaying(s.saved.playing);
    ctx.syncTimeline();
    ctx.note(error || "Воспроизведение клипа", Boolean(error));
  }

  $("simStart").onclick = async () => {
    if (session || ctx.isBusy()) return;
    const s = { rev: ctx.getRev(), saved: getAnimInfo(), budget: 0, playing: true };
    session = s;
    ctx.setBusy(true);
    buttons();
    setPlaying(false);
    ctx.note("Запуск MuJoCo…");
    try {
      const initial = await command(s, "start");
      s.token = initial.token;
      s.hz = initial.hz;
      s.total = initial.total;
      s.view = liveFactoryView(initial);
      document.body.classList.add("simulating");
      $("simHz").textContent = s.hz + " Гц";
      $("simProgress").max = s.total;
      $("obstacle").value = "";
      display(s, initial);
      s.last = performance.now();
      tick(s, s.last);
    } catch (e) {
      exit(e.message);
    }
  };

  $("simPlay").onclick = () => {
    if (session.done) return restart();
    session.playing = !session.playing;
    session.budget = 0;
    controls(session);
  };
  $("simStep").onclick = () => {
    session.budget = session.hz / 24;
    $("simStep").disabled = true;
  };
  $("simPush").onclick = () => {
    if (!$("simImpulse").reportValidity()) return;
    session.impulse = $("simImpulse").valueAsNumber;
    if (!session.playing) session.budget = session.hz / 24;
  };
  $("simReset").onclick = restart;
  $("simExit").onclick = () => exit();
  $("obstacle").onchange = restart;
  $("scenario").onchange = () => {
    $("obstacle").value = "";
    inputs.forEach(({ input, update }, i) => {
      input.value = presets[$("scenario").value][i];
      update();
    });
    if (session) restart();
  };
  $("scenario").onchange();
  window.addEventListener("pagehide", () => {
    if (session?.token) exit(undefined, { keepalive: true });
  });
}
