import { show } from "./view.js";

const viewTitles = {
  iso: "Общий",
  top: "Верх",
  front: "Фронт",
  side: "Справа",
};

export function initVision(ctx) {
  const { $, node, clear, note, log, request, buttons } = ctx;
  let references = {};

  function hasRefs() {
    return Object.keys(references).length > 0;
  }

  function updateRefUI() {
    const count = Object.keys(references).length;
    const front = references.front || "";
    $("thumb").hidden = !front;
    $("thumb").src = front ? "data:image/png;base64," + front : "";
    for (const v of ["front", "side", "top", "iso"]) {
      const img = $("thumb-" + v);
      if (!img) continue;
      const val = references[v] || "";
      img.hidden = !val;
      img.src = val ? "data:image/png;base64," + val : "";
    }
    const countLabel =
      count === 0 ? "Референсы" : count === 1 ? "● 1 вид" : `● ${count} вида`;
    $("settings").textContent = `${countLabel} · ${$("limit").value}×`;
    buttons();
  }

  function setViewRef(view, data) {
    if (data) references[view] = data;
    else delete references[view];
    updateRefUI();
    if (data && $("provider").value === "local")
      $("provider").value = "silhouette";
  }

  function clearAllRefs() {
    references = {};
    updateRefUI();
    if ($("provider").value === "silhouette") $("provider").value = "local";
  }

  function addView(title, src, isDiff = false) {
    const b = node("button", $("strip"), undefined, isDiff ? "diff-tag" : "");
    const img = node("img", b);
    img.src = src;
    img.alt = title;
    node("div", b, title);
    b.onclick = () => {
      $("downloadLight").hidden = true;
      $("full").src = src;
      $("light").showModal();
    };
  }

  async function loadRef(blob, view = "front") {
    if (!blob || blob.size > 4000000)
      return alert("Выберите изображение до 4 МБ");
    const r = new FileReader();
    r.onload = () => setViewRef(view, r.result.split(",")[1]);
    r.readAsDataURL(blob);
  }

  $("provider").onchange = () =>
    note(
      $("provider").value === "local"
        ? "Офлайн · шаблоны без языковой модели"
        : $("provider").value === "silhouette"
          ? "Офлайн · построение по контуру изображения"
          : "Провайдер получит запрос, описание сцены и выбранные изображения",
    );

  $("prompt").onkeydown = (e) => {
    if (e.key === "Enter" && !e.isComposing) $("send").click();
  };

  $("send").onclick = async () => {
    const text = $("prompt").value.trim(),
      provider = $("provider").value,
      rev = ctx.getRev();
    const hasRef = hasRefs();
    if (!text && provider !== "silhouette") return $("prompt").focus();
    if (provider === "silhouette" && !hasRef) {
      $("config").showModal();
      return;
    }
    if (provider === "local" && hasRef)
      return note("Для изображения выберите реконструкцию или модель", true);
    const opts = {
      provider,
      text,
      selected: ctx.getChosen(),
      limit: +$("limit").value,
      height: +$("height").value,
      cost: +$("price").value,
      budget: +$("budget").value,
      reference: references.front || "",
      references,
      region: ctx.getActiveRegion(),
    };
    if (!Number.isInteger(opts.limit) || opts.limit < 1 || opts.limit > 5)
      return note("Лимит от 1 до 5", true);
    if (
      provider === "silhouette" &&
      !confirm(
        Object.keys(references).length >= 2
          ? "Построить новую сложную 3D-модель по нескольким видам? До принятия текущая версия сохранится."
          : "Собрать новую сцену по силуэту? До принятия варианта текущая версия сохранится.",
      )
    )
      return;
    if (
      !["local", "silhouette"].includes(provider) &&
      !confirm(
        `Передать запрос, JSON сцены, контекст предыдущей правки, выбранные референсы (${Object.keys(references).length}) и рендеры провайдеру ${provider}? До ${opts.limit} вызовов. Возможны расходы.`,
      )
    )
      return;
    ctx.setBusy(true);
    buttons();
    log("Вы", text || "По силуэту");
    clear("strip");
    note("Планирование и проверка модели…");
    try {
      let proposal;
      if (provider === "local") {
        proposal = await request("edit", {
          action: "plan",
          expected: rev,
          data: opts,
        });
      } else {
        const job = await request("edit", {
          action: "start",
          expected: rev,
          data: opts,
        });
        let seen = 0;
        $("stop").hidden = false;
        $("stop").disabled = false;
        $("stop").onclick = async () => {
          $("stop").disabled = true;
          try {
            await request("edit", {
              action: "stop",
              expected: rev,
              data: job.id,
            });
          } catch (e) {
            note(e.message, true);
          }
        };
        while (true) {
          const state = await request("edit", {
            action: "progress",
            expected: rev,
            data: job.id,
          });
          for (const line of state.events.slice(seen)) {
            log("Цикл", line);
            note(line);
          }
          seen = state.events.length;
          if (state.status === "cancelled") {
            note("Задача остановлена");
            log("Студия", "Остановлено");
            return;
          }
          if (state.status === "error") throw Error(state.events.at(-1));
          if (state.status === "ready") {
            proposal = state.result;
            if (proposal.estimate)
              log(
                "Оценка",
                "$" + proposal.estimate + " · " + proposal.attempts + " выз.",
              );
            break;
          }
          await new Promise((resolve) => setTimeout(resolve, 450));
        }
        for (const [vk, b64] of Object.entries(references))
          addView("Эт. " + (viewTitles[vk] || vk), "data:image/png;base64," + b64);
        const viewKeys = proposal.views || ["iso", "top", "front", "side"];
        viewKeys.forEach((vk, i) =>
          addView(
            viewTitles[vk] || vk,
            "/view/" + proposal.token + "/" + i + ".png",
          ),
        );
        for (const dk of proposal.diff_views || []) {
          const vk = dk.replace(/^diff_/, "");
          addView(
            "Δ " + (viewTitles[vk] || vk),
            "/view/" + proposal.token + "/" + dk + ".png",
            true,
          );
        }
        if (proposal.diff?.issues?.length) {
          for (const issue of proposal.diff.issues.slice(0, 4))
            log("Расхождение", issue.summary, true);
        }
        $("strip").hidden = false;
      }
      ctx.setProposal(proposal);
      const msg =
        proposal.summary +
        " · " +
        proposal.changed.length +
        " изм." +
        (proposal.removed.length
          ? " · Удаление: " + proposal.removed.join(", ")
          : "");
      $("summary").textContent = msg;
      ctx.setComparing(false);
      log("Проверено", msg);
      clear("labels");
      for (const t of ["Исходная сцена", "Предложение"])
        node("span", $("labels"), t);
      await show([ctx.url(rev + ".glb"), "/draft/" + proposal.token + ".glb"], true);
      ctx.syncTimeline();
      note("Сцена не изменена. Выберите действие.");
    } catch (e) {
      note(e.message, true);
      log("Ошибка", e.message, true);
    } finally {
      $("stop").hidden = true;
      ctx.setBusy(false);
      buttons();
    }
  };

  for (const action of ["accept", "reject"]) {
    $(action).onclick = async () => {
      const proposal = ctx.getProposal();
      if (!proposal) return;
      ctx.setBusy(true);
      buttons();
      try {
        await request("edit", {
          action,
          data: proposal.token,
          expected: ctx.getRev(),
        });
        ctx.setProposal(null);
        $("prompt").value = "";
        await ctx.refresh(true, true);
        log(
          "Студия",
          action === "accept" ? "Изменения приняты" : "Предложение отклонено",
        );
      } catch (e) {
        if (action === "reject") {
          ctx.setProposal(null);
          await ctx.refresh(true, true);
        }
        note(e.message, true);
      } finally {
        ctx.setBusy(false);
        ctx.renderHistory();
        buttons();
      }
    };
  }

  $("settings").onclick = () => $("config").showModal();
  $("limit").onchange = updateRefUI;
  $("sample").onclick = async () =>
    loadRef(await (await fetch("/reference.png")).blob(), "front");
  $("sampleMulti").onclick = async () => {
    for (const v of ["front", "side", "top"]) {
      const blob = await (await fetch(`/samples/bracket_${v}.png`)).blob();
      const b64 = await new Promise((res) => {
        const r = new FileReader();
        r.onload = () => res(r.result.split(",")[1]);
        r.readAsDataURL(blob);
      });
      references[v] = b64;
    }
    $("height").value = "0.18";
    if ($("provider").value === "local") $("provider").value = "silhouette";
    updateRefUI();
    note("Загружены 3 вида кронштейна (0,18 м)");
  };
  $("upload").onchange = () => loadRef($("upload").files[0], "front");
  for (const v of ["front", "side", "top", "iso"]) {
    $("upload-" + v).onchange = () => loadRef($("upload-" + v).files[0], v);
  }
  for (const btn of document.querySelectorAll(".refclear")) {
    btn.onclick = () => setViewRef(btn.dataset.view, "");
  }
  $("clearref").onclick = () => {
    setViewRef("front", "");
    if (!hasRefs() && $("provider").value === "silhouette")
      $("provider").value = "local";
    $("upload").value = "";
  };
  $("clearAllRefs").onclick = () => {
    clearAllRefs();
    $("upload").value = "";
    for (const v of ["front", "side", "top", "iso"]) $("upload-" + v).value = "";
  };
  $("diffBtn").onclick = async () => {
    if (!hasRefs() || ctx.isBusy()) return;
    ctx.setBusy(true);
    buttons();
    note("Сверка текущей модели с референсами…");
    try {
      const res = await request("edit", {
        action: "diff",
        expected: ctx.getRev(),
        data: { references },
      });
      clear("strip");
      for (const [vk, b64] of Object.entries(references))
        addView("Эт. " + (viewTitles[vk] || vk), "data:image/png;base64," + b64);
      for (const dk of res.diff_views || []) {
        const vk = dk.replace(/^diff_/, "");
        addView(
          "Δ " + (viewTitles[vk] || vk),
          "/view/" + res.token + "/" + dk + ".png",
          true,
        );
      }
      $("strip").hidden = false;
      log("Сверка", res.summary, res.issues.length > 0);
      for (const issue of res.issues.slice(0, 5))
        log("Расхождение", issue.summary, true);
      ctx.setErrors(res.affected_objects || []);
      ctx.renderTree();
      note(res.summary, res.overall_iou < 0.88);
    } catch (e) {
      note(e.message, true);
      log("Ошибка", e.message, true);
    } finally {
      ctx.setBusy(false);
      buttons();
    }
  };
  $("done").onclick = $("close").onclick = () => $("config").close();

  return { hasRefs, clearAllRefs };
}
