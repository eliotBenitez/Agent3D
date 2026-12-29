// Recipe drafts are local until an explicit apply. Stack actions are single revision edits.
export function renderRecipes(ctx, section, id, draft) {
  const { node, edit, note } = ctx;
  const stack = draft.modifiers?.[id] || [];
  const host = section("Модификаторы");
  const button = (parent, text, action, cls = "smallbtn") => {
    const b = node("button", parent, text, cls);
    b.type = "button";
    b.onclick = action;
    return b;
  };
  function choose(parent, label, options, value) {
    const select = node("select", node("label", parent, label));
    for (const key of options) node("option", select, key).value = key;
    if (value !== undefined) select.value = value;
    return select;
  }
  function editor(parent, data, save) {
    const box = node("textarea", parent, undefined, "recipe-source");
    box.value = JSON.stringify(data, null, 2);
    box.rows = Math.min(12, box.value.split("\n").length + 1);
    box.spellcheck = false;
    button(parent, "Применить", () => {
      try { save(JSON.parse(box.value)); }
      catch (error) { note(error.message, true); }
    });
    return box;
  }
  const target = Object.keys({...draft.objects, ...draft.imports, ...draft.geo_nodes}).find(k => k !== id) || "";
  const noise = { nodes: { n: { type: "noise", scale: 5 } }, output: "n" };
  const presets = {
    bevel: { width: .01, segments: 3, profile: .5 },
    subdivision: { levels: 1, crease: 0 },
    weighted_normal: { power: 1 },
    mirror: { axis: "x", bisect: true, weld: true },
    array: { count: 3, offset: [1, 0, 0] },
    boolean: { operation: "difference", target, hide_target: true },
    twist: { axis: "z", angle: 45 },
    bend: { axis: "z", angle: 30 },
    smooth: { iterations: 3, strength: .5 },
    solidify: { thickness: .01 },
    decimate: { ratio: .5 },
    voxel_remesh: { pitch: .02 },
    retopology: { pitch: .02, ratio: .3 },
    shrinkwrap: { target, offset: .001, strength: .5 },
    surface_deform: { target, bind: [] },
    displace: { strength: .02, graph: noise },
    lattice: { offsets: Array.from({length: 2}, () => [[[0,0,0],[0,0,0]],[[0,0,0],[0,0,.1]]]) },
  };
  for (const [index, item] of stack.entries()) {
    const {key, type, enabled = true, ...params} = item;
    const row = node("div", host, undefined, "recipe-row");
    const update = patch => edit("modifier", {...patch, id, key});
    const toggle = button(row, enabled ? "●" : "○", () => update({enabled: !enabled}), "");
    toggle.title = enabled ? "Отключить" : "Включить";
    node("span", row, key).title = type;
    button(row, "↑", () => update({index: index - 1}), "").disabled = !index;
    button(row, "↓", () => update({index: index + 1}), "").disabled = index === stack.length - 1;
    button(row, "×", () => update({remove: true}), "").title = "Удалить";
    const detail = node("details", host);
    node("summary", detail, type);
    editor(detail, params, update);
  }
  const add = node("details", host);
  node("summary", add, "+ Добавить модификатор");
  const select = choose(add, "Тип", Object.keys(presets));
  const box = editor(add, presets[select.value], options => {
    let n = 1;
    while (stack.some(item => item.key === select.value + n)) n++;
    edit("modifier", {...options, id, type: select.value, key: select.value + n});
  });
  select.onchange = () => { box.value = JSON.stringify(presets[select.value], null, 2); };

  const shader = section("Shader Nodes");
  const previous = draft.shader_nodes?.[id];
  const graph = structuredClone(previous || {
    nodes: { ...noise.nodes, tint: { type: "color_ramp", factor: "n", stops: [[0,"#153144"],[1,"#eab070"]] },
      finish: { type: "principled", color: "tint", roughness: .34, clearcoat: .3 } },
    output: "finish", resolution: 256,
  });
  const defaults = {
    principled: {color: "#afbccc", roughness: .35, metallic: 0},
    mix_shader: {a: "", b: "", factor: .5}, value: {value: .5}, color: {value: "#ffc780"},
    position: {}, generated: {}, uv: {}, normal: {}, object_info: {}, mapping: {rotation: [0,0,0], scale: 1, offset: [0,0,0]},
    math: {operation: "multiply", a: .5, b: 2}, mix: {a: 0, b: 1, factor: .5},
    noise: {scale: 5, detail: 4}, voronoi: {scale: 5}, wave: {scale: 10}, checker: {scale: 6}, gradient: {axis: 0},
    color_ramp: {factor: .5, stops: [[0,"#143244"],[1,"#eab070"]]}, curve: {factor: .5, stops: [[0,0],[1,1]]},
    ao: {distance: 1, samples: 8}, curvature: {}, image: {index: 0}, triplanar: {index: 0, scale: 1},
    bump: {height: .5, strength: .02}, displacement: {height: .5, strength: .02}, fresnel: {ior: 1.5},
    layer_weight: {}, volume_absorption: {color: "#8bbabc", distance: .3},
  };
  const graphUI = node("details", shader);
  graphUI.open = Boolean(previous);
  node("summary", graphUI, previous ? "Изменить граф" : "Создать граф");
  const resolution = choose(graphUI, "Текстуры", [...new Set([64, 128, 256, 512, 1024, graph.resolution ?? 256])], graph.resolution ?? 256);
  resolution.onchange = () => { graph.resolution = Number(resolution.value); };
  const shaderTypes = ["principled", "mix_shader"];
  const spatialTypes = ["mapping", "noise", "voronoi", "wave", "gradient", "checker", "image", "triplanar"];
  const layerDefaults = {
    clearcoat: 0, coat_roughness: .12, sheen: 0, anisotropy: 0, subsurface: 0,
    subsurface_radius: .01, transmission: 0, ior: 1.5, dispersion: 0, iridescence: 0,
    thickness: 400, emission: [0, 0, 0], volume: "", bump: 0, displacement: 0,
  };
  const list = node("div", graphUI);
  function sourceName(value) {
    return typeof value === "string" ? value.replace(/^@/, "") : "";
  }
  function inputs(name) {
    return Object.entries(graph.nodes[name]).filter(([k, v]) =>
      !["type", "operation"].includes(k) && Object.hasOwn(graph.nodes, sourceName(v))
    ).map(([, v]) => sourceName(v));
  }
  function depends(name, target, seen = new Set()) {
    if (name === target) return true;
    if (seen.has(name)) return false;
    seen.add(name);
    return inputs(name).some(other => depends(other, target, seen));
  }
  function draw(open) {
    list.replaceChildren();
    const keys = Object.keys(graph.nodes);
    for (const [name, spec] of Object.entries(graph.nodes)) {
      const detail = node("details", list);
      detail.open = name === open;
      node("summary", detail, name + " · " + spec.type);
      const fields = {...defaults[spec.type]};
      if (spec.type === "principled") Object.assign(fields, layerDefaults);
      if (spatialTypes.includes(spec.type)) fields.vector = "";
      const expanded = {...fields, ...spec};
      for (const [k,v] of Object.entries(expanded)) {
        if (k === "type") continue;
        const row = node("label", detail, k);
        const input = node("input", row);
        input.setAttribute("aria-label", name + "." + k);
        const display = val => typeof val === "string" ? val : JSON.stringify(val);
        input.value = display(v);
        if (k === "vector") input.placeholder = spec.type === "image" ? "UV" : "generated";
        let links;
        input.oninput = () => {
          if (!input.value.trim()) delete spec[k];
          else {
            try { spec[k] = JSON.parse(input.value); }
            catch { spec[k] = input.value; }
          }
          if (links) links.value = sourceName(spec[k]);
        };
        if (["factor", "color", "a", "b", "roughness", "metallic", "height", "vector",
             "bump", "displacement", "volume", "clearcoat", "coat_roughness", "sheen",
             "transmission", "anisotropy", "subsurface", "iridescence"].includes(k)) {
          links = node("select", row);
          links.title = "Подключить выход узла";
          links.setAttribute("aria-label", "Связь " + name + "." + k);
          node("option", links, "↗").value = "";
          const shaderInput = spec.type === "mix_shader" && (k === "a" || k === "b");
          for (const other of keys) {
            const type = graph.nodes[other].type;
            if (shaderTypes.includes(type) !== shaderInput ||
                (type === "volume_absorption") !== (k === "volume") ||
                depends(other, name)) continue;
            node("option", links, other).value = other;
          }
          links.value = Object.hasOwn(graph.nodes, sourceName(v)) ? sourceName(v) : "";
          links.onchange = () => {
            if (links.value && depends(links.value, name)) {
              note("Связь создаёт цикл", true);
              links.value = sourceName(spec[k]);
              return;
            }
            if (links.value) spec[k] = links.value;
            else delete spec[k];
            input.value = display(spec[k] ?? fields[k] ?? "");
          };
        }
      }
      button(detail, "Удалить узел", () => {
        const usedBy = keys.filter(other => inputs(other).includes(name));
        if (graph.output === name) return note("Сначала выберите другой выход графа", true);
        if (usedBy.length) return note("Узел используют " + usedBy.join(", "), true);
        delete graph.nodes[name];
        draw();
      });
    }
    const outputs = keys.filter(k => shaderTypes.includes(graph.nodes[k].type));
    const output = choose(list, "Выход", outputs, graph.output);
    output.onchange = () => { graph.output = output.value; };
  }
  draw();
  const kind = choose(graphUI, "Новый узел", Object.keys(defaults));
  button(graphUI, "+ Добавить узел", () => {
    let name = kind.value, i = 1;
    while (Object.hasOwn(graph.nodes, name)) name = kind.value + i++;
    graph.nodes[name] = {type: kind.value, ...structuredClone(defaults[kind.value])};
    draw(name);
  });
  const save = graph => edit("shader_nodes", {id, graph});
  button(graphUI, "Применить граф", () => save(graph), "primary smallbtn");
  const code = node("details", graphUI);
  node("summary", code, "Граф JSON");
  const source = editor(code, graph, save);
  code.ontoggle = () => { if (code.open) source.value = JSON.stringify(graph, null, 2); };
  if (previous) button(shader, "Вернуть базовый материал", () => save(null));
}
