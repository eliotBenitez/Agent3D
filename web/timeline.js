import {
  getAnimInfo,
  onAnimFrame,
  seekAnim,
  selectClip,
  setPlaying,
  setSpeed,
  toggleSkeleton,
} from "./view.js";

const cycleTitles = {
  idle: "Покой",
  walk: "Ходьба",
  run: "Бег",
  wave: "Приветствие",
  jump: "Прыжок",
  turn: "Поворот",
  attack: "Удар",
  flap: "Полёт (взмах)",
  glide: "Планирование",
};

export function initTimeline(ctx) {
  const { $, node, clear, note, log, request, buttons } = ctx;

  function syncTimeline() {
    const info = getAnimInfo();
    const bar = $("timeline");
    ctx.onTimelineSync?.(info);
    if (!info.clips.length) {
      bar.hidden = true;
      return;
    }
    bar.hidden = false;
    const sel = clear("clipSelect");
    for (const c of info.clips) {
      const opt = node("option", sel, cycleTitles[c.name] || c.name);
      opt.value = c.name;
    }
    sel.value = info.activeClip;
    $("playBtn").textContent = info.playing ? "❚❚" : "▶";
    $("scrub").max = String(info.duration || 1);
    $("scrub").value = String(info.time || 0);
    $("timeLabel").textContent = `${info.time.toFixed(2)} / ${info.duration.toFixed(2)} с`;
    $("skelBtn").hidden = !info.hasSkeleton;
    $("skelBtn").classList.toggle("active", info.showSkeleton);
  }

  onAnimFrame((t, d) => {
    if ($("timeline").hidden) return;
    $("scrub").max = String(d || 1);
    $("scrub").value = String(t);
    $("timeLabel").textContent = `${t.toFixed(2)} / ${d.toFixed(2)} с`;
  });

  $("playBtn").onclick = () => {
    const info = getAnimInfo();
    setPlaying(!info.playing);
    $("playBtn").textContent = !info.playing ? "❚❚" : "▶";
  };
  $("clipSelect").onchange = () => {
    selectClip($("clipSelect").value);
    const info = getAnimInfo();
    ctx.onTimelineSync?.(info);
    $("scrub").max = String(info.duration || 1);
    $("timeLabel").textContent = `0.00 / ${info.duration.toFixed(2)} с`;
  };
  $("scrub").oninput = () => seekAnim($("scrub").valueAsNumber);
  $("speedSelect").onchange = () => setSpeed($("speedSelect").value);
  $("skelBtn").onclick = () => {
    const active = toggleSkeleton();
    $("skelBtn").classList.toggle("active", active);
  };

  async function exportMedia(format) {
    if (ctx.isBusy()) return;
    ctx.setBusy(true);
    buttons();
    note(`Рендер ${format.toUpperCase()}…`);
    try {
      const clip = $("clipSelect").value || undefined;
      const res = await request("edit", {
        action: "render_video",
        expected: ctx.getRev(),
        data: { format, clip, frames: 24, size: "480x360" },
      });
      const a = document.createElement("a");
      a.href = res.url;
      a.download = res.filename;
      a.click();
      log("Экспорт", `${res.filename} · ${Math.round(res.bytes / 1024)} КБ`);
      note(`Готово · ${res.filename}`);
    } catch (e) {
      note(e.message, true);
      log("Ошибка", e.message, true);
    } finally {
      ctx.setBusy(false);
      buttons();
    }
  }

  $("exportGif").onclick = () => exportMedia("gif");
  $("exportMp4").onclick = () => exportMedia("mp4");

  return { syncTimeline, cycleTitles };
}
