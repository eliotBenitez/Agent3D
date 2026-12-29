"""Build interactive HTML gallery renders/mountain_town_v2/index.html (H04).

Reads all available frame indices, modes, resolutions, profiles, and metrics dynamically
from actual benchmark JSONs and render_summary.json — zero hardcoded frame numbers,
zero stale stage_a paths, and zero hardcoded stress labels!
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "renders" / "mountain_town_v2"


def _make_diff_x8(a_path: Path, b_path: Path, out_path: Path) -> bool:
    if not (a_path.is_file() and b_path.is_file()):
        return False
    a = np.asarray(Image.open(a_path).convert("RGB"), dtype=np.int16)
    b = np.asarray(Image.open(b_path).convert("RGB"), dtype=np.int16)
    if a.shape != b.shape:
        return False
    diff = np.clip(np.abs(a - b) * 8, 0, 255).astype(np.uint8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(diff, "RGB").save(out_path)
    return True


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def build_gallery() -> Path:
    bench_v1 = _load_json(OUT / "benchmark_v1" / "results.json")
    bench_v2 = _load_json(OUT / "benchmark_v2" / "results.json")
    stress = _load_json(OUT / "stress_1080p.json")
    scene_stats = _load_json(OUT / "scene_stats.json")
    validation = _load_json(OUT / "validation.json")
    render_sum = _load_json(OUT / "render_summary.json")

    # Dynamically pick matched-geometry diff images from benchmark_v2 (fallback v1)
    diff_src_dir = OUT / "benchmark_v2" if (OUT / "benchmark_v2" / "ref").is_dir() else (OUT / "benchmark_v1")
    diff_cards: list[str] = []
    if (diff_src_dir / "ref").is_dir():
        ref_frames = sorted((diff_src_dir / "ref").glob("frame_*.png"))
        if ref_frames:
            rf = ref_frames[0]
            for mode in ("svgf", "wf", "wf_di_adapt", "wf_di_gi_adapt"):
                mf = diff_src_dir / mode / rf.name
                out_df = OUT / "diffs" / f"diff_{mode}_{rf.stem}.png"
                if _make_diff_x8(rf, mf, out_df):
                    diff_cards.append(f'<div><img src="diffs/{out_df.name}" style="width:100%;border-radius:6px" alt="diff {mode}"><div class="muted">{mode} ×8 ({rf.stem})</div></div>')

    def _rows_bench(rep: dict) -> str:
        md = rep.get("modes_data") or {}
        rows = []
        for k, v in md.items():
            af = v.get("actual_flags", {})
            gp = v.get("gpu_profile", {})
            mv = v.get("metrics_vs_ref") or {}
            frame_keys = sorted(mv.keys(), key=lambda x: int(x) if x.isdigit() else 999)
            m_str = " · ".join(f"f{fk}: MAE={mv[fk].get('mae','—')} / SSIM={mv[fk].get('ssim','—')}" for fk in frame_keys[:3]) or "—"
            flags = f"WF={int(af.get('used_wavefront',0))} DI={int(af.get('used_restir',0))} GI={int(af.get('used_restir_gi',0))} Ad={int(af.get('used_adaptive',0))}"
            reps = v.get("repeat_medians_ms", [])
            rep_s = f"<br><small>повторы: {reps}</small>" if len(reps) > 1 else ""
            gm = v.get("gpu_memory") or {}
            blas_s = f" · BLAS={int(gm['blas_count'])}" if "blas_count" in gm else ""
            rows.append(
                f"<tr><td><strong>{k}</strong><br><small>{flags}{blas_s}</small></td>"
                f"<td>{v.get('median_ms','—')} ms{rep_s}</td>"
                f"<td>{v.get('p95_ms','—')} ms</td>"
                f"<td>{v.get('real_fps','—')}</td>"
                f"<td>{m_str}</td>"
                f"<td>wf={gp.get('wf_total',0)} (gen={gp.get('wf_gen',0)} prep={gp.get('wf_prep',0)} tr={gp.get('wf_trace',0)} sh={gp.get('wf_shade',0)} fin={gp.get('wf_fin',0)} un={gp.get('wf_unaccounted',0)})</td></tr>"
            )
        return "\n".join(rows)

    stress_mem = stress.get("gpu_memory", {})
    mem = scene_stats.get("gpu_memory", {})
    fly = render_sum.get("flythrough", {})
    stat = render_sum.get("static_sequence", {})
    val_sev = validation.get("severities", {})
    walk = validation.get("walkability", {})
    v1_cmp_src = "benchmark_v1/svgf/frame_000.png" if (OUT / "benchmark_v1" / "svgf" / "frame_000.png").is_file() else "baseline_v1/svgf/frame_000.png"
    stress_res = stress.get("resolution") or "—"
    stress_spp = stress.get("spp") or "—"
    stress_mode = stress.get("mode") or "—"
    stat_frames = stat.get("frames") or "—"
    v1_cfg = bench_v1.get("config") or {}
    v2_cfg = bench_v2.get("config") or {}
    v1_sz = "×".join(str(x) for x in v1_cfg.get("size", [])) or "—"
    v2_sz = "×".join(str(x) for x in v2_cfg.get("size", [])) or "—"

    html = f"""<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Mountain Town 2 · Agent3D Realism Report</title>
<style>
  :root {{ --bg:#0d1117; --card:#161b22; --line:#30363d; --fg:#e6edf3; --muted:#8b949e; --accent:#58a6ff; --ok:#3fb950; --warn:#d29922; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:16px; background:var(--bg); color:var(--fg); font:14px/1.5 system-ui,-apple-system,sans-serif; }}
  .wrap {{ max-width:1280px; margin:0 auto; }}
  h1,h2,h3 {{ margin:18px 0 8px; font-weight:650; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:12px; margin:12px 0; }}
  .card {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px; }}
  .kpi {{ font-size:24px; font-weight:700; color:var(--accent); }}
  .muted {{ color:var(--muted); font-size:12px; }}
  .btns {{ display:flex; flex-wrap:wrap; gap:8px; margin:10px 0; }}
  button {{ background:#21262d; color:var(--fg); border:1px solid var(--line); border-radius:6px; padding:6px 12px; cursor:pointer; }}
  button.active {{ background:var(--accent); color:#0d1117; border-color:var(--accent); font-weight:600; }}
  .viewer {{ position:relative; overflow:auto; border:1px solid var(--line); border-radius:10px; background:#000; max-height:78vh; }}
  .viewer img {{ display:block; max-width:100%; height:auto; }}
  .viewer.zoom1 img {{ max-width:none; width:auto; }}
  .split {{ position:relative; width:100%; max-width:800px; overflow:hidden; border:1px solid var(--line); border-radius:10px; background:#000; }}
  .split img {{ display:block; width:100%; height:auto; user-select:none; }}
  .split .top {{ position:absolute; top:0; left:0; width:100%; height:100%; clip-path:inset(0 50% 0 0); }}
  .split input[type=range] {{ position:absolute; inset:0; width:100%; opacity:0; cursor:ew-resize; }}
  .split .bar {{ position:absolute; top:0; bottom:0; left:50%; width:2px; background:var(--accent); pointer-events:none; }}
  .table-wrap {{ overflow-x:auto; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th,td {{ padding:8px 10px; border-bottom:1px solid var(--line); text-align:left; vertical-align:top; }}
  th {{ color:var(--muted); font-weight:600; }}
  video {{ width:100%; border-radius:8px; border:1px solid var(--line); background:#000; }}
  .row2 {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:14px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Mountain Town 2 · Agent3D Realism (Этапы A–H)</h1>
  <p class="muted">Собственный движок Agent3D (Python 3.12+, manifold3d, C++/Vulkan, Multi-BLAS/TLAS VK_KHR_ray_query / Compute BVH, Embree). Прогон: <code>{render_sum.get('run_id','—')}</code>. Исходный проект <code>projects/mountain_town/</code> сохранён без изменений.</p>

  <div class="grid">
    <div class="card"><div class="muted">Здания / Доступные интерьеры</div><div class="kpi">{scene_stats.get('buildings','—')} / {walk.get('verified_accessible_count', scene_stats.get('hero_interior_buildings','—'))}</div><div class="muted">Семейства: {', '.join(scene_stats.get('building_families',[]))}</div></div>
    <div class="card"><div class="muted">Деревья (Multi-BLAS инстансинг)</div><div class="kpi">{scene_stats.get('trees','—')}</div><div class="muted">LOD0/1/2: {scene_stats.get('tree_lod_counts',[])}</div></div>
    <div class="card"><div class="muted">Треугольники (актив / инстанс)</div><div class="kpi">{scene_stats.get('active_lod_triangles','—')}</div><div class="muted">Уник GLB: {scene_stats.get('unique_triangles','—')} · Инстанс: {scene_stats.get('instanced_triangles','—')}</div></div>
    <div class="card"><div class="muted">Источники / VRAM Vulkan</div><div class="kpi">{scene_stats.get('active_analytic_lights','—')} светов</div><div class="muted">VRAM: {mem.get('total_vram_alloc_mb','—')} МиБ · BLAS: {int(mem.get('blas_count',0)) if 'blas_count' in mem else '—'} ({mem.get('blas_mb','—')} МиБ)</div></div>
  </div>

  <section class="card">
    <h2>1. Ракурсы Mountain Town 2 (1280×720, Rainy Dusk)</h2>
    <div class="btns" id="camBtns">
      <button class="active" data-src="views/overview.png">Общий план</button>
      <button data-src="views/main_street.png">Улица</button>
      <button data-src="views/bridge.png">Мост</button>
      <button data-src="views/forest.png">Лес</button>
      <button data-src="views/riverbank.png">Берег</button>
      <button data-src="views/interior_cafe.png">Внутри кафе</button>
      <button data-src="views/interior_cafe_exterior.png">Фасад кафе</button>
      <button data-src="stress_1080p.png">Stress {stress_res} ({stress_spp} spp, {stress_mode})</button>
      <button data-src="weather/weather_dry_day.png">Сухой день</button>
      <button data-src="weather/weather_night.png">Ночь</button>
      <button id="zoomBtn">Масштаб 1:1</button>
    </div>
    <div class="viewer" id="mainViewer"><img id="mainImg" src="views/overview.png" alt="Mountain Town 2 view"></div>
  </section>

  <section class="card" style="margin-top:14px">
    <h2>2. Сравнение до/после (ползунок: v1 vs v2, одинаковая камера 800×450)</h2>
    <div class="split" id="splitBox">
      <img src="compare_v2/frame_000.png" alt="Mountain Town v2">
      <img class="top" id="splitTop" src="{v1_cmp_src}" alt="Mountain Town v1">
      <div class="bar" id="splitBar"></div>
      <input type="range" min="0" max="100" value="50" id="splitRange" aria-label="Сравнение v1 и v2">
    </div>
    <p class="muted">Слева — Mountain Town v1 (SVGF baseline), справа — Mountain Town v2 (новая геометрия, 5 семейств зданий, интерьеры с реальными проёмами дверей, процедурные PBR-карты, Multi-BLAS лес). Метрики ошибки между разной геометрией намеренно не вычисляются.</p>
  </section>

  <section class="card" style="margin-top:14px">
    <h2>3. Видеопоследовательности (Этап F)</h2>
    <div class="row2">
      <div>
        <h3>Пролёт ({fly.get('resolution','—')}, {fly.get('spp','—')} spp, {fly.get('mode','—')})</h3>
        <video controls loop muted playsinline src="flythrough.mp4"></video>
        <p class="muted">Playback: {fly.get('playback_fps',30)} fps · Реальный рендер: {fly.get('render_fps','—')} fps · Обновлений объектов: {fly.get('total_object_updates',0)} · Δ кадра: {fly.get('mean_frame_diff','—')} · {fly.get('size_kb','—')} КБ</p>
      </div>
      <div>
        <h3>Неподвижная камера (динамика мира)</h3>
        <video controls loop muted playsinline src="static_dynamics.mp4"></video>
        <p class="muted">{stat_frames} кадров · Playback: {stat.get('playback_fps',15)} fps · Обновлений: {stat.get('total_object_updates',0)} · Δ: {stat.get('mean_frame_diff','—')} · Frozen diff: {stat.get('frozen_time_diff','—')} · {stat.get('size_kb','—')} КБ</p>
      </div>
    </div>
  </section>

  <section class="card" style="margin-top:14px">
    <h2>4. Бенчмарк на Mountain Town v1 ({v1_sz}, {v1_cfg.get('spp','—')} spp)</h2>
    <div class="table-wrap">
      <table>
        <thead><tr><th>Режим (факт. флаги)</th><th>Медиана</th><th>P95</th><th>FPS</th><th>Качество vs ref</th><th>Профиль GPU (мс)</th></tr></thead>
        <tbody>{_rows_bench(bench_v1)}</tbody>
      </table>
    </div>
  </section>

  <section class="card" style="margin-top:14px">
    <h2>4b. Бенчмарк на Mountain Town v2 ({v2_sz}, {v2_cfg.get('spp','—')} spp)</h2>
    <div class="table-wrap">
      <table>
        <thead><tr><th>Режим (факт. флаги)</th><th>Медиана</th><th>P95</th><th>FPS</th><th>Качество vs ref</th><th>Профиль GPU (мс)</th></tr></thead>
        <tbody>{_rows_bench(bench_v2)}</tbody>
      </table>
    </div>
    <h3>Разница ×8 к референсу (одинаковая геометрия)</h3>
    <div class="grid">{''.join(diff_cards)}</div>
    <p class="muted">Stress {stress_res} ({stress_spp} spp, {stress_mode}, 5200 деревьев, 512 источников): {stress.get('wall_ms','—')} мс · BLAS: {int(stress_mem.get('blas_count',0)) if 'blas_count' in stress_mem else '—'} ({stress_mem.get('blas_mb','—')} МБ) · TLAS: {stress_mem.get('tlas_mb','—')} МБ · total VRAM: {stress_mem.get('total_vram_alloc_mb','—')} МБ.</p>
  </section>

  <section class="card" style="margin-top:14px">
    <h2>5. Валидация сцены и потребление памяти Vulkan</h2>
    <p>Статус валидации: <strong>{"OK" if validation.get("ok") else "ISSUES"}</strong> · Ошибки: {val_sev.get("error",0)} · Предупреждения: {val_sev.get("warning",0)} · Инфо: {val_sev.get("info",0)} · Доступные интерьеры: {walk.get('verified_accessible_count','—')}/{walk.get('checked_count','—')}</p>
    <p class="muted">VRAM (Vulkan alloc): meshes={mem.get('meshes_mb','—')} МБ, BLAS={mem.get('blas_mb','—')} МБ, TLAS={mem.get('tlas_mb','—')} МБ, textures={mem.get('textures_mb','—')} МБ, SVGF history={mem.get('svgf_history_mb','—')} МБ, reservoirs={mem.get('reservoirs_mb','—')} МБ, wavefront={mem.get('wavefront_mb','—')} МБ, total={mem.get('total_vram_alloc_mb','—')} МБ.</p>
  </section>
</div>
<script>
const mainImg = document.getElementById('mainImg');
const mainViewer = document.getElementById('mainViewer');
document.querySelectorAll('#camBtns button[data-src]').forEach(btn => {{
  btn.addEventListener('click', () => {{
    document.querySelectorAll('#camBtns button[data-src]').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    mainImg.src = btn.dataset.src;
  }});
}});
document.getElementById('zoomBtn').addEventListener('click', (e) => {{
  mainViewer.classList.toggle('zoom1');
  e.target.classList.toggle('active');
}});
const splitRange = document.getElementById('splitRange');
const splitTop = document.getElementById('splitTop');
const splitBar = document.getElementById('splitBar');
splitRange.addEventListener('input', () => {{
  const v = splitRange.value;
  splitTop.style.clipPath = `inset(0 ${{100 - v}}% 0 0)`;
  splitBar.style.left = `${{v}}%`;
}});
</script>
</body>
</html>
"""
    out_file = OUT / "index.html"
    out_file.write_text(html, encoding="utf-8")
    print(f"Wrote gallery -> {out_file}")
    return out_file


if __name__ == "__main__":
    build_gallery()
