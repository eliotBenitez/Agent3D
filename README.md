# Agent3D Studio 2.1 (Python + Bob)

Локальная транзакционная 3D-студия и MCP-движок для AI-агентов. Работает на **Python 3.12+**, **Pillow**, **WebGL 2 (Three.js)** и встроенном движке **Bob 1.2.1** (`.runtime/bob/dist/bob-linux-x86_64`, переопределяется переменной `BOB`). Экспорт MP4 использует `ffmpeg`. Канонический формат ревизий — **`.glb`** (glTF 2.0).

## Запуск

```sh
./start.sh
# или без открытия браузера:
./start.sh --no-browser
```

После запуска откройте `http://127.0.0.1:8796/`. Для восстановления окружения:

```sh
uv venv --python 3.12 .venv
uv pip install -r requirements-dev.txt
```

## Структура репозитория

- `src/agent3d/` — пакет ядра:
  - `desk.py` — CLI-режим `desk` и базовые пути (`HERE`, `WORK`, `DEMOS`, `EXAMPLES`, `WEB`).
  - `assembly.py` — транзакционные операции, история ревизий с SHA-256, файловая блокировка и откат.
  - `solid.py`, `graph.py`, `model.py` — параметрический CSG (`mode=solid`), граф опор и солвер.
  - `glb_tools.py`, `mesh_io.py`, `mesh_stage.py`, `physics.py` — нативный I/O и проверка glTF 2.0 `.glb` (топология, объём, род, пересечения), UV/Edit/Sculpt/Shape Keys и физика Rigid Body / Cloth.
  - `materials.py` — PBR-материалы (29 пресетов), студийное освещение (8 пресетов), процедурные шейдеры и path-traced фоторендер через Bob.
  - `assets.py` — библиотека процедурных студийных ассетов (`add_asset`).
  - `mesh_gateway.py` — шлюз генерации 3D-мешей (`generate_mesh`: офлайн-генератор и внешний HTTP-эндпоинт через `MESH_GEN_URL` + `MESH_GEN_API_KEY`), передающий меши в общий конвейер `import_mesh` с проверкой `glb_tools`.
  - `bob_fx.py`, `bob_views.py`, `bob_common.py`, `animate.py` — процедурные сцены, ортографические/изометрические рендеры, анимация и видео.
  - `studio.py` — локальный HTTP-сервер (`GET /api/presets`, проекты, история, превью, экспорт GLB/GIF/MP4).
  - `server.py` — MCP stdio-сервер (`agent3d-mcp <project_dir>`).
- `demos/` — готовые демонстрационные проекты (`joint`, `flange`, `enclosure`, `rack`, `lamp`, `character`, `showcase`, `physics`, `lidar_scan`, `lidar_pointnet_hag`, `lidar_diorama_conflict`, `demo`).
- `examples/` — JSON-спецификации для создания и тестирования сцен.
- `tests/` — модульные тесты, Playwright E2E-тесты и бенчмарк LLM/VLM (`benchmark_llm.py`).
- `web/` — фронтенд студии (WebGL 2 / Three.js).

> Поля JSON-схемы `blender_ops` / действие `blender_op` сохранены для обратной совместимости, но исполняются полностью в Python + Bob.

## Возможности студии 2.1

- **29 PBR-пресетов материалов** (включая `anodized_black`, `titanium`, `frosted_glass`, `carbon_fiber`, `matte_plastic`, `velvet`, `terracotta`, `obsidian`, `emissive_cyan`).
- **8 пресетов студийного света** (включая `product_white`, `cyberpunk`, `gallery`).
- **Библиотека процедурных ассетов** (`add_asset`): `pedestal_round`, `display_plinth`, `studio_backdrop`, `crate_beveled`, `hex_tile`, `arch_frame`, `lamp_spot`, `gear_blank`.
- **Шлюз генерации мешей** (`generate_mesh`): встроенный офлайн-генератор или внешний HTTP-генератор (`MESH_GEN_URL`, опционально `MESH_GEN_API_KEY`).
- **Каталог возможностей API:** `GET /api/presets` возвращает все материалы, сцены света, ассеты и доступные генераторы мешей.

## Проверка и бенчмарки

```sh
# Все модульные тесты
.venv/bin/python -m unittest discover -s tests -p "test_*.py" -v

# Playwright E2E UI-тесты
.venv/bin/python tests/studio_test.py
.venv/bin/python tests/v07_ui_test.py
.venv/bin/python tests/v08_ui_test.py
.venv/bin/python tests/v09_ui_test.py
.venv/bin/python tests/v10_ui_test.py

# Бенчмарк провайдеров планирования
.venv/bin/python tests/benchmark_llm.py --provider local
.venv/bin/python tests/benchmark_llm.py --provider mock
# С живыми ключами:
# OPENAI_MODEL=gpt-4.1 OPENAI_API_KEY=... .venv/bin/python tests/benchmark_llm.py --provider openai
# .venv/bin/python tests/benchmark_llm.py --provider all-configured
```

Реальные запросы к облачным моделям, Codex CLI и Ollama в текущем окружении не выполнялись (API-ключи и CLI не настроены); HTTP-цикл и JSON-планирование проверены на loopback-имитаторе через `tests/benchmark_llm.py --provider mock`.
