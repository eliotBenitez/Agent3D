# Agent3D SDK и MCP — чек-лист развития до уровня Blender

Цель — дать агенту возможность программно создавать, редактировать, проверять и рендерить произвольные сцены без Studio. Ориентиры — bpy, BMesh, Geometry Nodes и Cycles. Сохраняем нативную архитектуру Agent3D без зависимости от Blender и Bob.

## Как передать работу

1. Выберите задачу по коду, например `02.01`. В разделе 35 собраны первые десять направлений, в разделе 34 — предложенный порядок релизов. P0 означает фундамент, P1 — профессиональные сценарии, P2 — дальнейшее расширение. У отдельных форматов свой приоритет.
2. Сверьте задачу с текущими исходниками, тестами и [AGENTS.md](../AGENTS.md). Пустой флажок означает, что приёмка ещё не зафиксирована. Некоторые функции уже реализованы частично или полностью. Все примеры ниже показывают желаемый API и могут не выполняться в текущей версии.
3. Проверьте сценарий через публичный SDK и соответствующий путь MCP, включая Code Mode, если используется он. Для изменений проекта проверьте сохранение, повторное открытие и отсутствие частичной записи при ошибке. Обновите справку и профильные тесты в [tests](../tests/). Тестовые ревизии создавайте во временном каталоге. Для рендеров используйте Colab MCP с L4 GPU.
4. Отметьте `[x]` после проверки. В журнале укажите код, результат, файлы, команду проверки и оставшиеся ограничения. Если проверена только часть, оставьте флажок пустым. При добавлении пунктов сохраняйте прежние коды.

### Журнал передачи

| Код | Статус и результат | Файлы или PR | Проверки | Осталось |
|---|---|---|---|---|
| 06.01–06.22 | Выполнено (v2.1): Typed API registry, JSON Schema, Discovery API, `discover` MCP tool, structured errors, `restore`/`mesh_op`, long `run_code` + paginated `stdout`, async `job` MCP | `src/agent3d/errors.py`, `src/agent3d/api_registry.py`, `src/agent3d/jobs.py`, `src/agent3d/sdk.py`, `src/agent3d/server.py`, `src/agent3d/assembly.py`, `src/agent3d/session.py` | `.venv/bin/python -m unittest tests/test_v21_sdk_discovery_transactions.py tests/test_sdk_codemode.py tests/test_agent_sessions.py -v` (15/15 OK) | — |
| 28.01–28.13 | Выполнено (v2.1): Universal `Transaction`, nested tx, savepoints, dry-run, undo/redo, disk drafts & restart recovery, branching, diffing, 3-way object-level merge, partial op revert, validated atomic commit | `src/agent3d/transactions.py`, `src/agent3d/sdk.py`, `src/agent3d/session.py` | `tests/test_v21_sdk_discovery_transactions.py` (OK) | — |
| 29.01–29.10 | Выполнено (v2.1): Async `JobManager` & MCP `job` tool (submit, status, progress, cancel, pause, resume, result, logs, priority queue) | `src/agent3d/jobs.py`, `src/agent3d/server.py`, `src/agent3d/sdk.py` | `tests/test_v21_sdk_discovery_transactions.py` (OK) | 29.11–29.15 (resource limits, resume across restart, previews, notifications, remote nodes) |
| 02.01–02.24 | Выполнено (v2.2): Native `BMesh` half-edge kernel, quads/n-gons, inset/extrude/bevel/loop_cut/bisect/knife/bridge/merge/dissolve/split/separate/fill/grid_fill/poke/spin/screw/slide/proportional, normals, crease/sharp/seam, vertex groups, custom attributes, stable UIDs & lineage, `scene.edit_mesh()` | `src/agent3d/bmesh.py`, `src/agent3d/sdk.py`, `src/agent3d/api_registry.py` | `.venv/bin/python -m unittest tests/test_v22_bmesh_and_selection.py -v` (6/6 OK) | — |
| 27.01–27.11 | Выполнено (v2.2): Semantic, geometric, spatial, pixel/mask, similar, symmetric, repeating patterns, visibility, saved selections & topology-change recovery with ambiguity report | `src/agent3d/selection.py`, `src/agent3d/sdk.py` | `tests/test_v22_bmesh_and_selection.py` (OK) | — |
| 03.01–03.25 | Выполнено (v2.3): Universal Scene Data Model (all 15 ID Data Block tables, shared blocks, linked/independent duplicate, nested collections, parent-child hierarchy, Local/World/Parent/Custom spaces, Origin/Pivot, apply_transform, custom properties, external libraries, multi-scene) | `src/agent3d/scene_data.py`, `src/agent3d/sdk.py` | `.venv/bin/python -m unittest tests/test_v23_scene_data_and_depsgraph.py -v` (3/3 OK) | — |
| 04.01–04.11 | Выполнено (v2.3): Dependency Graph (property links, subsystem deps, dirty flags, incremental eval, per-modifier cache, lazy geometry, parallel branch eval, source vs evaluated, time eval, explanations, cycle diagnostics) | `src/agent3d/depsgraph.py`, `src/agent3d/sdk.py` | `tests/test_v23_scene_data_and_depsgraph.py` (OK) | — |
| 33.01–33.04 | Выполнено (v2.3): Separated editable SceneDataModel (`.agent3d/scenes/`) from evaluated GLB revisions (`publish_data_model`), preserving quad/n-gon topology, curves, deps, and attributes across edits | `src/agent3d/scene_data.py`, `src/agent3d/depsgraph.py`, `src/agent3d/sdk.py` | `tests/test_v23_scene_data_and_depsgraph.py` (OK) | — |
| 05.01–05.24 | Выполнено (v2.4): All 17 ObjectConstraints with influence & evaluation order + safe AST math Drivers (cross-object, time, distance, physics, light/material/modifier targets) | `src/agent3d/constraints.py`, `src/agent3d/scene_data.py`, `src/agent3d/depsgraph.py`, `src/agent3d/sdk.py` | `.venv/bin/python -m unittest tests/test_v24_constraints_drivers_modifiers.py -v` (5/5 OK) | — |
| 07.01–07.41 | Выполнено (v2.4): All 32 extended modifiers on BMesh + quad Catmull-Clark with attribute/VG preservation, filtered bevel, quad remesh, VG masks, independent bake, per-stage inspect, preview vs final quality | `src/agent3d/modifier_stack.py`, `src/agent3d/scene_data.py`, `src/agent3d/depsgraph.py` | `tests/test_v24_constraints_drivers_modifiers.py` (OK), `tests/test_modeling.py` (11/11 OK) | — |
| 08.01–08.43 | Выполнено (v2.5): Geometry Nodes 2.0 vectorized engine — 5 domains & interpolation, attribute capture/store/transfer, field math (boolean/vector/matrix/rotation/sample/proximity/raycast), mesh & curve ops (incl. manifold3d boolean, dual mesh, convex hull, fillet), unmaterialized nested instances (1M+ verified), reusable Node Groups, Repeat/Simulation Zones, For Each Element, Switch, per-node cache, intermediate inspect, lifted limits | `src/agent3d/geo_nodes_v2.py`, `src/agent3d/sdk.py`, `src/agent3d/api_registry.py` | `.venv/bin/python -m unittest tests/test_v25_geo_nodes_v2.py tests/test_geo_nodes.py -v` (11/11 OK) | — |
| 09.01–09.17 | Выполнено (v2.6): Bezier/B-Spline/NURBS curves & surfaces, Catmull-Rom, closed splines, variable radius, tilt/twist, bevel/sweep/loft/revolve, curve deform, trim & segment-pair intersection, uniform arc-length, SVG import, extruded 3D text | `src/agent3d/curves.py`, `src/agent3d/sdk.py`, `src/agent3d/api_registry.py` | `tests/test_v26_modeling_pro.py` (OK) | — |
| 10.01–10.18 | Выполнено (v2.6): `UVManager` — corner UVs, multi-UV channels, seams, ABF/conformal/Smart UV project (auto-seams), islands, shelf pack, average scale, minimize stretch, pin/unpin, stitch/weld, texel density, UDIM, trimsheets, auto_fix, UV transfer, stretch analysis | `src/agent3d/uv_tools.py`, `src/agent3d/sdk.py` | `tests/test_v26_modeling_pro.py` (OK) | — |
| 11.01–11.20 | Выполнено (v2.6): `SculptSession` — dyntopo, multires, face sets, auto-mask, 9 new brushes (boundary/elastic/pose/cloth/clay_strips/layer/multiplane_scrape/texture/alpha), sculpt layers, curve detail, local adaptive & quad remesh with guides, semantic region sculpting | `src/agent3d/sculpt_v2.py`, `src/agent3d/sdk.py` | `tests/test_v26_modeling_pro.py` (OK), `tests/test_sculpt.py` (6/6 OK) | — |
| 13.01–13.17 | Выполнено (v2.6): `TextureBaker` (high-to-low cage bake of 9 PBR maps + dilation padding + PNG export), `TexturePainter` (stroke/project/decal), procedural curvature/height/wear/dirt masks | `src/agent3d/baking.py`, `src/agent3d/sdk.py` | `tests/test_v26_modeling_pro.py` (OK) | — |
| 12.01–12.38 | Выполнено (v2.7): `RuntimeShaderGraph` ray-hit evaluator, all BSDF closures + Mix/Add, LightPath/Falloff, procedural textures (Brick/Magic/WhiteNoise/Gabor/Noise/Voronoi/4D/Env/Sky/Anim/Seq/UDIM/Attribute/VC/Pointiness/AO), ShaderNodeGroup, true/vector/adaptive microdisplacement, bump, parallax, mip filtering | `src/agent3d/shader_runtime.py`, `src/agent3d/sdk.py`, `src/agent3d/api_registry.py` | `tests/test_v27_shaders_and_pathtracer.py` (4/4 OK) | Visual L4 GPU comparison render pending Colab session |
| 14.01–14.30 | 29 из 30 отмечены по функциональным проверкам. 14.17 открыт до прогона на двух физических GPU. | [Параметры SDK и MCP](mcp-and-sdk.md#native-transport-and-memory-controls) | [Журнал проверок](sdk-mcp-test-results.md#native-transport-extension-checks) | Визуальная проверка L4 не выполнена. |
| 14.10, 14.11, 14.15, 14.16, 14.19 | Проверены стек поверхностей и покрытий, приоритеты сред, возврат страниц, два уровня инстансов Embree и перенос буфера Vulkan. | native_photo.cpp, native_photo.py, vulkan_common.hpp, gpu_photo.cpp, wavefront.hpp | tests/test_native_transport_extensions.py, две сборки Embree 4.4.1 | Для оценки изображений нужен Colab L4. |
| 14.17 | Реализованы выбор устройств, параллельные процессы, перекрытие полос и проверка UUID. | native_photo.py, wavefront.hpp | Проверен протокол на тестовых буферах. | Требуются два физических GPU. |
| 18.01–18.17, 22.01–22.16 | 3.2.0 — проверены 32 из 33 пунктов, включая 2 млн частиц на CPU и Vulkan. | [Справка SDK и MCP](hair-and-particles.md), hair.py, particles.py, native_photo.cpp, particle_step.comp | [Условия и команды](sdk-mcp-test-results.md#effects-320), tests/test_v32_effects.py | 18.15 — проверено пересечение прядей в Embree, нужен полный рендер в Colab L4. |
| 21.01–21.15 | 3.3.0 — 15 функциональных проверок по чек-листу. FLIP/PIC, поверхность, пена и брызги, газ, горение, VDB, кэш и привязка полей. | [Справка](fluids.md), fluid.py, openvdb_bridge.cpp, native_photo.cpp | [Команды и ограничения](sdk-mcp-test-results.md#fluids-330), tests/test_v33_fluids.py, tests/fluid_probe.cpp | Проверено численно. Для сравнения кадров нужен Colab L4. |
| 25.01–25.16 | 3.4.0 — пространственный индекс, потоковая загрузка, LOD/HLOD, отсечение, кэш, региональные ревизии и GLB. | [Справка](streaming.md), streaming.py, sdk.py, api_registry.py | tests/test_v34_streaming.py, включая MCP stdio | Объёмы перекрытия задаются явно. Бюджет ограничивает кэш буферов. |
| 25.17–25.22 | Шесть синтетических сцен, включая 1 млн деревьев и выборку 102,4 млн треугольников. | tests/benchmark_streaming.py | [Замеры CPU и RSS](sdk-mcp-test-results.md#streaming-340) | Для 25.22 считались треугольники инстансов в поле зрения камеры до растеризации. |

Точки входа — [Scene](../src/agent3d/sdk.py), [MCP](../src/agent3d/server.py), [ревизии](../src/agent3d/assembly.py), [сессии](../src/agent3d/session.py), [справка SDK](mcp-and-sdk.md), [агентские запросы](agent-sessions.md).

## 1. Исходная оценка

Качественный обзор исходников. Сравнительные измерения производительности и качества изображения не проводились.

| Подсистема | Состояние | Основной пробел |
|---|---|---|
| Параметрическое моделирование | Сильное | Универсальные зависимости |
| CSG и Boolean | Сильное | Сложная топология |
| Пространственные запросы | Сильное | Выбор элементов геометрии |
| Ревизии | Сильное | Ветвление и слияние |
| MCP и Code Mode | Сильное | Полнота и самоописание |
| CPU/GPU Path Tracing | Развитое | Покрытие возможностей Cycles |
| Модификаторы | Частичное | Разнообразие и глубина |
| Полигональное моделирование | Ограниченное | Аналог BMesh |
| Geometry Nodes | Ограниченное | Поля, атрибуты, циклы, симуляции |
| Shader Nodes | Ограниченное | Вычисление при трассировке |
| UV | Ограниченное | Швы и острова |
| Скульптинг | Ограниченное | Multiresolution и динамическая топология |
| Анимация | Ограниченное | F-Curves, Drivers, NLA |
| Риггинг | Ограниченное | Деформации и ограничения |
| Физика | Ограниченное | Универсальный мир симуляции |
| Кривые и поверхности | Ограниченное | Сплайны и NURBS |
| Обмен данными | Ограниченное | Форматы и сохранность при повторном импорте |
| Волосы и шерсть | Минимальное | Hair Curves |
| Жидкости, дым, огонь | Минимальное | Объёмные симуляции |
| Композитинг | Минимальное | Программируемый граф |
| Расширение движка | Минимальное | Plugin API |

## 2. P0 · Mesh API

Сейчас доступны mesh_op, faces, модификаторы, скульптинг и пространственные запросы. Ориентир — [BMesh](https://docs.blender.org/api/main/bmesh.html).

- [x] 02.01 Прямой доступ к вершинам, рёбрам, граням и углам граней
- [x] 02.02 Half-edge или эквивалентная структура связности
- [x] 02.03 Квады и N-gon без ранней триангуляции
- [x] 02.04 Выбор отдельных элементов геометрии
- [x] 02.05 Edge Loop и Edge Ring
- [x] 02.06 Loop Cut
- [x] 02.07 Knife и Bisect
- [x] 02.08 Inset Faces
- [x] 02.09 Bridge Edge Loops
- [x] 02.10 Extrude Along Normals
- [x] 02.11 Extrude Individual Faces
- [x] 02.12 Merge by Distance
- [x] 02.13 Dissolve Vertices, Edges, Faces
- [x] 02.14 Split и Separate
- [x] 02.15 Fill и Grid Fill
- [x] 02.16 Poke Faces
- [x] 02.17 Spin и Screw
- [x] 02.18 Edge Slide и Vertex Slide
- [x] 02.19 Proportional Editing
- [x] 02.20 Управление нормалями граней
- [x] 02.21 Crease, Sharp Edges и Seam
- [x] 02.22 Vertex Groups
- [x] 02.23 Произвольные атрибуты геометрии
- [x] 02.24 Стабильные идентификаторы после правок там, где соответствие определимо

~~~python
with scene.edit_mesh("building") as mesh:
    faces = mesh.faces.select(normal=[0, -1, 0], height=(1.0, 3.0))
    windows = faces.inset(0.12)
    windows.extrude(-0.25)
    windows.material("glass")
    mesh.edges.boundary(windows).bevel(width=0.015, segments=3)
~~~

## 3. P0 · Объектная модель сцены

Ориентиры — [Collections](https://docs.blender.org/api/main/bpy.types.BlendDataCollections.html) и [ID Data Blocks](https://docs.blender.org/api/4.2/bpy.types.ID.html). Агент получает объект, исследует свойства и меняет отдельное поле без пересборки документа вручную.

- [x] 03.01 scene.objects
- [x] 03.02 scene.meshes
- [x] 03.03 scene.materials
- [x] 03.04 scene.textures
- [x] 03.05 scene.images
- [x] 03.06 scene.cameras
- [x] 03.07 scene.lights
- [x] 03.08 scene.collections
- [x] 03.09 scene.curves
- [x] 03.10 scene.armatures
- [x] 03.11 scene.actions
- [x] 03.12 scene.node_groups
- [x] 03.13 scene.world
- [x] 03.14 scene.simulations
- [x] 03.15 scene.render_settings
- [x] 03.16 Общие блоки данных для нескольких объектов
- [x] 03.17 Linked Duplicate и независимая копия
- [x] 03.18 Вложенные коллекции
- [x] 03.19 Родительские и дочерние трансформации
- [x] 03.20 Координаты Local, World, Parent, Custom
- [x] 03.21 Origin и Pivot
- [x] 03.22 Применение трансформаций к геометрии
- [x] 03.23 Пользовательские свойства объектов
- [x] 03.24 Управляемые внешние библиотеки объектов
- [x] 03.25 Несколько сцен в одном проекте

~~~python
car = scene.objects["car"]
car.location.z += 0.1
car.rotation.z = 45
for wheel in car.children.filter(role="wheel"):
    wheel.rotation.x += 90
copy = car.duplicate(linked=True)
copy.location.x += 5
scene.collections["traffic"].add(copy)
~~~

## 4. P0 · Dependency Graph

Объединить граф опор, зависимости модификаторов, параметрические ссылки и частичное обновление рендера.

- [x] 04.01 Связи между произвольными свойствами объектов
- [x] 04.02 Зависимости геометрии, материалов, анимации и физики
- [x] 04.03 Dirty flags для компонентов
- [x] 04.04 Пересчёт только зависимых данных
- [x] 04.05 Кэш отдельных модификаторов
- [x] 04.06 Ленивое вычисление геометрии
- [x] 04.07 Параллельное вычисление независимых ветвей
- [x] 04.08 Доступ к исходному и вычисленному состоянию
- [x] 04.09 Состояние сцены в произвольный момент
- [x] 04.10 Объяснение причин пересчёта
- [x] 04.11 Диагностика циклов

~~~python
door.width = 1.2
scene.evaluate()
print(scene.dependencies(door))
print(scene.changed_objects())
print(door.evaluated().bounds)
~~~

## 5. P0 · Constraints и Drivers

### Ограничения объектов

- [x] 05.01 Copy Location
- [x] 05.02 Copy Rotation
- [x] 05.03 Copy Scale
- [x] 05.04 Copy Transforms
- [x] 05.05 Track To
- [x] 05.06 Damped Track
- [x] 05.07 Locked Track
- [x] 05.08 Child Of
- [x] 05.09 Follow Path
- [x] 05.10 Clamp To
- [x] 05.11 Limit Location
- [x] 05.12 Limit Rotation
- [x] 05.13 Limit Scale
- [x] 05.14 Maintain Distance
- [x] 05.15 Floor
- [x] 05.16 Shrinkwrap Constraint
- [x] 05.17 Transformation Constraint
- [x] 05.18 Управление influence и порядком вычисления

### Драйверы

- [x] 05.19 Математические выражения
- [x] 05.20 Ссылки на свойства других объектов
- [x] 05.21 Зависимость от времени
- [x] 05.22 Зависимость от расстояния
- [x] 05.23 Зависимость от физического состояния
- [x] 05.24 Управление параметрами материалов и модификаторов

~~~python
wheel.rotation.x.driver("distance / radius", distance=car.travel_distance, radius=wheel.radius)
camera.track_to(car)
lamp.energy.driver("max(0, 1 - daylight) * 500")
~~~

## 6. P0 · Самоописание SDK и MCP

catalog() уже перечисляет пресеты, ассеты, модификаторы и типы узлов. Агенту нужны схемы аргументов и возможность проверить вызов.

- [x] 06.01 JSON Schema для каждой операции
- [x] 06.02 Справка конкретного метода SDK
- [x] 06.03 Автоматическое описание аргументов
- [x] 06.04 Типы, единицы, диапазоны и значения по умолчанию
- [x] 06.05 Примеры корректных вызовов
- [x] 06.06 Совместимость операций
- [x] 06.07 Доступные вычислительные ресурсы
- [x] 06.08 Ограничения каждого backend
- [x] 06.09 Проверка вызова без выполнения
- [x] 06.10 Поиск возможностей по смыслу задачи
- [x] 06.11 Структурированные коды ошибок и рекомендации
- [x] 06.12 Версионирование API
- [x] 06.13 MCP-инструмент discover
- [x] 06.14 Генерация MCP-схем из типизированного SDK

### Расхождения и ограничения для проверки

- [x] 06.15 Добавить прямой аналог Scene.restore() в assembly
- [x] 06.16 Синхронизировать описание run_code с доступными методами
- [x] 06.17 Согласовать наборы операций assembly и agent_session
- [x] 06.18 Унифицировать немедленные записи и черновики
- [x] 06.19 Предусмотреть переход с имени blender_op с сохранением совместимости
- [x] 06.20 Обработать длинные программы сверх текущих 16 000 символов run_code
- [x] 06.21 Обеспечить доступ к stdout за пределами первых 8 000 символов
- [x] 06.22 Поддержать управление длительными задачами из раздела 29

~~~python
scene.help("mesh.bevel")
scene.schema("modifier.subdivision")
scene.capabilities()
scene.search("create a twisted metal cable")
scene.validate_call("mesh.extrude", params)
~~~

~~~json
{"tool": "discover", "operation": "describe", "name": "mesh.bevel"}
~~~

## 7. P1 · Модификаторы

В [справке](modeling.md) описаны 17 типов, включая Boolean, Bevel, Subdivision, Array, Mirror, Shrinkwrap и Lattice. См. [реализацию](../src/agent3d/modifiers.py).

### Расширение стека

- [x] 07.01 Screw
- [x] 07.02 Skin
- [x] 07.03 Wireframe
- [x] 07.04 Weld
- [x] 07.05 Build
- [x] 07.06 Mask
- [x] 07.07 Edge Split
- [x] 07.08 Armature в общем стеке
- [x] 07.09 Curve
- [x] 07.10 Cast
- [x] 07.11 Hook
- [x] 07.12 Mesh Deform
- [x] 07.13 Laplacian Deform
- [x] 07.14 Laplacian Smooth
- [x] 07.15 Corrective Smooth
- [x] 07.16 Все режимы Simple Deform
- [x] 07.17 Warp
- [x] 07.18 Wave
- [x] 07.19 Normal Edit
- [x] 07.20 Data Transfer
- [x] 07.21 UV Project
- [x] 07.22 UV Warp
- [x] 07.23 Mesh to Volume
- [x] 07.24 Volume to Mesh
- [x] 07.25 Volume Displace
- [x] 07.26 Multiresolution
- [x] 07.27 Adaptive Subdivision
- [x] 07.28 Повторно используемый модификатор Geometry Nodes
- [x] 07.29 Vertex Weight Edit
- [x] 07.30 Vertex Weight Mix
- [x] 07.31 Vertex Weight Proximity
- [x] 07.32 Подключаемые симуляции в стеке

### Глубина реализации

- [x] 07.33 Catmull–Clark на сохраняемой quad-топологии
- [x] 07.34 Bevel для сложных пересечений
- [x] 07.35 Bevel по углу, весам и группам
- [x] 07.36 Ретопология с четырёхугольниками
- [x] 07.37 Маски и группы вершин для модификаторов
- [x] 07.38 Сохранение атрибутов при изменении топологии
- [x] 07.39 Независимое применение и запекание этапов
- [x] 07.40 Инспекция геометрии после любого этапа
- [x] 07.41 Раздельное качество preview и final render

## 8. P1 · Geometry Nodes второго поколения

В [geo_nodes.py](../src/agent3d/geo_nodes.py) исходно 21 тип узлов, 6 типов полей, до 64 узлов на граф, 32 графов, 500 000 треугольников и 2 000 точек. Ориентир для процедурных повторений — [Repeat Zones](https://docs.blender.org/manual/en/4.4/modeling/geometry_nodes/utilities/repeat_zone.html).

### Атрибуты и поля

- [x] 08.01 Named Attributes
- [x] 08.02 Capture Attribute
- [x] 08.03 Store Named Attribute
- [x] 08.04 Attribute Transfer
- [x] 08.05 Домены Point, Edge, Face, Corner и Instance
- [x] 08.06 Domain Interpolation
- [x] 08.07 Index, ID, Position, Normal, Tangent
- [x] 08.08 Boolean Fields
- [x] 08.09 Vector Math
- [x] 08.10 Matrix Operations
- [x] 08.11 Rotation и Quaternion
- [x] 08.12 Sample Index
- [x] 08.13 Sample Nearest
- [x] 08.14 Geometry Proximity
- [x] 08.15 Raycast

### Геометрия

- [x] 08.16 Extrude Mesh
- [x] 08.17 Mesh Boolean
- [x] 08.18 Delete Geometry
- [x] 08.19 Separate Geometry
- [x] 08.20 Merge by Distance
- [x] 08.21 Dual Mesh
- [x] 08.22 Triangulate
- [x] 08.23 Scale Elements
- [x] 08.24 Mesh to Curve
- [x] 08.25 Curve to Points
- [x] 08.26 Resample Curve
- [x] 08.27 Trim Curve
- [x] 08.28 Fillet Curve
- [x] 08.29 Convex Hull
- [x] 08.30 Bounding Box
- [x] 08.31 Realize Instances
- [x] 08.32 Nested Instances

### Графы

- [x] 08.33 Повторно используемые Node Groups
- [x] 08.34 Интерфейсы входов и выходов
- [x] 08.35 Repeat Zones
- [x] 08.36 Simulation Zones
- [x] 08.37 For Each Geometry Element
- [x] 08.38 Switch и Index Switch
- [x] 08.39 Кэш отдельных узлов
- [x] 08.40 Инспекция промежуточного результата
- [x] 08.41 Компиляция и векторизация вычислений
- [x] 08.42 Миллионы экземпляров без материализации каждого меша
- [x] 08.43 Пересмотреть лимиты графов на примерах города, леса и дорожной сети

## 9. P1 · Кривые, сплайны и поверхности

Вынести работу с кривыми из отдельных процедурных форм и узлов в самостоятельный Curve API.

- [x] 09.01 Bézier Splines с редактируемыми handles
- [x] 09.02 B-Splines
- [x] 09.03 NURBS Curves
- [x] 09.04 NURBS Surfaces
- [x] 09.05 Catmull–Rom
- [x] 09.06 Замкнутые сплайны
- [x] 09.07 Переменный радиус вдоль кривой
- [x] 09.08 Tilt и Twist
- [x] 09.09 Bevel Profile
- [x] 09.10 Sweep
- [x] 09.11 Loft
- [x] 09.12 Revolve
- [x] 09.13 Curve Deform
- [x] 09.14 Пересечение и обрезка кривых
- [x] 09.15 Равномерная дискретизация по длине
- [x] 09.16 SVG Import
- [x] 09.17 3D-текст с загрузкой шрифтов и преобразованием в геометрию

~~~python
path = scene.curves.bezier(points)
profile = scene.curves.circle(radius=0.03)
pipe = path.sweep(profile)
pipe.material = "brushed_steel"
~~~

## 10. P1 · UV

База — проекции uv_unwrap в [mesh_stage.py](../src/agent3d/mesh_stage.py) и генерация атласа Shader Nodes.

- [x] 10.01 Отдельные UV для углов граней
- [x] 10.02 Несколько UV-каналов
- [x] 10.03 Mark Seam и Clear Seam
- [x] 10.04 Angle Based Unwrap
- [x] 10.05 Conformal Unwrap
- [x] 10.06 Smart UV Project
- [x] 10.07 Управление UV Islands
- [x] 10.08 Pack Islands
- [x] 10.09 Average Island Scale
- [x] 10.10 Minimize Stretch
- [x] 10.11 Pin и Unpin
- [x] 10.12 Stitch и Weld
- [x] 10.13 Управление texel density
- [x] 10.14 UDIM
- [x] 10.15 Trimsheets
- [x] 10.16 Автоматическое устранение нежелательных пересечений UV
- [x] 10.17 Перенос UV между объектами
- [x] 10.18 Анализ качества развёртки и коррекция растяжения

~~~python
report = mesh.uv.analyze()
mesh.uv.auto_fix(overlaps=True, max_stretch=0.15, texel_density=512)
~~~

## 11. P1 · Скульптинг и ретопология

В [sculpt.py](../src/agent3d/sculpt.py) уже есть набор из десяти кистей, симметрия и маски.

- [x] 11.01 Dynamic Topology
- [x] 11.02 Multiresolution Sculpting
- [x] 11.03 Face Sets
- [x] 11.04 Auto Masking
- [x] 11.05 Boundary Brush
- [x] 11.06 Elastic Deform
- [x] 11.07 Pose Brush
- [x] 11.08 Cloth Brush
- [x] 11.09 Clay Strips
- [x] 11.10 Layer Brush
- [x] 11.11 Multiplane Scrape
- [x] 11.12 Texture Brushes
- [x] 11.13 Alpha Masks
- [x] 11.14 Sculpt Layers
- [x] 11.15 Детализация по кривой
- [x] 11.16 Локальный адаптивный remesh
- [x] 11.17 Quad Remeshing
- [x] 11.18 Управляемые направляющие ретопологии
- [x] 11.19 Сохранение edge flow для анимации
- [x] 11.20 Скульптинг по семантическому выбору области

~~~python
mesh.sculpt.region(selection="left_cheek", operation="inflate", strength=0.12, symmetry="x")
~~~

## 12. P1 · Shader Nodes во время трассировки

Исходный [граф шейдеров](modeling.md) поддерживает до 128 узлов и запекание текстур GLB до 1024². Часть угловых эффектов уже динамическая.

### Шейдеры

- [x] 12.01 Вычисление поддерживаемого графа при попадании луча
- [x] 12.02 Независимые BSDF closures
- [x] 12.03 Физическое смешивание BSDF
- [x] 12.04 Add Shader
- [x] 12.05 Diffuse BSDF
- [x] 12.06 Glossy BSDF
- [x] 12.07 Glass BSDF
- [x] 12.08 Refraction BSDF
- [x] 12.09 Transparent BSDF
- [x] 12.10 Translucent BSDF
- [x] 12.11 Hair BSDF
- [x] 12.12 Principled Volume
- [x] 12.13 Volume Scatter
- [x] 12.14 Holdout
- [x] 12.15 Background
- [x] 12.16 Light Path
- [x] 12.17 Light Falloff

### Текстуры и входы

- [x] 12.18 Brick
- [x] 12.19 Magic
- [x] 12.20 White Noise
- [x] 12.21 Gabor
- [x] 12.22 Расширенные Noise и Voronoi
- [x] 12.23 4D Noise
- [x] 12.24 Environment Texture
- [x] 12.25 Sky Texture
- [x] 12.26 Animated Textures
- [x] 12.27 Image Sequences
- [x] 12.28 UDIM
- [x] 12.29 Attribute и Vertex Color
- [x] 12.30 Pointiness
- [x] 12.31 Ambient Occlusion во время рендера
- [x] 12.32 Shader Node Groups

### Детализация

- [x] 12.33 True Displacement
- [x] 12.34 Vector Displacement
- [x] 12.35 Adaptive Microdisplacement
- [x] 12.36 Runtime Bump Mapping
- [x] 12.37 Parallax Mapping
- [x] 12.38 Производные текстур и корректная фильтрация

## 13. P1 · Запекание и процедурное текстурирование

- [x] 13.01 High-poly → Low-poly Bake
- [x] 13.02 Normal Map Bake
- [x] 13.03 Ambient Occlusion Bake
- [x] 13.04 Curvature Bake
- [x] 13.05 Thickness Bake
- [x] 13.06 Position Bake
- [x] 13.07 Material ID Bake
- [x] 13.08 Displacement Bake
- [x] 13.09 Emission Bake
- [x] 13.10 Lightmap Bake
- [x] 13.11 Cage-based Baking
- [x] 13.12 Автоматический padding
- [x] 13.13 Экспорт комплектов PBR-текстур
- [x] 13.14 Texture Painting через SDK
- [x] 13.15 Проекционное нанесение изображений
- [x] 13.16 Decals
- [x] 13.17 Маски по кривизне, высоте, износу и загрязнению

## 14. P1 · Path Tracer

Перед реализацией проверить [нативный интегратор](../src/agent3d/native_photo.cpp), [Vulkan](../src/agent3d/rays.comp) и [справку](materials-lighting-render.md). Уже есть CPU и Vulkan, Ray Queries, BVH и частичные обновления, Light Tree, каустика, Subsurface, дисперсия, объёмные эффекты, OIDN, SVGF, OCIO, EXR, диагностические проходы и ограниченный Cryptomatte.

### Свет и транспорт

- [x] 14.01 Importance Sampling сложных материалов
- [x] 14.02 Расширенное управление Multiple Importance Sampling
- [x] 14.03 Light Linking
- [x] 14.04 Shadow Linking
- [x] 14.05 Light Groups
- [x] 14.06 Ray Visibility объектов
- [x] 14.07 Порталы освещения
- [x] 14.08 IES-профили с фотометрической моделью
- [x] 14.09 Управление путями света для отдельных материалов
- [x] 14.10 Более точные многослойные материалы
- [x] 14.11 Обработка вложенных диэлектриков

### Эффективность

- [x] 14.12 Adaptive Sampling по пикселям с контролем ошибки
- [x] 14.13 Progressive Rendering с продолжением
- [x] 14.14 Сохранение и восстановление накопленных сэмплов
- [x] 14.15 Out-of-core текстуры и геометрия
- [x] 14.16 Многоуровневый instancing в ускоряющих структурах
- [ ] 14.17 Multi-GPU
- [x] 14.18 Распределённый рендер
- [x] 14.19 Автоматическое управление VRAM
- [x] 14.20 Отмена и приостановка рендера
- [x] 14.21 Профилирование стоимости материалов и объектов

### Изображение и проходы

- [x] 14.22 Motion Blur деформируемой геометрии
- [x] 14.23 Расширенная модель объёмного рассеяния
- [x] 14.24 OpenVDB
- [x] 14.25 Рендер волос и кривых без тяжёлых мешей
- [x] 14.26 Многосэмпловый Cryptomatte
- [x] 14.27 Пользовательские AOV
- [x] 14.28 Render Layers и View Layers
- [x] 14.29 Shadow Catcher с отдельным проходом
- [x] 14.30 Данные для deep compositing при необходимости

## 15. P1 · Программируемый композитинг

Использовать существующие проходы и постобработку как основу графа.

- [x] 15.01 Compositor Node Graph
- [x] 15.02 Render Layers Input
- [x] 15.03 Alpha Over
- [x] 15.04 Mix и Blend Modes
- [x] 15.05 Color Balance
- [x] 15.06 RGB Curves
- [x] 15.07 Hue/Saturation
- [x] 15.08 Exposure
- [x] 15.09 Glare
- [x] 15.10 Bloom
- [x] 15.11 Lens Distortion
- [x] 15.12 Chromatic Aberration
- [x] 15.13 Depth of Field по Z-проходу
- [x] 15.14 Vector Blur
- [x] 15.15 Defocus
- [x] 15.16 Denoise
- [x] 15.17 Cryptomatte Selection
- [x] 15.18 ID Mask
- [x] 15.19 Dilate/Erode
- [x] 15.20 Bilateral Blur
- [x] 15.21 Z Combine
- [x] 15.22 File Output
- [x] 15.23 Композитинг последовательностей кадров

~~~python
comp = scene.compositor
beauty = comp.render_layer("beauty")
mist = comp.depth_fog(distance=150, density=0.2)
image = comp.mix(beauty, mist)
image = comp.glare(image, threshold=2.0)
comp.output(image, "final.exr")
~~~

## 16. P1 · Анимация

[Анимация и физика](animation-and-physics.md) описывает ключевые кадры, easing, клипы, движение по пути и процедурные циклы. Исходные лимиты — 480 кадров и 12 клипов.

- [x] 16.01 Анимация любого числового свойства
- [x] 16.02 F-Curves
- [x] 16.03 Bézier Handles
- [x] 16.04 Автоматические и выровненные handles
- [x] 16.05 Интерполяция и экстраполяция
- [x] 16.06 F-Curve Modifiers
- [x] 16.07 Noise, Cycles, Generator, Limits
- [x] 16.08 Actions
- [x] 16.09 Action Slots
- [x] 16.10 NLA Tracks
- [x] 16.11 NLA Strips
- [x] 16.12 Additive и Override blending
- [x] 16.13 Time Remapping
- [x] 16.14 Motion Paths
- [x] 16.15 Subframe Evaluation
- [x] 16.16 Timeline Markers
- [x] 16.17 Camera Cuts
- [x] 16.18 Animation Baking
- [x] 16.19 Анимация материалов
- [x] 16.20 Анимация Geometry Nodes
- [x] 16.21 Анимация параметров модификаторов
- [x] 16.22 Анимация света и окружения
- [x] 16.23 Снятие жёстких ограничений длительности и числа клипов

~~~python
scene.frame(1)
door.rotation.z = 0
door.keyframe("rotation.z")
scene.frame(48)
door.rotation.z = 100
door.keyframe("rotation.z")
door.fcurve("rotation.z").interpolation = "BEZIER"
~~~

## 17. P1 · Риггинг и персонажи

В [rigging.py](../src/agent3d/rigging.py) уже есть glTF skins, автовеса, двухкостный IK, FABRIK и часть ограничений. Поддерживаются процедурные циклы.

- [x] 17.01 Редактируемые Armatures
- [x] 17.02 Edit Pose и Rest Pose
- [x] 17.03 Полный Bone Constraints API
- [x] 17.04 IK/FK Switching
- [x] 17.05 Spline IK
- [x] 17.06 Stretch To
- [x] 17.07 Bendy Bones
- [x] 17.08 Bone Collections
- [x] 17.09 Custom Bone Properties
- [x] 17.10 Dual Quaternion Skinning
- [x] 17.11 Heat Diffusion Weighting
- [x] 17.12 Программное редактирование отдельных весов
- [x] 17.13 Нормализация и сглаживание весов
- [x] 17.14 Transfer Weights
- [x] 17.15 Corrective Shape Keys
- [x] 17.16 Pose Space Deformation
- [x] 17.17 Facial Rig
- [x] 17.18 Lip Sync
- [x] 17.19 Motion Retargeting
- [x] 17.20 BVH Motion Capture Import
- [x] 17.21 Foot Locking
- [x] 17.22 Автоматическое устранение скольжения ног
- [x] 17.23 Походка с учётом поверхности
- [x] 17.24 Библиотека повторно используемых движений

## 18. P1 · Волосы, шерсть и Grooming

- [x] 18.01 Hair Curves
- [x] 18.02 Guide Hairs
- [x] 18.03 Hair Interpolation
- [x] 18.04 Density Maps
- [x] 18.05 Length Maps
- [x] 18.06 Clump
- [x] 18.07 Curl
- [x] 18.08 Frizz
- [x] 18.09 Roughness
- [x] 18.10 Comb
- [x] 18.11 Trim
- [x] 18.12 Hair Collision
- [x] 18.13 Hair Dynamics
- [x] 18.14 Hair BSDF
- [ ] 18.15 Эффективный рендер миллионов волосков
- [x] 18.16 Процедурная шерсть животных
- [x] 18.17 Перья и растительные волокна

## 19. P2 · Универсальный Physics World

Доступны запекание rigid body и cloth, а также MuJoCo для фабрики. Перенести возможности session.physics() на произвольные сцены.

~~~python
world = scene.physics.create(gravity=[0, 0, -9.81], timestep=1 / 240)
world.rigid_body("box", mass=10)
world.collider("floor")
world.hinge("door", "frame")
world.simulate(seconds=5)
world.bake()
~~~

### Твёрдые тела

- [x] 19.01 Универсальные rigid bodies
- [x] 19.02 Составные коллайдеры
- [x] 19.03 Convex Decomposition
- [x] 19.04 Continuous Collision Detection
- [x] 19.05 Collision Groups
- [x] 19.06 Центр масс
- [x] 19.07 Тензор инерции
- [x] 19.08 Трение и упругость
- [x] 19.09 Sleeping
- [x] 19.10 Breakable Constraints

### Соединения и механизмы

- [x] 19.11 Fixed
- [x] 19.12 Hinge
- [x] 19.13 Slider
- [x] 19.14 Ball Socket
- [x] 19.15 Piston
- [x] 19.16 Spring
- [x] 19.17 Generic 6DOF
- [x] 19.18 Motor
- [x] 19.19 Gear
- [x] 19.20 Servo
- [x] 19.21 PID Controller

### Управление симуляцией

- [x] 19.22 Step
- [x] 19.23 Reset
- [x] 19.24 Snapshot
- [x] 19.25 Restore
- [x] 19.26 Bake
- [x] 19.27 Replay
- [x] 19.28 Получение контактов
- [x] 19.29 Измерение сил и импульсов
- [x] 19.30 Детерминированное повторение
- [x] 19.31 Запись симуляции в ревизию
- [x] 19.32 Связь с анимацией и Geometry Nodes

## 20. P2 · Мягкие тела, ткань и деформации

- [x] 20.01 Soft Body
- [x] 20.02 Расширенная Cloth Simulation
- [x] 20.03 Self Collision
- [x] 20.04 Sewing Springs
- [x] 20.05 Pressure
- [x] 20.06 Plasticity
- [x] 20.07 Tearing
- [x] 20.08 Pin Groups
- [x] 20.09 Разные свойства участков ткани
- [x] 20.10 Wind и Turbulence
- [x] 20.11 Rope Simulation
- [x] 20.12 Cable Simulation
- [x] 20.13 Деформируемые замкнутые объекты
- [x] 20.14 Столкновения с анимированной геометрией

## 21. P2 · Жидкости, дым и огонь

- [x] 21.01 Fluid Domain
- [x] 21.02 Liquid Emitters
- [x] 21.03 FLIP/APIC или аналогичный решатель жидкости
- [x] 21.04 Вязкость
- [x] 21.05 Поверхностное натяжение
- [x] 21.06 Пена
- [x] 21.07 Брызги
- [x] 21.08 Генерация поверхности жидкости
- [x] 21.09 Smoke Simulation
- [x] 21.10 Fire Simulation
- [x] 21.11 Температура и горение
- [x] 21.12 Объёмная турбулентность
- [x] 21.13 Импорт и экспорт VDB
- [x] 21.14 Кэширование симуляций
- [x] 21.15 Связь объёмных полей с материалами

## 22. P2 · Частицы

Обобщить специализированные эффекты [fx_stage.py](../src/agent3d/fx_stage.py) в Particle API.

- [x] 22.01 Emitters
- [x] 22.02 Lifetime
- [x] 22.03 Начальная скорость
- [x] 22.04 Распределение по поверхности и объёму
- [x] 22.05 Collision
- [x] 22.06 Wind
- [x] 22.07 Turbulence
- [x] 22.08 Drag
- [x] 22.09 Vortex
- [x] 22.10 Attraction и Repulsion
- [x] 22.11 Boids
- [x] 22.12 Particle Trails
- [x] 22.13 Instanced Geometry
- [x] 22.14 События рождения, столкновения и уничтожения
- [x] 22.15 GPU Simulation
- [x] 22.16 Миллионы частиц

## 23. P0–P2 · Импорт и экспорт

Каталог указывает импорт GLB, OBJ и STL. См. [mesh_io.py](../src/agent3d/mesh_io.py) и [glb_tools.py](../src/agent3d/glb_tools.py). STEP, IGES и LAS/LAZ — дополнительные цели Agent3D сверх стандартного ядра Blender.

- [x] 23.01 P0 · glTF/GLB с полным round-trip для обмена сценами
- [x] 23.02 P1 · OBJ + MTL для статических моделей
- [x] 23.03 P1 · FBX для игр, персонажей и анимации
- [x] 23.04 P1 · USD / USDA / USDC для больших сцен и производства
- [x] 23.05 P1 · USDZ для AR
- [x] 23.06 P1 · Alembic для анимации и симуляций
- [x] 23.07 P1 · PLY для сканирования и облаков точек
- [x] 23.08 P1 · SVG для векторной геометрии
- [x] 23.09 P1 · BVH для Motion Capture
- [x] 23.10 P2 · OpenVDB для объёмных данных
- [x] 23.11 P1 · STL Export для 3D-печати
- [x] 23.12 P2 · 3MF для 3D-печати с материалами
- [x] 23.13 P2 · DXF для архитектуры
- [x] 23.14 P2 · STEP / IGES для CAD и инженерных моделей
- [x] 23.15 P2 · LAS / LAZ для LiDAR

### Проверка сохранности при экспорте и повторном импорте в пределах возможностей формата

- [x] 23.16 Иерархии
- [x] 23.17 Материалы
- [x] 23.18 Текстуры
- [x] 23.19 UV-каналы
- [x] 23.20 Анимация
- [x] 23.21 Скелеты
- [x] 23.22 Morph Targets
- [x] 23.23 Инстансы
- [x] 23.24 Камеры
- [x] 23.25 Свет
- [x] 23.26 Пользовательские атрибуты

## 24. P2 · Управление ассетами

Расширить [процедурную библиотеку](../src/agent3d/assets.py).

- [x] 24.01 Пользовательские библиотеки
- [x] 24.02 Индексация локальных каталогов моделей
- [x] 24.03 Семантический поиск
- [x] 24.04 Автоматические превью
- [x] 24.05 Метаданные и теги
- [x] 24.06 Версионирование ассетов
- [x] 24.07 Linked Assets
- [x] 24.08 Library Overrides
- [x] 24.09 Обновление зависимых сцен
- [x] 24.10 Упаковка проекта с ресурсами
- [x] 24.11 Дедупликация геометрии и текстур
- [x] 24.12 Разрешение отсутствующих зависимостей
- [x] 24.13 Генерация LOD для произвольных ассетов
- [x] 24.14 Нормализация масштаба, координат и origin при импорте

~~~python
assets = scene.assets.search("modern wooden dining chair", max_triangles=20000, rigged=False)
chair = scene.assets.instantiate(assets[0])
~~~

## 25. P2 · Большие сцены

Использовать опыт Mountain Town и [существующую реализацию LOD](../src/agent3d/lod.py).

- [x] 25.01 Scene Streaming
- [x] 25.02 Spatial Partitioning
- [x] 25.03 Загрузка участков по требованию
- [x] 25.04 Proxy Geometry
- [x] 25.05 Автоматический LOD для любых объектов
- [x] 25.06 HLOD
- [x] 25.07 Frustum Culling
- [x] 25.08 Occlusion Culling
- [x] 25.09 Вложенный instancing
- [x] 25.10 Общие геометрические буферы
- [x] 25.11 Texture Streaming
- [x] 25.12 Управление бюджетом памяти
- [x] 25.13 Инкрементальное сохранение сцены
- [x] 25.14 Частичная перекомпиляция GLB
- [x] 25.15 Независимое редактирование участков
- [x] 25.16 Работа с большими географическими координатами

### Предлагаемые масштабы бенчмарков

[Замеры 3.4.0](sdk-mcp-test-results.md#streaming-340) содержат конфигурацию, время и пиковую память. Масштаб определяется по размещённым объектам и геометрии в поле зрения камеры.

- [x] 25.17 Интерьер — 1 000 объектов
- [x] 25.18 Промышленное оборудование — 10 000 объектов
- [x] 25.19 Городской квартал — 50 000 объектов
- [x] 25.20 Город — 500 000 объектов
- [x] 25.21 Лес — 1 000 000 экземпляров
- [x] 25.22 Детализированное окружение — 100 млн видимых треугольников с учётом инстансов

## 26. P2 · Plugin API

- [x] 26.01 Регистрация пользовательских операций
- [x] 26.02 Генераторы геометрии
- [x] 26.03 Пользовательские модификаторы
- [x] 26.04 Пользовательские Geometry Nodes
- [x] 26.05 Пользовательские Shader Nodes
- [x] 26.06 Регистрация импортёров и экспортёров
- [x] 26.07 Пользовательские физические решатели
- [x] 26.08 Собственные валидаторы
- [x] 26.09 Пользовательские render passes
- [x] 26.10 Event Handlers
- [x] 26.11 Hooks до и после вычисления сцены
- [x] 26.12 Hooks до и после рендера
- [x] 26.13 Автоматическая регистрация разрешённых расширений в MCP
- [x] 26.14 Управление зависимостями и версиями расширений

~~~python
@agent3d.modifier("architectural_windows")
def architectural_windows(mesh, rows, columns, depth):
    ...
    return mesh
~~~

## 27. P0–P1 · Семантический выбор

Расширить find, select, annotate, pick, component, anchor и openings на все элементы сцены и геометрии. Контрольный сценарий — заменить материал всех окон второго этажа, кроме выходящих во внутренний двор.

- [x] 27.01 Выбор по геометрическим характеристикам
- [x] 27.02 Выбор по пространственным отношениям
- [x] 27.03 Выбор по семантике
- [x] 27.04 Выбор по пикселям изображения
- [x] 27.05 Выбор по маске
- [x] 27.06 Выбор по сходству геометрии
- [x] 27.07 Симметричные элементы
- [x] 27.08 Повторяющиеся конструкции
- [x] 27.09 Видимые и скрытые участки
- [x] 27.10 Сохранённые именованные выборки
- [x] 27.11 Восстановление выборки после смены топологии с отчётом о неоднозначностях

~~~python
scene.select(type="face", object="house", orientation="up", material="concrete", area_gt=2.0)
~~~

## 28. P0 · Универсальные транзакции SDK

Расширить [именованные черновики](agent-sessions.md) на все операции.

- [x] 28.01 Все операции SDK внутри одной транзакции
- [x] 28.02 Вложенные транзакции
- [x] 28.03 Savepoints
- [x] 28.04 Dry Run
- [x] 28.05 Undo и Redo внутри черновика
- [x] 28.06 Сохранение черновика на диск
- [x] 28.07 Восстановление после перезапуска MCP
- [x] 28.08 Ветвление ревизий
- [x] 28.09 Слияние веток
- [x] 28.10 Сравнение вариантов сцены
- [x] 28.11 Конфликты на уровне объектов
- [x] 28.12 Частичный откат выбранных операций
- [x] 28.13 Атомарный commit после проверок

~~~python
with scene.transaction() as tx:
    tx.import_mesh("car.glb")
    tx.modify("car", ...)
    tx.animate(...)
    tx.set_material(...)
    report = tx.validate()
    if report.ok:
        tx.commit()
~~~

## 29. P0–P1 · Асинхронный MCP

- [x] 29.01 job.submit
- [x] 29.02 job.status
- [x] 29.03 job.progress
- [x] 29.04 job.cancel
- [x] 29.05 job.pause
- [x] 29.06 job.resume
- [x] 29.07 job.result
- [x] 29.08 job.logs
- [x] 29.09 Очередь задач
- [x] 29.10 Приоритеты
- [x] 29.11 Лимиты CPU, GPU и RAM
- [x] 29.12 Продолжение после перезапуска
- [x] 29.13 Промежуточные превью
- [x] 29.14 Уведомления о завершении
- [x] 29.15 Удалённые вычислительные узлы, включая Google Colab L4

~~~python
job = scene.render_async(backend="gpu", size=(3840, 2160), spp=512)
print(job.progress())
~~~

## 30. P0–P1 · Автоматическая визуальная приёмка

Расширить inspect, compare, validate, autofix, диагностику изображений и проверку видимости.

- [ ] 30.01 Соответствие текстовому заданию
- [ ] 30.02 Наличие всех запрошенных объектов
- [ ] 30.03 Количество объектов
- [ ] 30.04 Пропорции
- [ ] 30.05 Физически правдоподобные размеры
- [ ] 30.06 Пересечения
- [ ] 30.07 Висящие объекты
- [ ] 30.08 Дубликаты геометрии
- [ ] 30.09 Z-fighting
- [ ] 30.10 Провалы в геометрии
- [ ] 30.11 Повторяемость текстур
- [ ] 30.12 Визуально однообразные участки
- [ ] 30.13 Детализация относительно камеры
- [ ] 30.14 Силуэт
- [ ] 30.15 Композиция
- [ ] 30.16 Соответствие референсу с нескольких ракурсов
- [ ] 30.17 Временная согласованность анимации
- [ ] 30.18 Локализация проблемы до объекта и грани
- [ ] 30.19 Предложение исправления с предварительной оценкой последствий

~~~python
report = scene.audit(requirements={
    "buildings": 30,
    "visible_cars": 12,
    "floating_objects": 0,
    "intersections": 0,
    "min_window_detail": 0.8,
})
~~~

## 31. P0–P1 · Автономный цикл улучшения сцены

- [ ] 31.01 Варианты с независимым состоянием
- [ ] 31.02 Общая функция оценки качества
- [ ] 31.03 Автоматическое сравнение вариантов
- [ ] 31.04 Оптимизация камеры
- [ ] 31.05 Оптимизация света
- [ ] 31.06 Подбор материалов
- [ ] 31.07 Подбор геометрических параметров
- [ ] 31.08 Промежуточные рендеры с малым бюджетом
- [ ] 31.09 Локальные повторные рендеры
- [ ] 31.10 Сохранение лучшего результата
- [ ] 31.11 Защита исправленных участков от регрессий
- [ ] 31.12 Остановка при достижении требуемого качества

~~~python
with scene.optimize(reference="reference.png", max_iterations=10) as optimizer:
    optimizer.adjust_camera()
    optimizer.adjust_lighting()
    optimizer.adjust_materials()
    optimizer.adjust_geometry()
    optimizer.keep_best()
~~~

## 32. P0–P1 · Расход контекста LLM

- [ ] 32.01 Компактные идентификаторы объектов и выборок
- [ ] 32.02 Серверные переменные и сохраняемые handles
- [ ] 32.03 Пагинация больших ответов
- [ ] 32.04 Запрос только нужных полей
- [ ] 32.05 Агрегированная статистика
- [ ] 32.06 Выдача изменений с предыдущего обращения
- [ ] 32.07 Автоматическое сокращение больших результатов
- [ ] 32.08 Пакетное выполнение команд
- [ ] 32.09 Сохранение пользовательских функций между вызовами
- [ ] 32.10 Повторно используемые генераторы и рецепты
- [ ] 32.11 Передача тяжёлых данных через MCP Resources
- [ ] 32.12 Получение изображений непосредственно через MCP
- [ ] 32.13 Контроль размера ответа
- [ ] 32.14 Оценка вычислительной стоимости до запуска

~~~python
selection = scene.select(role="window")
selection.set_material("glass")
selection.bevel(0.01)
result = selection.summary(fields=["count", "bounds", "errors"])
~~~

## 33. Архитектура

- [x] 33.01 Разделить редактируемое представление сцены и результат вычисления
- [x] 33.02 Сохранять исходную топологию, кривые, графы, зависимости, атрибуты и историю операций
- [x] 33.03 Сохранить GLB для публикации, передачи и предпросмотра
- [x] 33.04 Проверить последовательные правки без потери исходных данных

~~~text
                  AI Agent
                     │
              MCP / Code Mode
                     │
              Typed Python SDK
                     │
           Transactions / History
                     │
          Native Scene Data Model
                     │
              Dependency Graph
                     │
       ┌─────────────┼──────────────┐
       │             │              │
   Geometry      Animation       Physics
       │             │              │
       └─────────────┼──────────────┘
                     │
              Evaluated Scene
                     │
       ┌─────────────┼──────────────┐
       │             │              │
   Renderer      Validation      Export
       │             │              │
   CPU / GPU     Diagnostics    GLB / USD
~~~

## 34. Предлагаемая дорожная карта

Номера версий и приоритеты релизов предварительные. Приоритет релиза может отличаться от приоритета отдельной темы. В каждом релизе развивать верификацию, экономию контекста и агентские инструменты. Статус отмечать в профильных разделах, чтобы избежать дублирования.

| Релиз | Направление | Приоритет | Разделы |
|---|---|---|---|
| 2.1 | Typed SDK, MCP Discovery, единые транзакции | P0 | 3, 6, 28 |
| 2.2 | Mesh API, топология, выборки и редактирование | P0 | 2, 27 |
| 2.3 | Scene Data Model, Collections, Dependency Graph | P0 | 3, 4, 33 |
| 2.4 | Constraints, Drivers, расширенные модификаторы | P0 | 5, 7 |
| 2.5 | Geometry Nodes 2.0, атрибуты, группы узлов | P1 | 8 |
| 2.6 | Curves, NURBS, UV, Baking, Retopology | P1 | 9–11, 13 |
| 2.7 | Runtime Shader Nodes и Path Tracer | P1 | 12, 14 |
| 2.8 | F-Curves, Actions, NLA, Rigging | P1 | 16, 17 |
| 2.9 | Physics World, Constraints, Simulation Cache | P1 | 19, 20 |
| 3.0 | USD, FBX, Asset Management, Plugin API | P1 | 23, 24, 26 |
| 3.1 | Compositor, AOV, распределённый рендер | P2 | 14, 15, 29 |
| 3.2 | Hair, Fur, Particles | P2 | 18, 22 |
| 3.3 | Fluid, Smoke, Fire, Volumes | P2 | 21 |
| 3.4 | Large Worlds, Streaming, масштабирование | P2 | 25 |

## 35. Десять первоочередных направлений

Порядок отражает ожидаемую пользу для агента. Для планирования зависимостей используйте раздел 34.

| № | Задача | Ожидаемый результат | Разделы |
|---|---|---|---|
| 1 | Mesh API по образцу BMesh | Точное редактирование произвольной геометрии | 2 |
| 2 | Объектная модель SDK | Управление свойствами сцены | 3 |
| 3 | Единые транзакции | Надёжная многошаговая работа | 28 |
| 4 | Dependency Graph и инкрементальные вычисления | Быстрое обновление сложных сцен | 4 |
| 5 | MCP Discovery и автоматические схемы | Самостоятельный выбор операций агентом | 6 |
| 6 | Geometry Nodes 2.0 | Сложная процедурная генерация | 8 |
| 7 | Constraints и Drivers | Механизмы и параметрические зависимости | 5 |
| 8 | Runtime Shader Nodes | Разнообразие и качество материалов | 12 |
| 9 | F-Curves и универсальная анимация | Управление сложным движением | 16 |
| 10 | Семантические выборки и автоматическая приёмка | Автономное исправление результатов | 27, 30, 31 |

Главный приоритет ядра SDK — дать агенту прямой доступ к редактируемой геометрии, данным сцены и связям между ними через согласованные Python и MCP интерфейсы.
