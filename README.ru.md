<div align="center">

# Agent3D Studio

**Локальная транзакционная 3D-студия, нативный CPU path tracer и MCP-движок для AI-агентов.**<br/>
Работает на Python 3.12+, WebGL 2, Bob 1.2.1, Embree 4 + OIDN 2 и MuJoCo без Blender.

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![License: GPL-3.0](https://img.shields.io/badge/License-GPL--3.0-2E7D32?style=flat-square)](LICENSE)
[![Format: glTF 2.0](https://img.shields.io/badge/Format-glTF%202.0%20(.glb)-4A5568?style=flat-square)](#structure)
[![Protocol: MCP + Code Mode](https://img.shields.io/badge/Protocol-MCP%20%2B%20Code%20Mode-6B46C1?style=flat-square)](#code-mode)
[![Path Tracer: Embree 4 + OIDN 2](https://img.shields.io/badge/Path%20Tracer-Embree%204%20%2B%20OIDN%202-0D9488?style=flat-square)](#showcases)

[English](README.md) · **Русский** · [简体中文](README.zh-CN.md) · [Español](README.es.md)

[Быстрый старт](#quick-start) · [Примеры сцен](#showcases) · [Code Mode и MCP](#code-mode) · [Возможности](#capabilities) · [Структура](#structure) · [Документация](#documentation) · [Проверка](#verification)

<br/>

<img src="renders/lodge_v4_lake.png" alt="Дом у озера, отрендеренный в Agent3D Studio" width="100%" />

*Дом у озера (`707 416` треугольников), расчёт нативным C++ CPU path tracer (`AgX`, HDRI, преломление в стекле, туман, `64 spp`, среднее отклонение **5,43** RGB от Cycles).*

</div>

## Ключевые особенности

| Направление | Что даёт Agent3D Studio |
|---|---|
| **Транзакционные ревизии glTF 2.0** | Канонический формат `.glb`, история ревизий с SHA-256, оптимистическая блокировка по `expected`, автоматическая проверка геометрии и топологии, файловая блокировка и откат. |
| **Интерфейсы для AI-агентов** | MCP stdio-сервер (`assembly`, `run_code`, `desk`), Code Mode Python SDK (`Scene`), CLI и локальный HTTP API Studio. |
| **Работа без Blender** | Параметрический CSG (`mode=solid`), процедурные ассеты, импорт мешей, UV/Edit/Sculpt/Shape Keys и анимация через встроенный движок Bob 1.2.1 (переопределяется переменной `BOB`). |
| **Нативные CPU и Vulkan GPU path tracers** | Опциональный C++ CPU-рендерер (`render.engine = "agent3d"`, Embree 4 + OIDN 2: `AgX`, HDRI, стекло, туман, каустики) и кроссплатформенный Vulkan 1.1+ Compute GPU-рендерер (`render.engine = "agent3d_gpu"`). |
| **Geometry Nodes, скульптинг и скиннинг** | JSON DAG на чистом Python (`geo_nodes`: 21 тип узлов, 6 полей), скульптинг на 10 кистей (`symmetry`, `mask`, конформный `detail_size`) и glTF 2.0 `skins` (`JOINTS_0`, `WEIGHTS_0`, 2-bone pole IK, FABRIK, констрейнты) без Blender и Bob. |
| **Живая физика MuJoCo** | Симуляция сервоприводов и контактов в реальном времени на 576 Гц прямо в Studio: испытания с упором, ползунки сопротивления, трения и гравитации, готовые сценарии. |
| **Интерактивный WebGL 2 Studio** | Локальный интерфейс (`http://127.0.0.1:8796/`) на Three.js с пресетами камер, шторкой сравнения рендеров и экспортом GLB/GIF/MP4. |

---

<a id="quick-start"></a>
## Быстрый старт

```sh
# 1. Создать окружение и установить зависимости
uv venv --python 3.12 .venv
uv pip install -r requirements-dev.txt

# 2. Запустить Studio (откроет http://127.0.0.1:8796/)
./start.sh               # Linux / macOS
# .\start.ps1            # Windows (PowerShell)
# uv run agent3d-studio  # Любая ОС после `uv pip install -e .`
# Или без открытия браузера:
./start.sh --no-browser
```

Прямой запуск готовых демонстраций:

```sh
./start.sh demos/lodge
./start.sh demos/valley
./start.sh demos/factory
```

**Дополнительные зависимости**

- **Живая физика MuJoCo** (для режима живой симуляции фабрики): `uv pip install -e '.[contacts]'`
- **Нативный CPU path tracer** (`render.engine = "agent3d"`): при первом запуске `src/agent3d/native_photo.cpp` компилируется в кэш пользователя (`$XDG_CACHE_HOME/agent3d` / `~/.cache/agent3d` на Linux, `~/Library/Caches/agent3d` на macOS, `%LOCALAPPDATA%\agent3d\cache` на Windows).
  - Linux: `g++`/`clang++` с OpenMP, `glm`, `embree4` и `OpenImageDenoise 2`.
  - macOS: `brew install libomp glm embree open-image-denoise`.
  - Windows: MSVC (`cl.exe`) или MSYS2/MinGW (`clang++`/`g++`), `glm`, `embree4` и `OpenImageDenoise 2` (при необходимости задайте `EMBREE_DIR` и `OIDN_DIR`).
  - Свой компилятор и флаги: `CXX`, `AGENT3D_CXXFLAGS`, `AGENT3D_LDFLAGS`.
- **Экспорт MP4**: требуется `ffmpeg`.
- **Бинарник Bob**: ищется через `BOB`, платформенный путь `.runtime/bob/dist/bob-<os>-<arch>` (`.exe` на Windows) или `bob` в `PATH`.

---

<a id="showcases"></a>
## Примеры сцен

### Geometry Nodes, скульптинг и Vulkan GPU path tracer

<table>
  <tr>
    <td width="50%"><img src="renders/geo_nodes_garden_gpu.png" alt="Сад Geometry Nodes, отрендеренный через Vulkan GPU path tracer" width="100%" /><br/><sub><b>Сад Geometry Nodes</b> · Vulkan GPU · 960×600 · 48 spp</sub></td>
    <td width="50%"><img src="renders/sculpted_bust_gpu.png" alt="Скульпт-бюст, отрендеренный через Vulkan GPU path tracer" width="100%" /><br/><sub><b>Скульпт-бюст</b> · clay/crease/snake_hook + симметрия · 48 spp</sub></td>
  </tr>
</table>

Собрано и отрендерено без Blender и Bob:

- **Geometry Nodes** ([examples/geo_nodes_garden.json](examples/geo_nodes_garden.json)): 21 тип узлов (примитивы, кривые Безье и Catmull-Rom, модификаторы, Poisson-рассеивание и инстансинг) и 6 процедурных полей с привязками `$param`.
- **Апгрейд скульптинга** ([examples/sculpted_bust.json](examples/sculpted_bust.json)): 10 кистей (`inflate`, `grab`, `smooth`, `flatten`, `pinch`, `draw`, `clay`, `crease`, `scrape`, `snake_hook`), симметрия X/Y/Z, маски вершин, `spacing` и конформное локальное подразделение (`detail_size`).
- **Скиннинг и риггинг glTF 2.0** ([examples/rigged_arm.json](examples/rigged_arm.json)): нативные `skins`, `JOINTS_0`/`WEIGHTS_0`, `inverseBindMatrices`, авто-веса `capsule`/`rigid`, аналитический 2-bone pole IK, FABRIK и констрейнты.
- **Vulkan GPU path tracer** (`render.engine = "agent3d_gpu"`): кроссплатформенный Vulkan 1.1+ compute-шейдер (`src/agent3d/gpu_photo.comp`) с BVH, PBR metallic/roughness, стеклом Снеллиуса/Френеля, эмиссивными материалами, прямым светом NEE (`point`/`sun`/`area`), прогрессивными батчами SPP и тонемаппингом `AgX`/`ACES`/`Filmic`.

---

### Дом у озера и нативный CPU path tracer

<table>
  <tr>
    <td width="50%"><img src="renders/lodge_v4_deck.png" alt="Дом у озера, вид с террасы, 64 spp" width="100%" /><br/><sub><b>Терраса</b> · 64 spp · 4,98 MAE от Cycles</sub></td>
    <td width="50%"><img src="renders/lodge_v4_dock.png" alt="Дом у озера, вид с причала, 64 spp" width="100%" /><br/><sub><b>Причал</b> · 64 spp · 5,19 MAE от Cycles</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="renders/lodge_studio.png" alt="Дом у озера в WebGL 2 Studio" width="100%" /><br/><sub><b>Окно WebGL 2 Studio</b> · отражение в озере и ракурсы</sub></td>
    <td width="50%"><img src="renders/glass_caustic.png" alt="Каустика от стеклянного шара" width="100%" /><br/><sub><b>Каустика на фотонной карте</b> · одна лампа через шар</sub></td>
  </tr>
</table>

Запустите `./start.sh demos/lodge`. Три кнопки внизу окна переключают камеру между общим планом и деталями; вода отражает дом и лес при изменении ракурса. В сцене **707 416 треугольников**, детали сгруппированы по **21 материалу** с **28 встроенными изображениями** (до 2048 × 2048) для цвета, нормалей, затенения, шероховатости и масок растительности. При правке группы перемещаются все её элементы. В Studio работают локальная панорама, динамические тени, туман и зеркальная камера для озера; для просмотра не нужны сеть, Blender или MuJoCo. Чтобы перенести редактируемый проект, сохраните папку `assets/` вместе с GLB и историей.

> [!NOTE]
> Тяжёлые бинарники (`demos/lodge/*.glb`, `demos/lodge/assets/` и `renders/*.mp4`) исключены из Git. В свежем клоне пересоберите сцену командой:
> ```sh
> .venv/bin/python examples/lodge.py demos/lodge .runtime/lodge --fetch
> ```
> Путь к бинарнику Bob задаётся переменной `BOB=/path/to/bob`.

**Сравнение с Cycles (MAE по каналам RGB, шкала 0–255).** Скрипт [examples/lodge_compare.py](examples/lodge_compare.py) приводит кадры Agent3D к разрешению эталона фильтром Lanczos и считает среднее абсолютное отклонение (меньше значит ближе; метрика чувствительна к экспозиции и сама по себе не оценивает физическую точность):

| Ракурс | Эталон Cycles | v1 | v2 | v3 | v3 с каустиками | v4 |
|---|---:|---:|---:|---:|---:|---:|
| С озера | 1920 × 1200 | 14,10 | 15,57 | 13,20 | 13,20 | **5,43** |
| Терраса | 1440 × 900 | 15,73 | 11,92 | 13,89 | 13,83 | **4,98** |
| Причал | 1280 × 800 | 18,16 | 17,10 | 11,79 | 11,85 | **5,19** |

[Интерактивное сравнение с Cycles](renders/lodge_compare.html) · [Три пары кадров](renders/lodge_v4_comparison.png) · [Панель сравнения в Studio](renders/lodge_comparison_preview.png) · [Старый кадр Bob](renders/lodge_bob_before.png) · [Эталон Cycles](renders/lodge.png) · Локальный GLB после сборки: `demos/lodge/assembly-004.glb`

<details>
<summary><b>Устройство path tracer, все кадры v1–v4 и команды пересборки</b></summary>

<br/>

Выберите ракурс в Studio и нажмите «Фото». Studio отрисует текущий вид в разрешении `1920 × 1200` с `48 spp`. Готовые PNG v4 по ссылкам выше рассчитаны с `64 spp`.

- **Маски растительности.** Рендерер `render.engine = "agent3d"` читает GLB напрямую. Для материалов `MASK` альфа-канал текстуры умножается на непрозрачность базового цвета и сравнивается с `alphaCutoff` при каждом пересечении луча. Просветы между иголками видны в кадре, тенях и отражениях: сравните один ракурс [без маски](renders/lodge_needles_opaque.png) и [с маской](renders/lodge_needles_mask.png). Освещение строится из панорамы Misty Pines, площадных и точечных источников.
- **Стекло.** У фронтальных окон, включая треугольное под крышей, толщина 21 мм и показатель преломления 1,48. Луч меняет направление на каждой границе по закону Снеллиуса, отражение и прохождение выбираются по коэффициентам Френеля с учётом полного внутреннего отражения, шероховатость задаёт микронормали GGX. Объёмное поглощение поддерживает `attenuationColor` и `attenuationDistance` из `KHR_materials_volume`; для отслеживания сред нужна замкнутая геометрия с нормалями наружу.
- **Туман.** Внутри параллелепипеда `scene.world.mist` (`center`, `size`) выбирается случайное расстояние до следующего рассеяния, проверяется видимость ламп и продолжается путь луча с фазовой функцией Хеньи-Гринстейна. `density` задаёт ослабление в обратных метрах, `color` задаёт альбедо рассеяния, `anisotropy` управляет направлением (ноль даёт равномерное рассеяние, положительные значения усиливают рассеяние вперёд).
- **Прямой свет и каустики.** Для точечных и площадных ламп строится одна фотонная карта на кадр с выборкой треугольников стекла по мощности ламп, расстоянию и площади проекции. Фотоны проходят через реальные границы стекла и сохраняют направление и поток на первой рассеивающей поверхности или в тумане. Прямые теневые лучи учитывают только пути без стекла, поэтому энергия не складывается дважды. Фокусировку проще увидеть на [стеклянном шаре](renders/glass_caustic.png): [тесты](tests/test_caustics.py) проверяют смещение пятна при переносе лампы, когда шар за камерой. В `scene.render` задаются `caustic_photons` (`10 000–4 000 000`) и `caustic_radius` (`0,001–2 м`, для тумана радиус в 6 раз больше). Путь ограничен 16 взаимодействиями; свет панорамы и светящихся мешей рассчитывается только по путям от камеры.
- **Сравнение версий.** Во всех четырёх ревизиях Agent3D совпадают положения камер, углы обзора и фокусировка. Во второй ревизии добавлена вторая поверхность треугольного окна и закрыты его торцы; геометрия v3 и v4 совпадает с v2 побайтно. В v3 туман начинался за задней стеной, над лесом добавили широкий источник света, а для причала задали `exposure_bias` +0,45 EV (до поправки отклонение было `18,71`; сохранён [вариант без коррекции](renders/lodge_dock_neutral.png)). Каустики в v3 уменьшили отклонение на террасе на 0,06, увеличили на причале на 0,06, на общем плане разница меньше 0,01. В v4 возвращены исходные свет, туман (`volume_bounces = 0`) и единая экспозиция Cycles `+0,08 EV`, подключены HDR-панорама `web/misty_pines.hdr` с 2D CDF-выборкой, точный sRGB EOTF, `AgX - Medium High Contrast`, VNDF-GGX с мультирассеянием металлов, MIS, NEE для светящихся мешей, флаги видимости света `visible_glossy`/`visible_transmission`, а умножение базового цвета на запечённое AO убрано.

| Версия | С озера | Терраса | Причал |
|---|---|---|---|
| v1 · прежний рендерер | [PNG](renders/lodge_agent3d_lake.png) | [PNG](renders/lodge_agent3d_deck.png) | [PNG](renders/lodge_agent3d_dock.png) |
| v2 · новая оптика при прежнем свете | [PNG](renders/lodge_optics_lake.png) | [PNG](renders/lodge_optics_deck.png) | [PNG](renders/lodge_optics_dock.png) |
| v3 · настроенный свет и туман за домом | [PNG](renders/lodge_final_lake.png) | [PNG](renders/lodge_final_deck.png) | [PNG](renders/lodge_final_dock.png) |
| v3 · тот же свет с каустиками | [PNG](renders/lodge_caustics_lake.png) | [PNG](renders/lodge_caustics_deck.png) | [PNG](renders/lodge_caustics_dock.png) |
| v4 · AgX, HDRI и материалы | [PNG](renders/lodge_v4_lake.png) | [PNG](renders/lodge_v4_deck.png) | [PNG](renders/lodge_v4_dock.png) |
| Cycles · ранее сохранённый эталон | [PNG](renders/lodge.png) | [PNG](renders/lodge_deck.png) | [PNG](renders/lodge_dock.png) |

<img src="renders/lodge_v4_comparison.png" alt="Сравнение трёх ракурсов Agent3D v4 и Cycles" width="100%" />

**Команды рендера и пересборки** (для быстрой проверки добавьте `--size 800x500 --spp 8`; после скачивания материалов из [examples/lodge_sources.json](examples/lodge_sources.json) с проверкой SHA-256 флаг `--fetch` можно убрать):

```sh
for view in lake deck dock; do
  .venv/bin/python examples/lodge_photo.py "$view" "renders/lodge_v4_${view}.png" --revision 4
done
.venv/bin/python examples/caustics.py renders/glass_caustic.png
.venv/bin/python examples/lodge_compare.py

# Сборка отдельной копии проекта
.venv/bin/python examples/lodge.py projects/lodge_copy .runtime/lodge --fetch
.venv/bin/python examples/lodge_photo.py lake renders/lodge_copy.png --project projects/lodge_copy
```

</details>

---

### Горная долина

<img src="renders/valley.png" alt="Горная долина, рендер Bob" width="100%" />

Откройте «Горная долина» в Studio или запустите `./start.sh demos/valley`. В центре диорамы река с деревянным мостом, по берегам шесть домов, мельница, поле, пастбище и причал. В 12-секундном клипе `valley` внутри GLB вращаются лопасти, покачивается парусник и летят пять птиц.

- **Сложность:** 544 объекта, 265 921 треугольник (детали домов и мельницы выбираются по отдельности, повторяющиеся элементы пейзажа объединены по материалам).
- **Файлы:** [Модель GLB](demos/valley/assembly-001.glb) · [Генератор](examples/valley.py) · Локальное видео после рендера: `renders/valley.mp4`
- **Правка сцены:** отредактируйте [examples/valley.py](examples/valley.py) и создайте копию командой `.venv/bin/python examples/valley.py projects/valley_copy`. Для переноса редактируемого проекта сохраняйте каталог `assets/` вместе с историей и GLB.

---

### Фабрика роботов и живая физика MuJoCo

<table>
  <tr>
    <td width="50%"><img src="renders/factory_live.png" alt="Живая физика MuJoCo в Studio" width="100%" /><br/><sub><b>Живая физика 576 Гц</b> · сервоприводы и контакты в Studio</sub></td>
    <td width="50%"><img src="renders/factory_jam.png" alt="Остановка пресса на упоре в Studio" width="100%" /><br/><sub><b>Испытание с упором</b> · остановка пресса при заклинивании</sub></td>
  </tr>
</table>

Выберите «Фабрика роботов» в Studio или запустите `./start.sh demos/factory`. В истории проекта две версии по 20 секунд при 24 кадрах/с:

- **v1 (`production`)**: движение по ключевым кадрам и кинематика двухзвенных манипуляторов (локальное видео: `renders/factory.mp4`).
- **v2 (`contacts`)**: поддон на роликах, 707 деталей и 126 312 треугольников с записанной физикой MuJoCo в [demos/factory/assembly-002.glb](demos/factory/assembly-002.glb). Для просмотра и перемотки дополнительные зависимости не нужны (локальное видео: `renders/factory_contacts.mp4`).

Ссылки: [Замеры пяти прогонов](renders/factory_contacts.json) · [Результаты испытаний приводов](renders/factory_drives.json)

**Бенчмарк живой физики** (`examples/benchmark_factory_drives.py`, цикл 18,75 с без компиляции модели, сети и отрисовки):

| Частота | Расчёт 18,75 с на тестовой машине | Ускорение относительно реального времени | Макс. проникновение |
| --- | ---: | ---: | ---: |
| 288 Гц | 0,82 с | 22,9× | 1,39 мм |
| 576 Гц | 1,43 с | 13,1× | 0,52 мм |
| 1152 Гц | 2,86 с | 6,6× | 0,42 мм |

<details>
<summary><b>Управление живой физикой, пороги заклинивания и повторный расчёт</b></summary>

<br/>

В записанной версии **v2** MuJoCo моделирует корпус, две стопы, голову и антенну под действием тяжести, приводов и контактных сил. Губки удерживают голову трением, магнит и два соединения включаются при контакте. На `7,85 с` пресс закрепляет голову, на `11,38 с` защёлкивается антенна, с `12,5 с` робот переходит на тележку, после закрытия шторки на `18,75 с` начинается процедурный возврат деталей. Контактные поверхности упрощены, движение инструментов, поддона и тележки задано заранее, встроенный решатель `rigid_body` не менялся.

**Интерактивный режим.** Установите `uv pip install -e '.[contacts]'`, запустите `./start.sh demos/factory`, откройте версию с клипом `contacts` и нажмите **Живая физика** рядом с таймлайном. Локальный сервер считает MuJoCo с шагом `1/576 с` и отправляет в браузер текущие позы, пиковые силы за обновление, максимальное проникновение и время срабатывания креплений:

- **12 сервоприводов с ограничением усилия:** плечо, локоть и запястье каждого манипулятора, две губки, пресс, поддон конвейера, подъёмник и тележка. Вес механизмов компенсируется, вращение 34 роликов вычисляется по фактическому ходу поддона, взаимные столкновения механизмов отключены.
- **Сопротивление приводов:** регулирует вязкое сопротивление на всех осях (при 100% и скорости 1 м/с или 1 рад/с равно предельному усилию или моменту). Наведение на строку индикатора показывает усилие и отклонение от цели.
- **Испытание с упором:** красный упор ставится на пути конвейера, одной из рук или пресса (контакт с зазора 1 мм). Заклинивание останавливает расчёт, если усилие достигло **≥ 98%** предела и ошибка превышает **20 мм / 0,02 рад** в течение **≥ 0,1 с** при смещении в пределах **20 мм / 0,02 рад**.
- **Ползунки и сценарии:** трение губок, трение подошв, гравитация и сопротивление применяются со следующего шага (например, снизьте трение захвата до `0,005` на второй секунде). **Толкнуть** прикладывает импульс к корпусу; **+1 кадр** выполняет 24 шага решателя; **Сначала** сохраняет параметры; готовые сценарии включают штатный режим, скользкий захват, скользкие подошвы и лунную гравитацию. **Выйти** возвращает к исходной позиции клипа без изменения истории и GLB.

До добавления приводов цикл при 576 Гц занимал `1,22 с` (медиана трёх прогонов). При сопротивлении 25% сборка завершилась, при 70% пресс остановился на `8,10 с` без упора. Все четыре испытания с упором остановили выбранный механизм (`passed: false`, сведения в `stall`; единицы усилия и ошибки Н и м для поступательных осей, Н·м и рад для вращательных).

```sh
# Проверка приводов без записи ревизии
.venv/bin/python examples/benchmark_factory_drives.py /tmp/factory_drives.json

# Проверка управления в Chromium
.venv/bin/python tests/factory_live_ui_test.py

# Повторный расчёт в отдельный проект с обеими ревизиями
uv pip install -e '.[contacts]'
.venv/bin/python examples/factory.py projects/factory_copy
.venv/bin/python examples/factory_contacts.py projects/factory_copy --expected 1 --benchmark projects/contacts.json
```

Критерии успешного прогона в `--benchmark`: все три срабатывания креплений, контакты обеих стоп с обеими опорами, отклонение от центра доставки `< 30 мм`, проникновение `< 2 мм`, отсутствие падений на пол и предупреждений решателя. Неудачные прогоны остаются в отчёте.

</details>

---

<a id="code-mode"></a>
## Интеграция для AI-агентов: Code Mode, Python SDK и MCP

| Интерфейс | Назначение | Точка входа |
|---|---|---|
| **MCP `run_code`** | Серия правок, циклы, расчёты, импорт мешей и рендер за один шаг | `agent3d-mcp <project_dir>` |
| **MCP `assembly`** | Одиночные атомарные операции (`catalog`, `patch`, `material`, `render_photo`) | `agent3d-mcp <project_dir>` |
| **Python SDK (`Scene`)** | Скрипты, тесты и процедурные генераторы сцен | `from agent3d.sdk import Scene` |
| **CLI** | Разовые команды и CI с выводом JSON | `.venv/bin/python -m agent3d.assembly` |
| **Studio HTTP API** | Просмотрщик, история, сравнение, экспорт GLB/GIF/MP4 | `./start.sh --no-browser` |

```python
from agent3d.sdk import Scene

with Scene("demos/my_scene") as s:
    s.apply(spec)
    s.add_asset("arch_frame", id="arch", at=[0, 0.28, 0.18], material={"preset": "titanium"})
    s.import_mesh("/path/to/prop.glb", id="prop", at=[0.11, -0.02, 0.11])
    s.set_lighting("gallery")
    s.set_params(orb_r=0.095)
    photo = s.render_photo("640x480", spp=16)
    print(s.summary(), photo["file"])
```

Для MCP-клиентов без shell тот же интерфейс доступен через инструмент `run_code(code)`: внутри доступны `scene`, `math`, `json`, `print(...)` и возврат через `result = ...`, а файловый I/O и импорты отключены. Запуск stdio-сервера: `agent3d-mcp <project_dir>` или `.venv/bin/python -m agent3d.server <project_dir>`.

---

<a id="capabilities"></a>
## Возможности Studio 2.1

| Возможность | Состав |
|---|---|
| **29 PBR-пресетов материалов** | Включая `anodized_black`, `titanium`, `frosted_glass`, `carbon_fiber`, `matte_plastic`, `velvet`, `terracotta`, `obsidian`, `emissive_cyan`. |
| **8 пресетов студийного света** | Включая `product_white`, `cyberpunk`, `gallery`. |
| **Процедурные ассеты (`add_asset`)** | `pedestal_round`, `display_plinth`, `studio_backdrop`, `crate_beveled`, `hex_tile`, `arch_frame`, `lamp_spot`, `gear_blank`. |
| **Шлюз генерации мешей (`generate_mesh`)** | Встроенный офлайн-генератор или внешний HTTP-эндпоинт (`MESH_GEN_URL`, опционально `MESH_GEN_API_KEY`) с передачей в `import_mesh` и проверкой `glb_tools`. |
| **Каталог API** | `GET /api/presets` возвращает все материалы, сцены света, ассеты и доступные генераторы мешей. |

---

<a id="structure"></a>
## Структура репозитория

```text
src/agent3d/
├── desk.py               # CLI-режим desk и базовые пути (HERE, WORK, DEMOS, EXAMPLES, WEB)
├── assembly.py           # Транзакционные операции, история ревизий SHA-256, блокировка и откат
├── solid.py / graph.py / model.py
│                         # Параметрический CSG (mode=solid), граф опор и солвер
├── glb_tools.py / mesh_io.py / mesh_stage.py / physics.py
│                         # Нативный glTF 2.0 I/O и проверка, UV/Edit/Sculpt/Shape Keys, Rigid Body и Cloth
├── materials.py          # 29 PBR-пресетов, 8 сцен света, процедурные шейдеры, фоторендер Bob
├── assets.py             # Библиотека процедурных ассетов (add_asset)
├── mesh_gateway.py       # Офлайн- и HTTP-шлюз генерации 3D-мешей (generate_mesh)
├── bob_fx.py / bob_views.py / bob_common.py / animate.py
│                         # Процедурные сцены, ортографические/изометрические виды, анимация и видео
├── native_photo.py / native_photo.cpp
│                         # Опциональный CPU path tracer (Embree 4 + OIDN 2 + OpenMP)
├── gpu_photo.py / gpu_photo.cpp / gpu_photo.comp
│                         # Опциональный кроссплатформенный Vulkan Compute GPU path tracer (agent3d_gpu)
├── geo_nodes.py          # Движок Geometry Nodes DAG и процедурные поля на чистом Python
├── rigging.py            # Скиннинг glTF 2.0, авто-веса, 2-bone pole IK, FABRIK и констрейнты
├── sculpt.py             # Скульптинг: 10 кистей, симметрия, маски и конформный detail_size
├── platform_utils.py     # Кроссплатформенные блокировки, поиск Bob, кэш и процессы
├── factory_live.py / factory_physics.py / factory_drives.py
│                         # Менеджер сеансов, физика MuJoCo и модели приводов фабрики роботов
├── studio.py             # Локальный HTTP-сервер (проекты, пресеты, история, превью, GLB/GIF/MP4)
├── sdk.py                # Code Mode Python SDK (Scene) и ограниченный run_code_snippet
└── server.py             # MCP stdio-сервер (assembly, run_code, desk)

demos/                    # joint, flange, enclosure, rack, lamp, character, showcase, factory,
                          # valley, lodge, physics, lidar_scan, lidar_pointnet_hag,
                          # lidar_diorama_conflict, demo
examples/                 # JSON-спецификации сцен, генераторы демо и скрипты бенчмарков
docs/                     # Подробная документация для AI-агентов (на английском)
tests/                    # Модульные тесты, Playwright E2E и бенчмарк LLM/VLM
web/                      # Фронтенд студии (WebGL 2 / Three.js)
```

> Поля JSON-схемы `blender_ops` и действие `blender_op` сохранены для обратной совместимости и полностью исполняются в Python + Bob.

---

<a id="documentation"></a>
## Документация

Справочные материалы для разработчиков и AI-агентов находятся в [docs/](docs/README.md) (на английском языке):

| Документ | Содержание |
|---|---|
| [docs/README.md](docs/README.md) | Обзор, выбор интерфейса, базовые инварианты и цикл работы агента |
| [docs/mcp-and-sdk.md](docs/mcp-and-sdk.md) | MCP (`assembly`, `run_code`, `desk`), Python SDK `Scene`, CLI и HTTP API |
| [docs/scene-spec.md](docs/scene-spec.md) | Схема `mode: "solid"`, примитивы, `ops`, ассеты, импорт и `blender_ops` |
| [docs/materials-lighting-render.md](docs/materials-lighting-render.md) | PBR-пресеты, шейдеры, свет, туман, `agent3d` path tracer, AgX, HDRI, каустики |
| [docs/animation-and-physics.md](docs/animation-and-physics.md) | Ключевые кадры, риги, IK, `jiggle`, GIF/MP4, `rigid_body`/`cloth`, живой MuJoCo |
| [docs/verification-and-troubleshooting.md](docs/verification-and-troubleshooting.md) | Автопроверки геометрии, `faces`/`preview`/`diff`, метрики Cycles, частые ошибки |

---

<a id="verification"></a>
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
.venv/bin/python tests/factory_live_ui_test.py
.venv/bin/python tests/lodge_ui_test.py

# Бенчмарк провайдеров планирования
.venv/bin/python tests/benchmark_llm.py --provider local
.venv/bin/python tests/benchmark_llm.py --provider mock
# С живыми ключами:
# OPENAI_MODEL=gpt-4.1 OPENAI_API_KEY=... .venv/bin/python tests/benchmark_llm.py --provider openai
# .venv/bin/python tests/benchmark_llm.py --provider all-configured
```

Реальные запросы к облачным моделям, Codex CLI и Ollama в базовом окружении без ключей не выполнялись; HTTP-цикл и JSON-планирование проверены на loopback-имитаторе через `tests/benchmark_llm.py --provider mock`.

---

## Лицензия и материалы

Проект распространяется под лицензией **[GPL-3.0-or-later](LICENSE)**.

В сцене «Дом у озера» использованы CC0-материалы и сканы [Poly Haven](https://polyhaven.com/license):
[Rough Wood](https://polyhaven.com/a/rough_wood) · [Stained Pine](https://polyhaven.com/a/stained_pine) · [Black Painted Planks](https://polyhaven.com/a/black_painted_planks) · [Weathered Brown Planks](https://polyhaven.com/a/weathered_brown_planks) · [Forest Ground 04](https://polyhaven.com/a/forest_ground_04) · [Mossy Rock](https://polyhaven.com/a/mossy_rock) · [Rock Moss Set 01](https://polyhaven.com/a/rock_moss_set_01) · [Pine Bark](https://polyhaven.com/a/pine_bark) · [Fir Tree 01](https://polyhaven.com/a/fir_tree_01) · [Fern 02](https://polyhaven.com/a/fern_02) · [Misty Pines](https://polyhaven.com/a/misty_pines).
