<div align="center">

# Agent3D Studio

**Estudio 3D transaccional y verificado, trazador de rayos CPU nativo y motor MCP para agentes de IA.**<br/>
Impulsado por Python 3.12+, WebGL 2, Bob 1.2.1, Embree 4 + OIDN 2 y MuJoCo — sin dependencia de Blender.

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![License: GPL-3.0](https://img.shields.io/badge/License-GPL--3.0-2E7D32?style=flat-square)](LICENSE)
[![Format: glTF 2.0](https://img.shields.io/badge/Format-glTF%202.0%20(.glb)-4A5568?style=flat-square)](#structure)
[![Protocol: MCP + Code Mode](https://img.shields.io/badge/Protocol-MCP%20%2B%20Code%20Mode-6B46C1?style=flat-square)](#code-mode)
[![Path Tracer: Embree 4 + OIDN 2](https://img.shields.io/badge/Path%20Tracer-Embree%204%20%2B%20OIDN%202-0D9488?style=flat-square)](#showcases)

[English](README.md) · [Русский](README.ru.md) · [简体中文](README.zh-CN.md) · **Español**

[Inicio rápido](#quick-start) · [Demostraciones](#showcases) · [Code Mode y MCP](#code-mode) · [Capacidades](#capabilities) · [Estructura](#structure) · [Documentación](#documentation) · [Verificación](#verification)

<br/>

<img src="renders/lodge_v4_lake.png" alt="Cabaña junto al lago renderizada en Agent3D Studio con el trazador CPU nativo" width="100%" />

*Cabaña junto al lago (`707,416` triángulos) renderizada por el trazador CPU nativo en C++ (`AgX`, HDRI, refracción Snell/Fresnel, niebla, `64 spp` — **5.43** de MAE RGB frente a Cycles).*

</div>

## Aspectos destacados

| Área | Qué ofrece Agent3D Studio |
|---|---|
| **Revisiones transaccionales glTF 2.0** | Historial canónico en `.glb` con sumas SHA-256, bloqueo optimista `expected`, verificación automática de geometría/topología, bloqueo de archivos y reversión inmediata. |
| **Interfaces nativas para IA** | Servidor MCP stdio (`assembly`, `run_code`, `desk`), SDK Python de Code Mode (`Scene`), CLI y API HTTP local de Studio. |
| **Cero dependencia de Blender** | CSG paramétrico (`mode=solid`), recursos procedimentales, importación de mallas, UV/Edit/Sculpt/Shape Keys y animación compilados con Bob 1.2.1 (configurable mediante `BOB`). |
| **Trazadores CPU y Vulkan GPU nativos** | Renderizador CPU opcional en C++ (`render.engine = "agent3d"`, Embree 4 + OIDN 2: `AgX`, HDRI, vidrio, niebla, cáusticas) y renderizador GPU Vulkan 1.1+ Compute multiplataforma (`render.engine = "agent3d_gpu"`). |
| **Geometry Nodes, escultura y skinning** | DAG JSON en Python puro (`geo_nodes`: 21 tipos de nodos, 6 campos), escultura con 10 pinceles (`symmetry`, `mask`, `detail_size` conforme) y `skins` glTF 2.0 (`JOINTS_0`, `WEIGHTS_0`, IK de 2 huesos con `pole`, FABRIK y restricciones) sin Blender ni Bob. |
| **Física MuJoCo en vivo** | Simulación en tiempo real a 576 Hz con servomotores y contactos en Studio, pruebas de bloqueo con tope, controles deslizantes de resistencia/fricción/gravedad y escenarios predefinidos. |
| **Studio WebGL 2 interactivo** | Visor local en el navegador (`http://127.0.0.1:8796/`) con Three.js PBR, vistas de cámara predefinidas, comparador de pantalla dividida y exportación GLB/GIF/MP4. |

---

<a id="quick-start"></a>
## Inicio rápido

```sh
# 1. Crear el entorno e instalar dependencias
uv venv --python 3.12 .venv
uv pip install -r requirements-dev.txt

# 2. Iniciar Studio (abre http://127.0.0.1:8796/)
./start.sh               # Linux / macOS
# .\start.ps1            # Windows (PowerShell)
# uv run agent3d-studio  # Cualquier SO tras `uv pip install -e .`
# O iniciar sin abrir el navegador:
./start.sh --no-browser
```

Abrir directamente una demostración incluida:

```sh
./start.sh demos/lodge
./start.sh demos/valley
./start.sh demos/factory
```

**Dependencias opcionales y herramientas del sistema**

- **Física MuJoCo en vivo** (para el modo en tiempo real de la fábrica de robots): `uv pip install -e '.[contacts]'`
- **Trazador de rayos CPU nativo** (`render.engine = "agent3d"`): en el primer uso compila `src/agent3d/native_photo.cpp` en la caché del usuario (`$XDG_CACHE_HOME/agent3d` / `~/.cache/agent3d` en Linux, `~/Library/Caches/agent3d` en macOS, `%LOCALAPPDATA%\agent3d\cache` en Windows).
  - Linux: `g++`/`clang++` con OpenMP, `glm`, `embree4` y `OpenImageDenoise 2`.
  - macOS: `brew install libomp glm embree open-image-denoise`.
  - Windows: MSVC (`cl.exe`) o MSYS2/MinGW (`clang++`/`g++`), `glm`, `embree4` y `OpenImageDenoise 2` (define `EMBREE_DIR` / `OIDN_DIR` si es necesario).
  - Compilador y banderas personalizadas: `CXX`, `AGENT3D_CXXFLAGS`, `AGENT3D_LDFLAGS`.
- **Exportación MP4**: requiere `ffmpeg`.
- **Binario Bob**: se busca en `BOB`, `.runtime/bob/dist/bob-<os>-<arch>` (`.exe` en Windows) o `bob` en `PATH`.

---

<a id="showcases"></a>
## Demostraciones destacadas

### Geometry Nodes, escultura y trazador GPU Vulkan

<table>
  <tr>
    <td width="50%"><img src="renders/geo_nodes_garden_gpu.png" alt="Jardín Geometry Nodes renderizado con el trazador GPU Vulkan" width="100%" /><br/><sub><b>Jardín Geometry Nodes</b> · Vulkan GPU · 960×600 · 48 spp</sub></td>
    <td width="50%"><img src="renders/sculpted_bust_gpu.png" alt="Busto esculpido renderizado con el trazador GPU Vulkan" width="100%" /><br/><sub><b>Busto esculpido</b> · clay/crease/snake_hook + simetría · 48 spp</sub></td>
  </tr>
</table>

Construido y renderizado sin dependencia de Blender ni de Bob:

- **Geometry Nodes** ([examples/geo_nodes_garden.json](examples/geo_nodes_garden.json)): 21 tipos de nodos (primitivas, barridos Bezier/Catmull-Rom, modificadores, dispersión Poisson e instanciado) y 6 campos procedimentales con enlaces `$param`.
- **Escultura mejorada** ([examples/sculpted_bust.json](examples/sculpted_bust.json)): 10 pinceles (`inflate`, `grab`, `smooth`, `flatten`, `pinch`, `draw`, `clay`, `crease`, `scrape`, `snake_hook`), simetría X/Y/Z, máscaras de vértices, `spacing` y subdivisión local conforme (`detail_size`).
- **Skinning y rigging glTF 2.0** ([examples/rigged_arm.json](examples/rigged_arm.json)): `skins` nativos, `JOINTS_0`/`WEIGHTS_0`, `inverseBindMatrices`, pesos automáticos `capsule`/`rigid`, IK analítico de 2 huesos con `pole`, FABRIK y restricciones.
- **Trazador GPU Vulkan** (`render.engine = "agent3d_gpu"`): shader compute Vulkan 1.1+ multiplataforma (`src/agent3d/gpu_photo.comp`) con BVH, PBR metálico/rugosidad, vidrio Snell/Fresnel, materiales emisivos, iluminación directa NEE (`point`/`sun`/`area`), lotes progresivos de SPP y mapeo tonal `AgX`/`ACES`/`Filmic`.

---

### Cabaña junto al lago y trazador CPU nativo

<table>
  <tr>
    <td width="50%"><img src="renders/lodge_v4_deck.png" alt="Cabaña junto al lago, vista de terraza, 64 spp" width="100%" /><br/><sub><b>Vista de terraza</b> · 64 spp · 4.98 MAE frente a Cycles</sub></td>
    <td width="50%"><img src="renders/lodge_v4_dock.png" alt="Cabaña junto al lago, vista del muelle, 64 spp" width="100%" /><br/><sub><b>Vista del muelle</b> · 64 spp · 5.19 MAE frente a Cycles</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="renders/lodge_studio.png" alt="Cabaña junto al lago en WebGL 2 Studio" width="100%" /><br/><sub><b>Studio WebGL 2 interactivo</b> · reflejo del lago y vistas</sub></td>
    <td width="50%"><img src="renders/glass_caustic.png" alt="Cáustica de esfera de vidrio con mapa de fotones" width="100%" /><br/><sub><b>Cáustica con mapa de fotones</b> · luz puntual a través de vidrio</sub></td>
  </tr>
</table>

Ejecuta `./start.sh demos/lodge`. Los tres botones inferiores alternan entre el plano general y los detalles, y el agua refleja la cabaña y el bosque dinámicamente al mover la cámara. La escena tiene **707,416 triángulos** agrupados en **21 materiales** con **28 texturas integradas** (hasta 2048 × 2048) para color, normales, oclusión, rugosidad y máscaras alfa de vegetación. Al editar un grupo se mueven todos sus elementos. Studio emplea un panorama local, sombras dinámicas, niebla y cámara espejo planar: visualizar la escena no requiere red, Blender ni MuJoCo. Al mover una copia editable, conserva la carpeta `assets/` junto con los archivos GLB y el historial.

> [!NOTE]
> Los binarios pesados (`demos/lodge/*.glb`, `demos/lodge/assets/` y `renders/*.mp4`) están excluidos de Git. En un clon nuevo, reconstruye la escena localmente con:
> ```sh
> .venv/bin/python examples/lodge.py demos/lodge .runtime/lodge --fetch
> ```
> Define `BOB=/path/to/bob` si Bob está fuera de `.runtime/bob/dist/bob-linux-x86_64`.

**Paridad con Cycles (MAE RGB, escala 0–255)** — medida por [examples/lodge_compare.py](examples/lodge_compare.py) tras reescalar con Lanczos cada imagen de Agent3D a la resolución de referencia guardada de Cycles (menor es más cercano; sensible a la exposición):

| Vista | Referencia Cycles | v1 | v2 | v3 | v3 + cáusticas | v4 |
|---|---:|---:|---:|---:|---:|---:|
| Lago | 1920 × 1200 | 14.10 | 15.57 | 13.20 | 13.20 | **5.43** |
| Terraza | 1440 × 900 | 15.73 | 11.92 | 13.89 | 13.83 | **4.98** |
| Muelle | 1280 × 800 | 18.16 | 17.10 | 11.79 | 11.85 | **5.19** |

[Comparación interactiva con Cycles](renders/lodge_compare.html) · [Lámina de tres vistas](renders/lodge_v4_comparison.png) · [Panel de comparación en Studio](renders/lodge_comparison_preview.png) · [Render previo de Bob](renders/lodge_bob_before.png) · [Referencia Cycles](renders/lodge.png) · GLB generado localmente: `demos/lodge/assembly-004.glb`

<details>
<summary><b>Arquitectura del trazador, matriz completa v1–v4 y comandos de reconstrucción</b></summary>

<br/>

Elige cualquier ángulo en Studio y pulsa **Photo** para renderizar la vista actual a `1920 × 1200` y `48 spp`. Los PNG v4 enlazados se calcularon a `64 spp`.

- **Vegetación con máscara alfa.** Con `render.engine = "agent3d"`, el motor lee GLB directamente. Para materiales `MASK`, el canal alfa de la textura se multiplica por la opacidad base y se compara con `alphaCutoff` en cada intersección, dejando visibles los huecos entre agujas de pino en la imagen, las sombras y los reflejos. Compara la misma vista [opaca](renders/lodge_needles_opaque.png) frente a [enmascarada](renders/lodge_needles_mask.png). La iluminación combina el panorama Misty Pines con luces de área y puntuales.
- **Vidrio dieléctrico.** Las ventanas frontales (incluida la triangular bajo el techo) tienen 21 mm de espesor e índice de refracción 1.48. Los rayos se refractan en cada interfaz según la ley de Snell, eligen reflexión o transmisión mediante Fresnel con reflexión interna total y muestrean microfaceta GGX. La absorción volumétrica admite `attenuationColor` y `attenuationDistance` de `KHR_materials_volume`; el seguimiento de medios exige geometría cerrada con normales hacia fuera.
- **Niebla volumétrica.** Dentro de la caja `scene.world.mist` (`center`, `size`), el renderizador muestrea distancias de recorrido libre con coeficiente de extinción `density` (m⁻¹), albedo de dispersión `color` y anisotropía de Henyey–Greenstein `anisotropy` (0 = isotrópico, valores positivos favorecen dispersión frontal).
- **Luz directa y cáusticas.** Las luces puntuales y de área generan un único mapa de fotones por fotograma, muestreando por importancia los triángulos de vidrio según potencia, distancia y área proyectada. Los fotones atraviesan las fronteras reales del vidrio y depositan flujo en la primera superficie difusa o vértice de niebla. Los rayos de sombra directa excluyen caminos con vidrio para evitar doble conteo. Como los paneles planos compensan la refracción en caras paralelas, el enfoque es más visible en la [esfera de vidrio](renders/glass_caustic.png); [tests/test_caustics.py](tests/test_caustics.py) verifica que mover la luz desplaza la mancha cáustica incluso cuando la esfera está detrás de la cámara. `scene.render` admite `caustic_photons` (`10,000`–`4,000,000`) y `caustic_radius` (`0.001`–`2 m`; la niebla usa 6× ese radio). El límite es de 16 rebotes; la luz del panorama y de mallas emisivas solo se calcula desde caminos de cámara.
- **Evolución de versiones.** Las cuatro revisiones de Agent3D comparten cámaras, campo de visión y enfoque. La v2 añadió la superficie trasera y cerró los bordes de la ventana triangular; v3 y v4 comparten exactamente la geometría de v2. La v3 desplazó la niebla detrás de la pared trasera, añadió una luz amplia sobre el bosque y aplicó `exposure_bias` `+0.45 EV` al muelle (antes de la corrección el MAE del muelle era `18.71`; ver [muelle v3 neutral](renders/lodge_dock_neutral.png)). Con cáusticas en v3, el MAE de la terraza bajó `0.06`, el del muelle subió `0.06` y el del lago varió `< 0.01`. La v4 restauró iluminación y niebla originales (`volume_bounces = 0`) con exposición uniforme Cycles `+0.08 EV`, integró `web/misty_pines.hdr` con muestreo 2D CDF, sRGB EOTF exacto, `AgX - Medium High Contrast`, VNDF-GGX con dispersión múltiple en metales, MIS, NEE para mallas emisivas, banderas `visible_glossy`/`visible_transmission`, y eliminó la multiplicación de AO horneado sobre el color base.

| Versión | Lago | Terraza | Muelle |
|---|---|---|---|
| v1 · renderizador previo | [PNG](renders/lodge_agent3d_lake.png) | [PNG](renders/lodge_agent3d_deck.png) | [PNG](renders/lodge_agent3d_dock.png) |
| v2 · óptica nueva, luz original | [PNG](renders/lodge_optics_lake.png) | [PNG](renders/lodge_optics_deck.png) | [PNG](renders/lodge_optics_dock.png) |
| v3 · luz ajustada y niebla trasera | [PNG](renders/lodge_final_lake.png) | [PNG](renders/lodge_final_deck.png) | [PNG](renders/lodge_final_dock.png) |
| v3 · misma luz con cáusticas | [PNG](renders/lodge_caustics_lake.png) | [PNG](renders/lodge_caustics_deck.png) | [PNG](renders/lodge_caustics_dock.png) |
| v4 · AgX, HDRI y nuevos materiales | [PNG](renders/lodge_v4_lake.png) | [PNG](renders/lodge_v4_deck.png) | [PNG](renders/lodge_v4_dock.png) |
| Cycles · referencia guardada | [PNG](renders/lodge.png) | [PNG](renders/lodge_deck.png) | [PNG](renders/lodge_dock.png) |

<img src="renders/lodge_v4_comparison.png" alt="Comparación en tres vistas entre Agent3D v4 y Cycles" width="100%" />

**Comandos de renderizado y reconstrucción** (añade `--size 800x500 --spp 8` para pruebas rápidas; omite `--fetch` una vez descargados y verificados por SHA-256 los recursos de [examples/lodge_sources.json](examples/lodge_sources.json)):

```sh
for view in lake deck dock; do
  .venv/bin/python examples/lodge_photo.py "$view" "renders/lodge_v4_${view}.png" --revision 4
done
.venv/bin/python examples/caustics.py renders/glass_caustic.png
.venv/bin/python examples/lodge_compare.py

# Construir una copia independiente del proyecto
.venv/bin/python examples/lodge.py projects/lodge_copy .runtime/lodge --fetch
.venv/bin/python examples/lodge_photo.py lake renders/lodge_copy.png --project projects/lodge_copy
```

</details>

---

### Diorama del Valle de Montaña

<img src="renders/valley.png" alt="Diorama del Valle de Montaña renderizado con Bob" width="100%" />

Abre **Mountain Valley** en Studio o ejecuta `./start.sh demos/valley`. Un río central con puente de madera conecta seis casas, un molino, un campo, un pasto y un muelle. El clip `valley` de 12 segundos integrado en el GLB anima las aspas del molino, un velero que se balancea y cinco aves en vuelo.

- **Complejidad:** 544 objetos y 265,921 triángulos (las piezas de casas y molino se seleccionan individualmente; los elementos repetidos del terreno se agrupan por material).
- **Archivos:** [Modelo GLB](demos/valley/assembly-001.glb) · [Script generador](examples/valley.py) · Video generado localmente: `renders/valley.mp4`
- **Personalizar:** edita [examples/valley.py](examples/valley.py) y genera una copia con `.venv/bin/python examples/valley.py projects/valley_copy`. Al mover un proyecto editable, conserva `assets/` junto con los archivos GLB y el historial.

---

### Fábrica de Robots y física MuJoCo en vivo

<table>
  <tr>
    <td width="50%"><img src="renders/factory_live.png" alt="Física MuJoCo en vivo de la fábrica de robots en Studio" width="100%" /><br/><sub><b>Física en vivo a 576 Hz</b> · servomotores y contactos en Studio</sub></td>
    <td width="50%"><img src="renders/factory_jam.png" alt="Parada de la prensa por bloqueo con tope en Studio" width="100%" /><br/><sub><b>Prueba de bloqueo con tope</b> · prensa detenida al contactar</sub></td>
  </tr>
</table>

Selecciona **Robot Factory** en Studio o ejecuta `./start.sh demos/factory`. El proyecto almacena dos clips de 20 segundos a 24 fps:

- **v1 (`production`)** — movimiento por fotogramas clave y cinemática de manipuladores de dos eslabones (video local: `renders/factory.mp4`).
- **v2 (`contacts`)** — palé sobre rodillos, 707 piezas y 126,312 triángulos con física MuJoCo pregrabada en [demos/factory/assembly-002.glb](demos/factory/assembly-002.glb) (no requiere dependencias extra para reproducirse; video local: `renders/factory_contacts.mp4`).

Datos: [Telemetría de 5 ejecuciones JSON](renders/factory_contacts.json) · [Resultados de pruebas de actuadores JSON](renders/factory_drives.json)

**Benchmark de física en vivo** (`examples/benchmark_factory_drives.py`, ciclo completo de 18.75 s sin compilación de modelo, red ni renderizado):

| Frecuencia del solver | Tiempo de cálculo (ciclo 18.75 s) | Aceleración vs. tiempo real | Penetración máx. |
|---|---:|---:|---:|
| 288 Hz | 0.82 s | 22.9× | 1.39 mm |
| 576 Hz | 1.43 s | 13.1× | 0.52 mm |
| 1152 Hz | 2.86 s | 6.6× | 0.42 mm |

<details>
<summary><b>Controles en vivo, umbrales de bloqueo y comandos de regeneración</b></summary>

<br/>

En la versión grabada **v2**, MuJoCo simula el torso, ambos pies, la cabeza y la antena bajo gravedad, actuadores y fuerzas de contacto. Las mordazas sujetan la cabeza por fricción; un imán y dos uniones se acoplan al contactar. La prensa fija la cabeza en `7.85 s`, la antena encaja en `11.38 s`, el robot pasa al carro en `12.5 s` y tras cerrarse la compuerta en `18.75 s` las piezas vuelven procedimentalmente. La geometría de contacto está simplificada, las trayectorias de herramientas/palé/carro están prescritas en la v2 grabada y el solver `rigid_body` integrado no ha cambiado.

**Modo interactivo en vivo**: instala `uv pip install -e '.[contacts]'`, ejecuta `./start.sh demos/factory`, cambia a la revisión `contacts` y pulsa **Live Physics** junto a la línea de tiempo. El servidor local avanza MuJoCo a paso fijo `1/576 s` y transmite poses, picos de fuerza por actualización, penetración máxima desde el reinicio y tiempos de bloqueo:

- **12 servomotores con límite de fuerza**: hombro, codo y muñeca en ambos brazos, dos mordazas, prensa, palé de cinta, elevador y carro (compensados por gravedad; los 34 rodillos giran según el avance real del palé). Las autocolisiones entre mecanismos están desactivadas.
- **Resistencia de actuadores**: ajusta el amortiguamiento viscoso en todos los ejes (al 100% y 1 m/s o 1 rad/s iguala la fuerza/par límite). Al pasar el cursor sobre una fila se muestra fuerza y error de seguimiento.
- **Prueba de bloqueo con tope**: coloca un tope rojo frente a la cinta, cualquiera de los brazos o la prensa (contacto desde 1 mm de separación). El bloqueo se activa si la fuerza alcanza **≥ 98%** del límite y el error supera **20 mm / 0.02 rad** durante **≥ 0.1 s** con desplazamiento dentro de **20 mm / 0.02 rad**.
- **Controles y escenarios**: deslizadores en vivo para fricción de mordazas, fricción de pies, gravedad y resistencia (por ejemplo, baja la fricción de agarre a `0.005` en el segundo 2). **Nudge** aplica un impulso hacia el borde (avanza un fotograma si está en pausa); **+1 frame** ejecuta 24 pasos; **Reset** conserva los deslizadores; incluye escenarios nominal, agarre resbaladizo, pies resbaladizos y gravedad lunar. **Exit** vuelve al clip sin alterar el historial ni los GLB.

Antes de añadir actuadores, el ciclo a 576 Hz tardaba `1.22 s` (mediana de 3 ejecuciones). Con 25% de resistencia el montaje terminó; con 70% la prensa se bloqueó en `8.10 s` sin tope añadido. Las cuatro pruebas con tope detuvieron el mecanismo seleccionado (`passed: false` en JSON con detalles en `stall`; unidades `N`/`m` para ejes lineales y `N·m`/`rad` para rotacionales).

```sh
# Benchmark de actuadores sin escribir una revisión
.venv/bin/python examples/benchmark_factory_drives.py /tmp/factory_drives.json

# Verificación UI con Playwright para los controles en vivo
.venv/bin/python tests/factory_live_ui_test.py

# Regenerar un proyecto de fábrica independiente con ambas revisiones y benchmarks
uv pip install -e '.[contacts]'
.venv/bin/python examples/factory.py projects/factory_copy
.venv/bin/python examples/factory_contacts.py projects/factory_copy --expected 1 --benchmark projects/contacts.json
```

Criterios de aprobación en `--benchmark`: las 3 fijaciones activadas, ambos pies en contacto con ambos soportes, error de entrega `< 30 mm`, penetración máxima `< 2 mm`, sin caídas al suelo ni advertencias del solver. Las ejecuciones fallidas se conservan en el informe.

</details>

---

<a id="code-mode"></a>
## Integración para agentes de IA: Code Mode, SDK Python y MCP

| Interfaz | Ideal para | Punto de entrada |
|---|---|---|
| **MCP `run_code`** | Construcciones multipaso, bucles, cálculos, importación y render en un solo turno | `agent3d-mcp <project_dir>` |
| **MCP `assembly`** | Operaciones atómicas individuales (`catalog`, `patch`, `material`, `render_photo`) | `agent3d-mcp <project_dir>` |
| **SDK Python (`Scene`)** | Scripts, pruebas y generadores procedimentales | `from agent3d.sdk import Scene` |
| **CLI** | Comandos puntuales en terminal y CI con salida JSON | `.venv/bin/python -m agent3d.assembly` |
| **API HTTP de Studio** | Visor interactivo, historial, comparación y exportación GLB/GIF/MP4 | `./start.sh --no-browser` |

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

Los clientes MCP sin acceso a shell pueden ejecutar el mismo flujo mediante `run_code(code)` (expone `scene`, `math`, `json`, `print(...)` y el retorno `result = ...`; la E/S de archivos y las importaciones están deshabilitadas). Inicia el servidor stdio con `agent3d-mcp <project_dir>` o `.venv/bin/python -m agent3d.server <project_dir>`.

---

<a id="capabilities"></a>
## Capacidades de Studio 2.1

| Función | Detalles |
|---|---|
| **29 presets de materiales PBR** | Incluye `anodized_black`, `titanium`, `frosted_glass`, `carbon_fiber`, `matte_plastic`, `velvet`, `terracotta`, `obsidian` y `emissive_cyan`. |
| **8 presets de iluminación de estudio** | Incluye `product_white`, `cyberpunk` y `gallery`. |
| **Biblioteca de recursos (`add_asset`)** | `pedestal_round`, `display_plinth`, `studio_backdrop`, `crate_beveled`, `hex_tile`, `arch_frame`, `lamp_spot` y `gear_blank`. |
| **Pasarela de generación de mallas (`generate_mesh`)** | Generador offline integrado o endpoint HTTP externo (`MESH_GEN_URL`, opcional `MESH_GEN_API_KEY`), conectado al flujo de `import_mesh` y verificación `glb_tools`. |
| **API de catálogo** | `GET /api/presets` devuelve todos los materiales, escenas de luz, recursos y generadores disponibles. |

---

<a id="structure"></a>
## Estructura del repositorio

```text
src/agent3d/
├── desk.py               # CLI heredado desk y constantes raíz (HERE, WORK, DEMOS, EXAMPLES, WEB)
├── assembly.py           # Operaciones transaccionales, historial SHA-256, bloqueo y reversión
├── solid.py / graph.py / model.py
│                         # CSG paramétrico (mode=solid), grafo de soportes y solver
├── glb_tools.py / mesh_io.py / mesh_stage.py / physics.py
│                         # E/S y checks glTF 2.0 nativos, UV/Edit/Sculpt/Shape Keys, Rigid Body y Cloth
├── materials.py          # 29 presets PBR, 8 presets de luz, shaders y render de foto Bob
├── assets.py             # Biblioteca procedimental de recursos (add_asset)
├── mesh_gateway.py       # Pasarela offline y HTTP de generación de mallas (generate_mesh)
├── bob_fx.py / bob_views.py / bob_common.py / animate.py
│                         # Escenas procedimentales, vistas orto/iso, animación y exportación de video
├── native_photo.py / native_photo.cpp
│                         # Trazador CPU opcional (Embree 4 + OIDN 2 + OpenMP)
├── gpu_photo.py / gpu_photo.cpp / gpu_photo.comp
│                         # Trazador GPU Vulkan Compute multiplataforma opcional (agent3d_gpu)
├── geo_nodes.py          # Motor Geometry Nodes DAG y campos procedimentales en Python puro
├── rigging.py            # Skinning glTF 2.0, pesos automáticos, IK de 2 huesos, FABRIK y restricciones
├── sculpt.py             # Escultura con 10 pinceles, simetría, máscaras y subdivisión local conforme
├── platform_utils.py     # Bloqueo, búsqueda de Bob, cachés y procesos multiplataforma
├── factory_live.py / factory_physics.py / factory_drives.py
│                         # Gestor de sesión MuJoCo en vivo, mundo físico y modelos de actuadores
├── studio.py             # Servidor HTTP local (proyectos, presets, historial, vistas, GLB/GIF/MP4)
├── sdk.py                # SDK Python de Code Mode (Scene) y run_code_snippet aislado
└── server.py             # Servidor MCP stdio (assembly, run_code, desk)

demos/                    # joint, flange, enclosure, rack, lamp, character, showcase, factory,
                          # valley, lodge, physics, lidar_scan, lidar_pointnet_hag,
                          # lidar_diorama_conflict, demo
examples/                 # Especificaciones JSON, generadores de demos y benchmarks
docs/                     # Referencia técnica concisa en inglés para agentes de IA
tests/                    # Pruebas unitarias, E2E con Playwright y benchmark LLM/VLM
web/                      # Frontend de Studio (WebGL 2 / Three.js)
```

> Los campos `blender_ops` y la acción `blender_op` se mantienen por compatibilidad y se ejecutan íntegramente en Python + Bob.

---

<a id="documentation"></a>
## Documentación

En [docs/](docs/README.md) encontrarás guías de referencia concisas en inglés para desarrolladores y agentes de IA:

| Guía | Contenido |
|---|---|
| [docs/README.md](docs/README.md) | Resumen, selección de interfaz, invariantes y ciclo típico del agente |
| [docs/mcp-and-sdk.md](docs/mcp-and-sdk.md) | Herramientas MCP (`assembly`, `run_code`, `desk`), SDK Python `Scene`, CLI y API HTTP |
| [docs/scene-spec.md](docs/scene-spec.md) | Esquema `mode: "solid"`, primitivas, `ops`, recursos, importaciones y `blender_ops` |
| [docs/materials-lighting-render.md](docs/materials-lighting-render.md) | Presets PBR, shaders, iluminación, niebla, trazador `agent3d`, AgX, HDRI, cáusticas |
| [docs/animation-and-physics.md](docs/animation-and-physics.md) | Fotogramas clave, rigs, IK, `jiggle`, GIF/MP4, `rigid_body`/`cloth`, MuJoCo en vivo |
| [docs/verification-and-troubleshooting.md](docs/verification-and-troubleshooting.md) | Controles automáticos, `faces`/`preview`/`diff`, MAE de Cycles y errores comunes |

---

<a id="verification"></a>
## Verificación y benchmarks

```sh
# Todas las pruebas unitarias
.venv/bin/python -m unittest discover -s tests -p "test_*.py" -v

# Pruebas E2E de interfaz con Playwright
.venv/bin/python tests/studio_test.py
.venv/bin/python tests/v07_ui_test.py
.venv/bin/python tests/v08_ui_test.py
.venv/bin/python tests/v09_ui_test.py
.venv/bin/python tests/v10_ui_test.py
.venv/bin/python tests/factory_live_ui_test.py
.venv/bin/python tests/lodge_ui_test.py

# Benchmarks de proveedores de planificación
.venv/bin/python tests/benchmark_llm.py --provider local
.venv/bin/python tests/benchmark_llm.py --provider mock
# Con credenciales reales de API:
# OPENAI_MODEL=gpt-4.1 OPENAI_API_KEY=... .venv/bin/python tests/benchmark_llm.py --provider openai
# .venv/bin/python tests/benchmark_llm.py --provider all-configured
```

En el entorno predeterminado sin claves no se ejecutaron llamadas reales a LLM en la nube, Codex CLI ni Ollama; el ciclo HTTP y la planificación JSON se verifican con un simulador local mediante `tests/benchmark_llm.py --provider mock`.

---

## Licencia y créditos

Agent3D Studio se distribuye bajo la licencia **[GPL-3.0-or-later](LICENSE)**.

La escena de la Cabaña junto al lago utiliza recursos CC0 de [Poly Haven](https://polyhaven.com/license):
[Rough Wood](https://polyhaven.com/a/rough_wood) · [Stained Pine](https://polyhaven.com/a/stained_pine) · [Black Painted Planks](https://polyhaven.com/a/black_painted_planks) · [Weathered Brown Planks](https://polyhaven.com/a/weathered_brown_planks) · [Forest Ground 04](https://polyhaven.com/a/forest_ground_04) · [Mossy Rock](https://polyhaven.com/a/mossy_rock) · [Rock Moss Set 01](https://polyhaven.com/a/rock_moss_set_01) · [Pine Bark](https://polyhaven.com/a/pine_bark) · [Fir Tree 01](https://polyhaven.com/a/fir_tree_01) · [Fern 02](https://polyhaven.com/a/fern_02) · [Misty Pines](https://polyhaven.com/a/misty_pines).
