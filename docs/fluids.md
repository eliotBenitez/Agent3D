# Жидкости, дым и огонь в SDK и MCP 3.3

В MCP найдите `scene.fluid` через `discover` и передайте код в `run_code`. В Python используйте открытый `agent3d.Scene`. Для передачи между вызовами сохраняйте состояние и возвращайте краткий `result`.

## Жидкость

```python
pool = scene.fluid("pool", resolution=[24, 24, 32], cell=0.05, seed=7)
pool.emit_liquid(center=[0.6, 0.6, 1.0], size=[0.4, 0.4, 0.5], velocity=[0, 0, -1])
pool.step(dt=1/120, steps=12, viscosity=0.001, surface_tension=0.00007,
          foam=5, spray=2, cache=True)
result = pool.save()
```

Начало координат `origin` задаёт нижний угол закрытой области, ось Z направлена вверх. Каждая сторона содержит от 4 до 128 ячеек. Размер ячейки `cell` общий для всех осей. Параметр `spacing` в `emit_liquid` задаёт интервал между частицами в долях ячейки от 0.25 до 1. Повторный вызов добавляет жидкость. Ограничение на домен составляет 2 млн маркеров жидкости.

Решатель на CPU использует сетку со скоростями на гранях. Параметр `flip` меняет долю FLIP от 0 (PIC) до 1, по умолчанию 0.95. Вязкость сглаживает поле скорости. Сила поверхностного натяжения зависит от кривизны границы. Для быстрых потоков уменьшайте `dt`, чтобы за шаг частица проходила не более одной ячейки. Автоматического выбора шага нет.

Для получения треугольников установите зависимости `agent3d[modeling]`. Пример создаёт редактируемый объект в модели данных SDK.

```python
from agent3d.bmesh import BMesh

pool = scene.fluid("pool", frame=12)
surface = pool.surface(level=0.45, smoothing=0.75)
mesh = scene.meshes.new("water_mesh", bmesh=BMesh.from_indexed(**surface))
water = scene.objects.new("water", data_name=mesh.name)
bubbles = pool.secondary("foam", "bubbles")
result = {"triangles": len(surface["faces"]), "foam": bubbles.save()}
```

Меш аппроксимирует поверхность по заполнению ячеек. Сглаживание и порог влияют на объём и видимость мелких капель. Пена и брызги возникают у движущейся поверхности и при ударах о стенки. Параметры `foam` и `spray` задают интенсивность в секунду, по умолчанию оба равны нулю. Метод `secondary("spray", "drops")` копирует маркеры в отдельную [систему частиц](hair-and-particles.md).

## Дым и огонь

```python
fire = scene.fluid("fire", resolution=24, cell=0.05, seed=3)
fire.emit_gas([0.6, 0.6, 0.25], [0.2, 0.2, 0.2],
              temperature=1.2, density=0.4, fuel=1.0, velocity=[0, 0, 0.5])
fire.step(steps=16, turbulence=0.3, buoyancy=2, burn_rate=0.8, ignition=0.5)
result = fire.material(density="density", emission="flame",
                       color=[1, 0.3, 0.04], strength=4, sigma_t=2)
```

Газ и жидкость рассчитываются независимо. Поля индексируются по XYZ. Значения `temperature` и `fuel` относительные. При достижении `ignition` расход топлива создаёт тепло и дым. Поле `flame` хранит скорость горения на последнем шаге. Параметры `cooling` и `dissipation` управляют охлаждением и рассеиванием дыма. Для непрерывного источника вызывайте `emit_gas` на каждом шаге.

`material()` сохраняет кадр и возвращает параметры объёма. Любое из полей `density`, `temperature`, `fuel`, `flame` можно назначить на поглощение и свечение. Значение `emission=None` отключает свечение. Цвет свечения задаётся в линейном RGB. Для проверки изображения используйте Colab MCP с L4, проект с сохранённой GLB-ревизией и каталогом `.agent3d/fluids`. Объём обрабатывает CPU-рендерер.

```python
fire = scene.fluid("fire", frame=16)
volume = fire.material(strength=4, sigma_t=2)
result = scene.render_photo(backend="cpu", size="320x240", spp=8,
                            render_v2={"volumes": [volume]})
```

## Кэш и OpenVDB

- `save()` и `scene.fluid("pool", load=True)` работают с именованным снимком. `save_frame()` и `scene.fluid("pool", frame=12)` работают с номером шага. При `cache=True` сохраняется каждый шаг. Имена и номера кадров при повторной записи заменяются. Снимки содержат состояние генератора случайных чисел и лежат вне истории сборки.
- `fire.export_vdb(path, "temperature")` записывает одно скалярное поле на файл через libopenvdb. Для импорта используйте `fire.import_vdb(path, "temperature")`. Необязательный `grid_name` выбирает исходную сетку по имени. Импорт поддерживает неотрицательные FloatGrid с равномерным масштабом, совпадающими центрами ячеек и активными вокселями внутри домена. Поворот и пересчёт разрешения не поддерживаются.
- На Linux для моста нужны компилятор C++17, заголовки и библиотеки OpenVDB, TBB и Imath. Проверка без рендера выполняется командой `.venv/bin/python -m unittest tests.test_v33_fluids -v`.
