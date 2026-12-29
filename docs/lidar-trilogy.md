# Три сцены LiDAR

[Генератор](../examples/lidar_trilogy.py) создаёт одну долину и три шестисекундные анимации. В GLB записаны геометрия, материалы и один клип движения объектов. Траектория камеры и освещение хранятся в соседнем JSON. Для воспроизведения в Agent3D нужны оба файла. Обычный просмотрщик GLB может показывать скрытые под основанием объекты при автоматическом выборе масштаба.

* **valley**. Дрон пересекает долину, за ним последовательно открываются 48 полос облака. Лучи веера иллюстративны. Точки рассчитаны независимо от лучей веера, вертикальными лучами до первого пересечения с треугольником.
* **conflict**. Из попаданий по зданию выбирается ближайшее к углу крыши. Золотой маркер приподнят на 0,048 единицы для видимости. Две дуги изображают конкурирующие классы. Выбор здания задан сценарием.
* **reconstruction**. Четыре класса берутся из семантики исходных поверхностей, к ним добавлены 200 случайных выбросов. После удаления выбросов возвращается исходная геометрия. Сцена иллюстрирует принцип классификации и не измеряет качество модели машинного обучения.

## Сборка

Из корня Agent3D в среде проекта с дополнением `agents` выполните команды ниже. Для пересечений используется Embree через trimesh.

```bash
PYTHONPATH=src python examples/lidar_trilogy.py build
python -m unittest discover -s tests -p test_lidar_trilogy.py -v
```

В каталоге `renders/lidar_trilogy/scenes` появятся три пары файлов и `survey.json` со статистикой попаданий. Сборка использует фиксированные начальные значения генераторов случайных чисел.

## Рендеринг через colab-mcp

Для этого прогона выбран T4 по указанию пользователя. В Colab необходимы Vulkan с драйвером NVIDIA, glslangValidator, g++, GLM, Embree 4, Open Image Denoise 2 и ffmpeg. В проверенной среде использованы Embree 4.3.3, OIDN 2.3.3 и драйвер 580.82.07. ICD указывает на `/usr/lib64-nvidia/libEGL_nvidia.so.0`. Убедитесь, что `vulkaninfo --summary` показывает нужную видеокарту. Из корня загруженной копии проекта в Colab запустите

```bash
export PYTHONPATH=src AGENT3D_DENOISER=oidn
python examples/lidar_trilogy.py preview
python examples/lidar_trilogy.py render
```

Режим preview сохраняет по шесть пробных кадров с частотой 1 кадр/с. Режим render создаёт три чистых MP4 по 144 кадра, 1280×720, 24 кадра/с, 10 выборок на пиксель. Параметр `--out` задаёт общий каталог для всех трёх команд.

## Монтаж

Для общей версии используется [дорожка титров](../examples/lidar_trilogy.ass). Нужны FFmpeg с libass и шрифт Rubik. Из корня проекта после переноса файлов из Colab выполните

```bash
cd renders/lidar_trilogy
printf "file 'scenes/%s.mp4'\n" valley conflict reconstruction > clips.ffconcat
ffmpeg -f concat -safe 0 -i clips.ffconcat -filter_complex "$(cat titles.ffgraph)" -c:v libx264 -preset slow -crf 16 -pix_fmt yuv420p -movflags +faststart lidar-trilogy.mp4
```
