# RL Vision — нейросеть, которая видит поле Rocket League

**Первый шаг к боту для Rocket League:** модуль зрения. Нейросеть-детектор
смотрит на кадр игры и находит на нём **мяч**, **синюю** и **оранжевую** машины
(координаты + размеры + уверенность). Работает в реальном времени на CPU,
запускается как обычный `exe` (Windows) или `rlvision` (Linux).

```
ball       score=0.97  center=(131.4, 63.8)  size=(11.2 x 11.4)
car_blue   score=0.98  center=(61.2, 71.5)   size=(21.9 x 18.4)
car_orange score=0.95  center=(158.3, 82.1)  size=(24.1 x 22.7)
```

---

## Что умеет

| Команда | Назначение |
|---|---|
| `rlvision see` | захват экрана/окна Rocket League и детекция в реальном времени (окно с рамками и FPS) |
| `rlvision demo` | демонстрация на синтетических кадрах — проверить, что всё работает, без игры |
| `rlvision image <файл>` | детекция на одном изображении, можно сохранить результат с рамками |
| `rlvision video <файл>` | детекция на видеофайле (пишет размеченное видео) |
| `rlvision eval` | оценка качества (mAP@0.5) на синтетике или на своих размеченных кадрах |
| `rlvision train` | обучение / дообучение сети |
| `rlvision collect` | записать кадры с экрана (для дообучения на своём геймплее) |
| `rlvision autolabel` | автоматически разметить записанные кадры HSV-детектором |
| `rlvision info` | сведения о весах, модели и скорости инференса |

---

## Быстрый старт (Windows)

1. Скачайте `rlvision-windows.zip` со страницы
   [Releases](https://github.com/haloquit32-lgtm/rl-vision/releases/latest)
   и распакуйте в любую папку.
2. Запустите `rlvision.exe` — по умолчанию откроется режим реального времени
   (захват экрана + рамки поверх видео). В окне: **Q/ESC** — выход, **S** — сохранить кадр.
3. Полезные варианты запуска:

```bat
rlvision.exe see --window "Rocket League"     :: захват окна игры (Windows)
rlvision.exe see --region 0,0,1920,1080       :: захват прямоугольной области
rlvision.exe see --save-video out.mp4         :: записать результат в видео
rlvision.exe see --record data\frames         :: сохранить исходные кадры
rlvision.exe demo --frames 8 --out demo.png   :: демо без игры (сохранит картинку)
rlvision.exe info                             :: что за модель, сколько мс/кадр
```

> Требования: Windows 10/11 x64. Видеокарта не нужна — сеть маленькая (≈260 тыс.
> параметров, ~1 МБ весов) и работает на CPU за единицы миллисекунд.

### Запуск из исходников (любая ОС)

```bash
python -m venv .venv && . .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m rlvision.cli info
python -m rlvision.cli demo --frames 4 --out demo.png --no-display
python -m rlvision.cli see --window "Rocket League"
```

---

## Как это устроено

### 1. Синтетический генератор (`rlvision/synth.py`)

Реальных размеченных кадров Rocket League под рукой нет, поэтому поле
рисуется процедурно: перспектива (трапеция), трава с полосами, белая разметка
(центральный круг, штрафные), ворота со свечением, мяч (шар с тенью, бликом и
тёмными панелями) и машины (повёрнутый корпус, кабина, стёкла, колёса, тень).
Случайные: геометрия камеры и pan, цвета, ориентация машин, состав кадра
(объект может быть «за кадром»), постобработка — яркость/контраст/гамма,
цветовой сдвиг, размытие, шум сенсора, JPEG-артефакты.

К каждому кадру автоматически прилагается точная разметка — `bounding-box`'ы,
поэтому ручная разметка не нужна. Скорость генерации — ~10 мс/кадр на одном ядре.

### 2. Модель (`rlvision/model.py`)

Облегчённый **CenterNet** (anchor-free, heatmap-подход), stride 4:

```
вход 3×108×192  →  stem /2  →  ResBlock /4  →  /8  →  /16 → /16
                    →  FPN-слияние /8 и /4  →  голова 1×1
выход 7×27×48:  3 канала heatmap (ball, car_blue, car_orange)
                2 канала log(w), log(h) объекта
                2 канала субпиксельное смещение центра в клетке
```

* **≈258 000 параметров, ~1 МБ весов**, инференс ~3–6 мс/кадр на CPU.
* Потери: focal loss для heatmap (как в CenterNet) + L1 для размеров и смещений
  только в положительных клетках (`rlvision/losses.py`).
* Декодирование: сигмоида → 3×3 max-pool → пики выше порога → размеры `exp(wh)`
  → смещение → NMS (`rlvision/postproc.py`).

### 3. Обучение

```bash
python -m rlvision.train --steps 2600 --batch 16 --lr 1.5e-3 \
    --out rlvision/weights/rlvision.pt --eval-every 200 --val-size 128
```

AdamW + косинусный график с разогревом, батч 16, 2600 шагов, валидация каждые
200 шагов (mAP@0.5 на отдельном синтетическом наборе из 128 кадров с фиксированным seed).
Лучший чекпоинт сохраняется в `rlvision_best.pt`, веса и метрики — в `rlvision.pt`.

**Метрики весов в репозитории** (синтетическая валидация, 128 кадров, IoU 0.5):

| класс | AP@0.5 |
|---|---|
| ball | 0.99+ |
| car_blue | 0.99+ |
| car_orange | 0.99+ |
| **mAP** | **≈0.99** |

*(точные числа последнего обучения см. в `rlvision eval` и в блоке `metrics`
внутри `rlvision/weights/rlvision.pt`)*

### 4. Реальные кадры: дообучение на своём геймплее

Синтетика даёт «понимание» объектов, но реальная картинка (HUD, свет, разные
карты, обзоры) отличается. Пайплайн дообучения уже готов:

```bash
# 1. записать кадры с экрана (например, 60 секунд, 3 кадра/с)
python -m rlvision.cli collect --out data/real --seconds 60 --fps 3 --window "Rocket League"
# 2. разметить HSV-детектором (или поправить вручную JSON-метки в data/real/labels)
python -m rlvision.cli autolabel --data data/real --previews data/previews
# 3. дообучить сеть: синтетика + реальные кадры
python -m rlvision.train --init rlvision/weights/rlvision.pt --real-data data/real --steps 800
```

Формат метки — `data/real/labels/<имя_кадра>.json`:
`{"boxes": [[cls, cx, cy, w, h], ...]}` в пикселях исходного кадра
(`0 = ball`, `1 = car_blue`, `2 = car_orange`).

### 5. Классический HSV-детектор (`rlvision/detector.py`)

Нейросети не нужен GPU, но HSV-бейзлайн полезен как «нулевая точка» и для
авторазметки: пороги по HSV (мяч — светлый, низкая насыщенность; машины — синий
и оранжевый), морфология, фильтры по площади, заполненности и соотношению сторон.

---

## Структура репозитория

```
rlvision/
  config.py          константы: классы, размер входа, пороги, пути
  synth.py           генератор синтетических кадров + разметка
  dataset.py         датасеты (SynthDataset, RealDataset), таргеты CenterNet
  model.py           сеть CenterNet-lite
  losses.py          focal loss + L1-регрессия
  postproc.py        декодирование heatmap, NMS, IoU, AP/mAP
  train.py           цикл обучения, валидация, чекпоинты
  infer.py           Vision: кадр → детекции (батч/одиночный)
  capture.py         захват экрана (mss) и поиск окна Rocket League (Win32)
  detector.py        классический HSV-детектор
  dataset_tools.py   collect / autolabel / сводка по датасету
  visualize.py       отрисовка рамок и подписей
  cli.py             единая команда rlvision
  weights/           веса модели (rlvision.pt)
exe_entry.py         точка входа PyInstaller (без аргументов → see)
rlvision.spec        спецификация PyInstaller (onedir)
scripts/build_exe.py сборка exe + zip-архива
scripts/make_icon.py генератор assets/icon.ico
tests/               pytest-набор (генератор, таргеты, модель, декодер, CLI)
.github/workflows/   ci.yml (тесты) и build-release.yml (сборка exe и релиз)
```

## Сборка exe

```bash
pip install -r requirements-dev.txt
python scripts/build_exe.py            # dist/rlvision/rlvision.exe + dist/rlvision-windows.zip
python scripts/build_exe.py --onefile  # один файл (стартует медленнее)
```

Готовые сборки автоматически делает GitHub Actions (`Build EXE`) при пуше тега
`v*`: Windows- и Linux-архивы прикрепляются к релизу, а собранный `rlvision.exe`
проходит smoke-тест (`info` + `demo`) прямо в CI.

## Ограничения

* Модель обучена на синтетике — на реальных кадрах Rocket League возможны
  пропуски/ложные срабатывания; лечится дообучением (см. раздел 4).
* Классы `car_blue`/`car_orange` — команда по цвету; конкретная модель машины
  не распознаётся.
* Ворота и разметка поля пока не являются классами детекции (они есть в
  синтетике как фон); добавление — расширение `CLASSES` и переобучение.
* Захват — только экран (mss). Чтение состояния игры через API/bakkesmod — следующий шаг.

## Планы (следующие шаги к боту)

1. Трекинг объектов между кадрами (сглаживание координат, скорость мяча).
2. Нормировка координат в систему поля (перспективное преобразование).
3. Предсказание траектории мяча + политика управления (RL/BC-агент).
4. Ввод в игру (клавиатура/геймпад) и цикл «увидел → решил → нажал».

## Лицензия

MIT — см. [LICENSE](LICENSE).
