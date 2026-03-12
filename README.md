# Anime Recommender System

Контентно-ориентированная система рекомендаций аниме, построенная поверх собственного пайплайна **сопоставления отзывов с тайтлами аниме**.

Этот проект выходит за рамки стандартного recommender-проекта: перед генерацией рекомендаций в нём сначала строится очищенный и связанный датасет на основе метаданных аниме и текстов отзывов, затем создаются item-level и review-level представления, после чего сравниваются несколько версий рекомендательной системы с помощью offline QA evaluation.

## Почему этот проект интересен

Большинство учебных проектов по рекомендациям стартуют с уже идеально подготовленного датасета.  
Здесь это не так.

Полный пайплайн включает:

- сопоставление отзывов с тайтлами аниме
- генерацию признаков на основе метаданных и отзывов
- контентно-ориентированную рекомендательную систему
- несколько экспериментальных запусков recommender-а
- offline QA evaluation и разбор сложных кейсов

В результате этот репозиторий — не один скрипт с моделью, а полноценный end-to-end pipeline: от подготовки данных до экспериментов и оценки качества.

---

## Обзор проекта

Проект состоит из двух крупных подсистем.

### 1. Пайплайн сопоставления отзывов с аниме

Перед построением recommender-системы был реализован отдельный пайплайн, который связывает записи отзывов с конкретными аниме-тайтлами.  
Этот этап включает:

- извлечение и нормализацию английских названий
- exact и fuzzy matching
- fallback-сопоставление по русским названиям
- ручную консолидацию меток
- score-based поддержку для автоматического и полуавтоматического матчинга

Этот этап был необходим, чтобы превратить сырые отзывы в пригодный для дальнейшего моделирования датасет.

### 2. Контентно-ориентированный recommender аниме

После построения связанного датасета `anime-review pairs` была собрана рекомендательная система, которая использует:

- представления на основе метаданных
- представления на основе отзывов
- retrieval по similarity
- offline QA evaluation
- сравнение нескольких recommender run'ов

Итог — структурированный рекомендательный пайплайн с воспроизводимыми скриптами и сохранёнными артефактами оценки.

---

## Структура репозитория

```text
project-2-anime-recommender/
├── README.md
├── requirements.txt
├── .gitignore
│
├── src/
│   ├── recommender/
│   │   ├── build_recommender_best.py
│   │   └── app_title_to_recs.py
│   │
│   ├── evaluation/
│   │   └── qa_runner.py
│   │
│   └── data_prep/
│       ├── build_en_keys_and_matches.py
│       ├── build_auto_and_queue.py
│       ├── labels_merge.py
│       ├── train_score_v2.py
│       ├── final_merge.py
│       ├── build_rev_feature_pipeline_best.py
│       └── build_ext_feature_pipeline_best.py
│
├── experiments/
│   ├── build_recommender_best_run_10.py
│   ├── build_recommender_best_run_11.py
│   ├── build_recommender_best_run_12.py
│   └── build_recommender_best_run_14.py
│
├── results/
│   ├── run_10/
│   ├── run_11/
│   ├── run_12/
│   └── run_14/
│
├── notebooks/
│   └── kaggle_experiments_overview.ipynb
│
├── docs/
│   ├── methodology.md
│   ├── data_pipeline.md
│   └── experiments.md
│
└── assets/
    ├── pipeline_diagram.png
    ├── kaggle_run_screenshot.png
    └── tableau_run_comparison_dashboard.png
```

---

## Основной проект и экспериментальная часть

Репозиторий специально разбит на несколько слоёв.

### Core project

Главный showcase-слой, который стоит смотреть в первую очередь:

- `src/recommender/build_recommender_best.py`
- `src/recommender/app_title_to_recs.py`
- `src/evaluation/qa_runner.py`
- `results/` с итоговыми артефактами
- `README.md`

### Research / experiments

Альтернативные реализации recommender-а и экспериментальные run'ы:

- `experiments/build_recommender_best_run_10.py`
- `experiments/build_recommender_best_run_11.py`
- `experiments/build_recommender_best_run_12.py`
- `experiments/build_recommender_best_run_14.py`

### Data preparation / Kaggle workflow

Скрипты подготовки данных, вспомогательные артефакты и исследовательская часть:

- `src/data_prep/`
- `notebooks/`
- `docs/`

Такая структура делает репозиторий читаемым, но при этом сохраняет глубину проделанной работы.

---

## Основные скрипты

### Recommender

- `src/recommender/build_recommender_best.py`  
  Основная реализация рекомендательной системы.

- `src/recommender/app_title_to_recs.py`  
  CLI-скрипт для получения рекомендаций по введённому названию аниме.

### Evaluation

- `src/evaluation/qa_runner.py`  
  Скрипт для offline QA / evaluation, сравнения качества рекомендаций и разбора сложных случаев.

### Data preparation

- `src/data_prep/build_en_keys_and_matches.py`
- `src/data_prep/build_auto_and_queue.py`
- `src/data_prep/labels_merge.py`
- `src/data_prep/train_score_v2.py`
- `src/data_prep/final_merge.py`
- `src/data_prep/build_rev_feature_pipeline_best.py`
- `src/data_prep/build_ext_feature_pipeline_best.py`

Эти скрипты отвечают за этапы матчинга, подготовки данных и генерации признаков, необходимых до запуска recommender-а.

---

## Пайплайн рекомендаций

Высокоуровневый workflow выглядит так:

```text
Raw anime metadata + reviews
        ↓
Review-to-anime linkage
        ↓
Clean linked dataset
        ↓
Feature generation
        ↓
Content-based recommender
        ↓
Offline QA evaluation
        ↓
Run comparison + failure analysis
```

---

## Pipeline diagram

![Pipeline Diagram](assets/pipeline_diagram.png)

---

## Примеры работы системы

В `assets/kaggle_run_screenshot.png` показаны три характерных сценария работы `app_title_to_recs.py`:

1. **Обещанный Неверленд** — пример сильной recommendation-выдачи.
2. **Тетрадь сметри** — пример устойчивости к noisy input и работе с опечаткой.
3. **Легенда об Ангеле** — пример уверенного auto-match для менее частотного тайтла.

![Example Run](assets/kaggle_run_screenshot.png)

---

## QA dashboard

Для сравнения run'ов, quality checks и анализа сложных кейсов была собрана отдельная визуализация в Tableau.

![QA Dashboard](assets/tableau_run_comparison_dashboard.png)

---

## Финально выбранный run

Лучшие offline QA-метрики среди сохранённых запусков показал **run_14**.

Сравнение QA summary по сохранённым версиям:

| Run | Hit@5 | Hit@10 | MRR@10 | nDCG@10 |
|-----|------:|-------:|--------:|--------:|
| run_10 | 0.30 | 0.60 | 0.340 | 0.195 |
| run_11 | 0.30 | 0.60 | 0.284 | 0.173 |
| run_12 | 0.30 | 0.60 | 0.257 | 0.162 |
| run_14 | **0.50** | **0.70** | **0.404** | **0.244** |

Это означает, что:
- matching quality между run'ами осталась стабильной
- основной прирост произошёл именно на этапе recommendation quality
- `run_14` является сильнейшей сохранённой версией по offline evaluation

`results/run_14/` содержит лучшие evaluation-артефакты среди сохранённых запусков, а остальные run'ы оставлены в репозитории как исследовательские итерации и база для сравнения.

---

## Evaluation

В проекте есть отдельный offline QA runner для оценки качества рекомендаций.

Артефакты в `results/` могут включать:

- `qa_summary.json`
- `matching_results.csv`
- `recs_results.csv`
- `run_meta.json`
- `worst_cases.txt`

Этот слой особенно важен: проект не заканчивается на генерации рекомендаций, а явно фиксирует результаты run'ов и failure cases.

### Что оценивается

В зависимости от конкретного run-а, оценка может включать:

- релевантность рекомендаций
- качество матчинга
- согласованность рекомендаций для похожих тайтлов
- сложные и неудачные кейсы
- сравнительное качество разных версий системы

---

## Анализ ошибок

Одна из сильных сторон проекта в том, что recommender здесь не рассматривается как “чёрный ящик”.

Структура репозитория позволяет разбирать ошибки через сохранённые артефакты:

- QA summaries
- таблицы с recommendation results
- файлы с worst-case примерами

Worst-case analysis показал, что наиболее сложными остаются запросы, связанные с:
- franchise drift
- tone / genre drift
- экспериментальными или трудно кластеризуемыми тайтлами
- случаями, где top-1 recommendation выглядит менее ожидаемо, чем при более устойчивых запросах

Это делает проект более реалистичным с точки зрения applied ML / recommender systems engineering.

---

## Данные

Проект использует два основных типа исходных данных:

- метаданные аниме
- отзывы пользователей об аниме

Сырые исходные датасеты не включены в этот репозиторий.
Исходные таблицы метаданных и отзывов хранились и обрабатывались в среде Kaggle.

В работе использовались:
- **7774** записей аниме в исходной таблице метаданных
- **73216** отзывов в исходной таблице
- **66491** автоматически полученных review-to-title связок после этапа linkage
- итоговое покрытие связки составило около **90.81%** отзывов

Связанный датасет после этапов linkage и merge использовался как основа для feature generation и recommender pipeline.

Большие исходные файлы и промежуточные артефакты намеренно исключены из GitHub, чтобы репозиторий оставался компактным и был сфокусирован на коде, документации, evaluation и итоговых результатах.

---

## Kaggle environment

Изначально проект разрабатывался и запускался в среде Kaggle.

Kaggle использовался для:

- исследовательской работы
- тяжёлой предобработки
- итеративных экспериментов
- экспорта скриптов из notebook workflow в отдельные `.py` файлы

Ноутбук в папке `notebooks/` стоит воспринимать как исследовательское приложение к проекту, а не как основную точку входа.

---

## Экспериментальные run'ы

В репозитории сохранено несколько вариантов recommender-а и несколько папок с результатами, соответствующих разным запускам.

Экспериментальные версии recommender-а лежат в:

- `experiments/build_recommender_best_run_10.py`
- `experiments/build_recommender_best_run_11.py`
- `experiments/build_recommender_best_run_12.py`
- `experiments/build_recommender_best_run_14.py`

Артефакты результатов лежат в:

- `results/run_10/`
- `results/run_11/`
- `results/run_12/`
- `results/run_14/`

Это позволяет сравнивать разные итерации системы и отслеживать, как изменения в признаках, retrieval-логике или reranking влияют на качество рекомендаций.

---

## Как запустить

### 1. Установить зависимости

```bash
pip install -r requirements.txt
```

### 2. Подготовить входные данные / признаки

В зависимости от локальной конфигурации это может включать запуск data preparation и feature generation скриптов из `src/data_prep/`.

### 3. Построить / запустить основной recommender

```bash
python src/recommender/build_recommender_best.py
```

### 4. Запустить CLI для получения рекомендаций по названию аниме

```bash
python src/recommender/app_title_to_recs.py
```

### 5. Запустить offline evaluation

```bash
python src/evaluation/qa_runner.py
```

> Примечание: точные пути и необходимые входные файлы зависят от локальной среды, особенно если воспроизводить исходный Kaggle workflow.

---

## Что демонстрирует этот репозиторий

Этот проект показывает несколько практических навыков сразу:

- преобразование сырых данных в пригодный для рекомендаций датасет
- построение многошагового data preparation pipeline
- работу с title matching и review linkage
- генерацию признаков на основе метаданных и отзывов
- организацию экспериментальных версий recommender-а в воспроизводимые скрипты
- оценку нескольких run'ов вместо одного “финального” результата
- умение структурировать репозиторий так, чтобы он был и читаемым, и технически содержательным
- умение визуализировать результаты и quality checks в Tableau

---

## Что можно улучшить дальше

Возможные следующие улучшения:

- более чистая config-driven работа с путями
- упаковка скриптов в переиспользуемый модуль
- более формальный experiment tracking
- более подробная документация по схемам данных
- расширение набора evaluation metrics
- лёгкий demo-интерфейс для интерактивного получения рекомендаций

---

## Для быстрого просмотра

Если ты смотришь этот репозиторий в первый раз, лучше идти в таком порядке:

1. `README.md`
2. `src/recommender/`
3. `src/evaluation/`
4. `results/run_14/`
5. `assets/tableau_run_comparison_dashboard.png`
6. `experiments/`
7. `src/data_prep/`

Такой порядок отражает разницу между **основным showcase-слоем** и **более глубокой инженерной / исследовательской частью**.

---

## Автор

Nikita Sadovoy
