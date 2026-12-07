# ФильмРейтинг

У фильма одна пятёрка, у другого — среднее 4,5 по сотне голосов. Кто окажется выше в топе и какой балл точнее предскажет следующую оценку? В проекте это два отдельных эксперимента. Топы строятся по прошлым голосам, точность проверяется на следующих по времени.

[Печатный отчёт](film-rating.pdf) · [Интерактивный разбор](runs/main/report.html) · [Полный отчёт с таблицами](runs/main/report.md) · [Памятка для защиты](DEFENSE.md)

## Запуск на своём компьютере

Откройте терминал в папке `1_Проект_RatingFilm` рядом с `run.py`. Проверенная версия — Python 3.11; версии из `requirements.txt` ставятся на Python 3.10–3.12. На Python 3.13 с более новыми numpy, pandas и matplotlib проект тоже проверен и даёт те же таблицы. Команды выполняются на CPU.

```sh
python -m pip install -r requirements.txt
python run.py --profile quick
python run.py --profile main
```

`quick` проверяет небольшой набор. `main` создаёт 200 фильмов, 1 000 зрителей и 20 000 оценок, затем строит таблицы, рисунки и оба отчёта в `runs/main/`. Для сверки с готовыми файлами можно направить новый запуск в другую папку: `python run.py --profile main --output runs/repeat`. Таблицы CSV, которые записывают `run.py` и `generate.py`, получают одинаковые переносы строк на любой ОС, поэтому их можно сравнивать с репозиторием побайтно.

### Порядок «сначала выбор, потом тест»

```sh
python run.py --profile main --until validation --output runs/stage
```

Команда строит топы и выбирает α на валидации. В `data/ratings.csv` попадают только обучение и валидация. Тестовые прогнозы и метрики не создаются. Для этого этапа укажите новый каталог. Полный запуск без `--until` повторяет выбор α и затем считает метрики на тесте.

Запасной профиль из задания запускается командой `python run.py --profile fallback`. В нём 60 фильмов, 100 зрителей и 3 000 оценок. Если основной вариант не укладывается в доступное время или память, переход согласуют с преподавателем до открытия теста. **На зачёт сдаётся основной вариант (`main`).** Переход на запасной вариант не понадобился и с преподавателем не согласовывался; его результаты в `runs/fallback/` приложены только для демонстрации того, что запасной профиль работает. [Измерения времени и памяти](EXPERIMENTS.md)

Проверить расчёты по сохранённым CSV можно отдельно: `python verify_results.py --profile main`. Этот скрипт пересчитывает прогнозы через стандартную библиотеку Python.

## Отдельная выгрузка данных

Из корня проекта после установки зависимостей запустите генератор с новым выходным каталогом. Профиль `main` использует seed `20261118` из `config.json`.

```sh
python generate.py --profile main --output runs/main-data
python verify_data.py --profile main --data-dir runs/main-data --include-private
```

Готовые таблицы основного прогона лежат в [runs/main/data](runs/main/data). Их можно проверить командой `python verify_data.py --profile main --include-private` на Python 3.11 без установки зависимостей. Для аналитики и моделей используются `movies.csv`, `users.csv` и `ratings.csv`. В подкаталоге `private/` лежат скрытые параметры симуляции для проверки генерации.

## Оценка качества и QA

```sh
python -m unittest discover -s tests -v
python evaluation.py --profile main --output qa/repeat
```

Модуль `evaluation.py` проверяет сохранённые данные команды, повторяемость генерации
и оценки, затем сохраняет таблицы метрик, ошибки по группам и журнал запуска.
Результаты контрольной проверки — в `qa/main/`, вывод тестов — в `qa/test_evaluation.txt`.
Папка вывода должна быть новой. Подробное соответствие обязанностям роли — в [QA.md](QA.md).

## Как устроена работа

| Что искать | Где лежит |
| --- | --- |
| Параметры генерации, seed, кандидаты α | [config.json](config.json) |
| Как получается одна оценка, схема таблиц и допущения | [DATA.md](DATA.md), [generate.py](generate.py) |
| Три прогноза, четыре топа, деление по времени | [analysis.py](analysis.py) |
| Интервалы по фильмам и разбор промахов | [research.py](research.py) |
| Весь эксперимент от генератора до отчёта | [run.py](run.py) |
| Поштучные прогнозы на тесте | [test_predictions.csv](runs/main/results/test_predictions.csv) |
| Ошибки по группам и результаты проверок | [test_metrics.csv](runs/main/results/test_metrics.csv), [checks.csv](runs/main/results/checks.csv) |
| Проверка сохранённых CSV и показатели генератора | [verify_data.py](verify_data.py), [generator_profile.csv](runs/main/results/generator_profile.csv) |
| Распределение оценок, популярность, топы и жанры | [FilmRating_Analysis.ipynb](FilmRating_Analysis.ipynb), графики в [analysis/figures](analysis/figures) |
| Отдельная оценка качества, тесты и журнал | [evaluation.py](evaluation.py), [tests](tests), [qa](qa), [QA.md](QA.md) |
| Сравнения и журнал запусков | [EXPERIMENTS.md](EXPERIMENTS.md) |
| Фамилии и фактический вклад | [TEAM.md](TEAM.md) |

Раздел о вкладе берётся из `TEAM.md` при запуске. Ноутбук анализа открывается в Jupyter из корня репозитория и использует данные `runs/main/data`; Jupyter в `requirements.txt` не входит (`python -m pip install notebook`). Печатный отчёт можно пересобрать отдельно из сохранённых CSV и PNG: `python -m pip install reportlab==4.4.9`, затем `python make_handout.py`. Основной эксперимент использует только зависимости из `requirements.txt`.
