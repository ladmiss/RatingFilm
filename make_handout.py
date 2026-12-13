"""Отчёт основного эксперимента на основе сохранённых CSV."""

import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from xml.sax.saxutils import escape

import matplotlib
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "runs" / "main" / "results"
W, H = 864, 540
M = 48
BODY = W - 2 * M
INK = "#181D25"
RED = "#852437"
GRAY = "#435063"
RULE = "#BDC3CA"


def fonts():
    folder = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    for name in ("DejaVuSans", "DejaVuSans-Bold", "DejaVuSerif", "DejaVuSerif-Bold"):
        pdfmetrics.registerFont(TTFont(name, str(folder / (name + ".ttf"))))


def read(name):
    with (RESULTS / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def num(value, digits=4):
    return f"{float(value):.{digits}f}".replace(".", ",").replace("-", "−")


def count(n):
    return f"{int(n):,}".replace(",", " ")


def date(s):
    return ".".join(s.split("-")[::-1])


def team():
    rows = (ROOT / "TEAM.md").read_text(encoding="utf-8-sig").splitlines()
    table = [line for line in rows if line.startswith("|")][2:]
    return [[x.strip().replace(chr(96), "") for x in line.strip("|").split("|")] for line in table]


class Report:
    def __init__(self, path):
        self.c = Canvas(str(path), pagesize=(W, H), invariant=1, lang="ru-RU")
        self.c.setTitle("ФильмРейтинг. Устойчивость средних оценок фильмов")
        self.c.setSubject("Учебный проект по анализу синтетических данных")
        self.c.setAuthor(", ".join(row[0] for row in team()))
        self.page = 0

    def line(self, x, y, end, color=RULE, weight=0.65):
        self.c.setStrokeColor(HexColor(color))
        self.c.setLineWidth(weight)
        self.c.line(x, H - y, end, H - y)

    def label(self, x, y, text, size=15, color=INK, bold=False, align="left",
              font="DejaVuSans", limit=None):
        face = font + ("-Bold" if bold else "")
        length = pdfmetrics.stringWidth(str(text), face, size)
        if limit and length > limit + 0.1:
            raise ValueError(f"Стр. {self.page}. Ширина {length:.1f} > {limit} у {text}")
        left = x - length * {"left": 0, "right": 1, "center": 0.5}[align]
        if left < M - 1 or left + length > W - M + 1:
            raise ValueError(f"Стр. {self.page}. Поля у {text}")
        self.c.setFillColor(HexColor(color))
        self.c.setFont(face, size)
        self.c.drawString(left, H - y, str(text))

    def text(self, y, text, size=17, *, x=M, width=BODY, color=INK, until=480):
        style = ParagraphStyle("body", fontName="DejaVuSerif", fontSize=size,
                               leading=size * 1.36, textColor=HexColor(color))
        p = Paragraph(escape(text), style)
        _, height = p.wrap(width, H)
        if y + height > until:
            raise ValueError(f"Стр. {self.page}. Конец {y + height:.1f} > {until} у {text[:50]}")
        p.drawOn(self.c, x, H - y - height)

    def start(self, topic, title, source, size=26):
        if self.page:
            self.c.showPage()
        self.page += 1
        key = str(self.page)
        self.c.bookmarkPage(key)
        self.c.addOutlineEntry(title, key)
        self.label(M, 34, "ФильмРейтинг", 13, RED, True)
        self.label(W - M, 34, topic, 13, GRAY, align="right")
        self.line(M, 46, W - M, RED, 1)
        self.label(M, 91, title, size, bold=True, font="DejaVuSerif")
        self.line(M, 492, W - M)
        self.label(M, 516, source, 11.5, GRAY, limit=BODY - 65)
        self.label(W - M, 516, self.page, 13, RED, True, "right")

    def table(self, y, headers, rows, widths, *, left=1, size=15, step=34, selected=None):
        assert len(headers) == len(widths) and sum(widths) == BODY
        self.line(M, y, W - M, INK, 1)
        for i, row in enumerate([headers] + rows):
            x = M
            assert len(row) == len(widths)
            for k, (v, width) in enumerate(zip(row, widths)):
                highlight = (i - 1 == selected) and i != 0
                anchor = x + 7 if k < left else x + width - 7
                self.label(anchor, y + step / 2 + 5, v, size if i else min(13.5, size),
                           RED if highlight else INK, highlight or not i,
                           "left" if k < left else "right", limit=width - 13)
                x += width
            y += step
            edge = i in (0, len(rows))
            self.line(M, y, W - M, INK if edge else RULE, 0.8 if edge else 0.4)
        return y

    def fraction(self, x, y, width, numerator, denominator):
        self.label(x, y - 10, numerator, 19, RED, align="center", font="DejaVuSerif")
        self.line(x - width / 2, y, x + width / 2, RED, 1.15)
        self.label(x, y + 23, denominator, 19, RED, align="center", font="DejaVuSerif")


def main():
    fonts()
    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    profile = cfg["profiles"]["main"]
    events = read("../data/ratings.csv")
    split = read("split.csv")
    train, val, test = [int(r["n_events"]) for r in split]
    mu = mean(float(r["rating"]) for r in events[:train])
    history = train + val
    val_rows = [r for r in read("validation_metrics.csv") if r["method"] == "smoothed_mean"]
    alpha = int(next(r["alpha"] for r in val_rows if r["selected"] == "True"))
    names = ["popularity", "raw_mean", "mean_min_20", "smoothed"]
    tops = [read(f"rankings/{k}.csv") for k in names]
    popular, raw, threshold, smoothed = tops
    groups = ["Все", "0", "1–9", "10+"]
    methods = ["global_mean", "movie_mean", "smoothed_mean"]
    scores = {(r["group"], r["method"]): r for r in read("test_metrics.csv")}
    intervals = {r["group"]: r for r in read("paired_intervals.csv")}
    rare = intervals["1–9"]
    top, stable = raw[0], smoothed[0]
    lookup = [{r["movie_id"]: r for r in t} for t in tops]
    ranks = [{r["movie_id"] for r in t[:10]} for t in tops]

    report = Report(ROOT / "film-rating.pdf")
    r = report
    r.start("СПбГУ     Матмех     ИИНОД", "Устойчивость средних оценок фильмов",
            "Тема 4. Синтетические данные за 12 условных месяцев. Параметры в config.json.")
    r.text(116, f"У фильма «{top['title']}» одна пятёрка. У фильма «{stable['title']}» "
           f"средний балл {num(stable['raw_mean'], 2)} по {stable['n_ratings']} оценкам. "
           "Как предсказать оценку следующего зрителя?", 19, until=206)
    r.table(217, ["Таблица", "Строк", "Что хранится в одной строке"], [
        ["movies", count(profile["movies"]), "Фильм, вымышленное название и жанр"],
        ["users", count(profile["users"]), "Идентификатор зрителя"],
        ["ratings", count(len(events)), "Зритель, фильм, дата, оценка и номер события"],
    ], [158, 111, 499], left=3, step=33)
    r.text(369, "Проверяем две гипотезы. Первая — среднее фильма даёт меньшую ошибку, чем "
           "общее среднее по каталогу. Вторая — для фильмов с 1–9 голосами сглаживание "
           "улучшает прогноз.", 16.8, until=446)
    r.label(M, 473, "     ".join(" ".join(n.split()[:2]) for n, _ in team()), 14.5, RED)

    r.start("Данные и разбиение", "Как получены 20 000 оценок",
            "generate.py, analysis.py, runs/main/results/split.csv. Единица времени — день.")
    r.text(112, "У фильма есть базовый балл и независимый вес популярности. Чем больше вес, "
           "тем чаще выбирается фильм. Одну пару зрителя и фильма можно выбрать только раз.",
           16.5, until=185)
    r.label(W / 2, 214, "Исходный балл = базовый балл + смещение зрителя + шум", 18,
            RED, align="center", font="DejaVuSerif")
    r.text(231, "Оценки округляем с шагом 0,5 и ограничиваем шкалой от 1 до 5. "
           "Базовый балл и смещение постоянны. При прогнозе оба скрыты.", 16.3, until=284)
    r.table(290, ["Часть", "Первая дата", "Последняя дата", "Событий", "Назначение"],
            [[name, date(d["start"]), date(d["end"]), count(d["n_events"]), task]
             for d, name, task in zip(split, ["Обучение", "Валидация", "Тест"],
                                       ["Рейтинги", "Выбор α", "Проверка прогноза"])],
            [141, 141, 167, 107, 212], left=5, step=31, size=14.5)
    r.text(430, "Границы проходят между днями. Если на границу попало несколько оценок "
           "с одной датой, все они остаются в более раннем периоде.", 15.5)

    r.start("Рейтинги по обучающей части", "Четыре способа выбрать лидера",
            "Рейтинги в runs/main/results/rankings/. При равенстве выше фильм с меньшим movie_id.")
    r.text(116, f"Сравнили два топ-10 по {count(train)} оценкам обучения. В рейтингах по популярности и "
           f"по среднему баллу совпало {len(ranks[0] & ranks[1])} фильмов. "
           "Популярность здесь измеряем числом голосов.", 16.5, until=199)
    labels = ["Число оценок", "Средний балл", "Средний при n ≥ 20", "Сглаженный балл"]
    r.table(202, ["Критерий", "Лидер", "Голосов", "Среднее", "Сглаженное"],
            [[name, t[0]["title"], count(t[0]["n_ratings"]), num(t[0]["raw_mean"], 2),
              num(t[0]["smoothed_mean"], 2)] for name, t in zip(labels, tops)],
            [202, 217, 96, 114, 139], left=2, step=34)
    few = sum(int(t["n_ratings"]) < 10 for t in raw[:10])
    r.text(393, f"У {few} из 10 лидеров по среднему меньше десяти голосов. "
           f"Порог в 20 голосов оставляет {len(threshold)} фильмов из {len(popular)}. "
           "Сглаживание сохраняет весь каталог.", 16.5)

    r.start("Популярность и жанры", "Почему у детективов среднее выше?",
            "genres.csv и rankings/raw_mean.csv. Оба средних рассчитаны на обучении.")
    genre_rows = []
    for g in read("genres.csv"):
        values = [float(t["raw_mean"]) for t in raw if t["genre"] == g["genre"]]
        genre_rows.append([g["genre"], g["n_movies"], len(values), count(g["n_events"]),
                           num(g["mean_rating"], 2), num(mean(values), 2)])
    r.text(112, "В первом расчёте у каждой оценки одинаковый вес. Во втором берём одно "
           "среднее от каждого фильма с оценками. Тогда популярные фильмы "
           "меньше влияют на результат.", 16.3, until=192)
    r.table(198, ["Жанр", "В каталоге", "С оценками", "Голосов", "По голосам", "По фильмам"],
            genre_rows, [160, 115, 129, 100, 133, 131], selected=0, step=30.5, size=14.5)
    detective = [x for x in popular if x["genre"] == "Детектив"]
    share = sum(int(t["n_ratings"]) for t in detective if t["movie_id"] in {"62", "76", "136"}) / sum(int(t["n_ratings"]) for t in detective)
    r.text(399, f"Детективы № 62, 76 и 136 собрали {share:.0%} голосов жанра. "
           "У всех трёх средний балл выше четырёх. Жанр в формулу оценки не входит, "
           "поэтому по этой таблице нельзя судить о вкусах зрителей.", 16)

    r.start("Сравнение прогнозов", "Как выбрать силу сглаживания",
            "analysis.py, validation_metrics.csv. У всех кандидатов одна и та же история и валидация.")
    r.text(110, "Пусть S — сумма оценок фильма, n — их число, μ — общее среднее. "
           "Сравним μ, среднее фильма S / n и сглаженный прогноз. Если n = 0, "
           "во всех трёх случаях берём μ.", 16, until=185)
    r.label(M, 219, "Сглаженный прогноз  =", 17)
    r.fraction(355, 212, 136, "S + α × μ", "n + α")
    r.label(466, 219, "Пример", 15, GRAY)
    r.fraction(641, 212, 138, "8 + 2 × 3", "2 + 2")
    r.label(730, 219, "= 3,5", 21, RED)
    r.table(264, ["Коэффициент α", "Оценок на валидации", "RMSE", "MAE"],
            [[x["alpha"], count(x["n_events"]), num(x["rmse"]), num(x["mae"])] for x in val_rows],
            [192, 230, 173, 173], step=31, selected=next(i for i, x in enumerate(val_rows)
                                                      if x["selected"] == "True"))
    r.text(410, f"Минимум RMSE получен при α = {alpha}. Если разница с минимумом не больше "
           "0,001, выбираем больший α. Здесь остальные варианты за пределами допуска.", 16)

    r.start("Изменения в рейтинге", "Что меняют пять условных голосов",
            "rankings/raw_mean.csv, rankings/smoothed.csv и top_overlap.csv. Состав десяток сравниваем попарно.")
    r.text(111, f"Среднее по обучению μ ≈ {num(mu, 3)}. Для «Соли на карте» получаем "
           f"(5 + {alpha} × {num(mu, 3)}) / (1 + {alpha}) ≈ {num(top['smoothed_mean'], 2)}. "
           "Чем больше голосов у фильма, тем меньше вес этой поправки.", 16.3, until=190)
    r.table(195, ["Фильм", "Голосов", "Балл до", "После", "Место до", "После"],
            [[s["title"], s["n_ratings"], num(s["raw_mean"], 2), num(s["smoothed_mean"], 2),
              lookup[1][s["movie_id"]]["rank"], lookup[3][s["movie_id"]]["rank"]]
             for s in (top, stable)], [228, 111, 108, 100, 119, 102], step=32)
    r.label(M, 329, "Сколько фильмов совпало в двух топ-10", 16.5, bold=True)
    r.label(M, 359, "Обычное среднее", 13, GRAY)
    r.label(M, 389, "Со сглаживанием", 13, RED)
    for i, row in enumerate(read("top_overlap.csv")):
        x = M + 175 + 202 * i
        for line, name, color in [(0, "raw_overlap", GRAY), (1, "smoothed_overlap", RED)]:
            v = int(row[name])
            y = 354 + 30 * line
            r.line(x, y, x + 141, "#E4E6E9", 10)
            r.line(x, y, x + v * 14.1, color, 10)
            r.label(x + 150, y + 5, v, 14, color, True)
        r.label(x, 414, f"Пара {i + 1}", 12.5, GRAY)
    r.text(434, "В каждой паре заново выбраны сочетания зрителей и фильмов и получены новые оценки. "
           "Каталог, скрытые параметры и α остались прежними.", 14.8)

    r.start("Прогноз следующих оценок", "Общая RMSE снизилась на 0,001",
            "test_metrics.csv. В ячейках указаны RMSE / MAE в баллах. Меньшее значение лучше.")
    r.text(113, f"После выбора α пересчитали средние по {count(history)} оценкам обучения и "
           f"валидации. На тесте средние не обновляли. Все три метода сравнили "
           f"по одним и тем же {count(test)} оценкам.", 16.5, until=196)

    def errors(group, method):
        row = scores[group, method]
        if row["status"] != "ok":
            return row["status"]
        return num(row["rmse"]) + " / " + num(row["mae"])

    r.table(200, ["Голосов до теста", "Тест", "Общее среднее", "Среднее фильма", "Сглаженное"],
            [[g, count(intervals[g]["events"]), *[errors(g, m) for m in methods]] for g in groups],
            [150, 78, 180, 180, 180], size=14.1, step=33, selected=2)
    r.text(384, "RMSE сильнее штрафует крупные промахи. MAE показывает, на сколько баллов "
           "в среднем ошибается прогноз по модулю. В группе 10+ сглаживание слегка "
           "увеличило обе ошибки.", 16.2)

    r.start("Разбор ошибок", "Когда поправка помогает и когда мешает",
            "error_examples.csv, test_predictions.csv. Выигрыш равен уменьшению абсолютной ошибки.", 24)
    preds = [x for x in read("test_predictions.csv") if x["group"] == "1–9"]
    better = sum(abs(float(x["movie_mean"]) - float(x["rating"])) >
                 abs(float(x["smoothed_mean"]) - float(x["rating"])) for x in preds)
    r.text(114, f"У {rare['films']} фильмов до теста было от 1 до 9 голосов. "
           f"В {better} случаях из {len(preds)} сглаженный прогноз оказался ближе к оценке зрителя. "
           "В таблице приведены два крайних случая.", 16.5, until=194)
    examples = read("error_examples.csv")
    r.table(205, ["Фильм", "Голосов", "Факт", "Среднее", "Сглаженное", "Выигрыш"],
            [[x["title"], x["n_ratings"], num(x["rating"], 1), num(x["movie_mean"], 2),
              num(x["smoothed_mean"], 2), num(x["gain"], 2)] for x in examples],
            [224, 96, 80, 107, 141, 120], step=36, size=15.5)
    r.text(339, "«Соль на карте» получила ещё одну пятёрку на валидации. "
           "Поэтому к началу теста у неё два голоса. Следующий зритель поставил 3, "
           "и прогноз 3,73 оказался ближе, чем 5.", 16.2, until=413)
    r.text(422, "У «Ключа от почтамта» следующий балл оказался ниже среднего фильма. "
           "Поправка вверх только увеличила ошибку.", 16.2)

    r.start("Устойчивость и выводы", "Что можно сказать о редких фильмах",
            "period_stability.csv, paired_intervals.csv. Все три дополнительных периода заканчиваются до теста.")
    r.text(111, "Проверили ещё три периода до теста. Для каждого заново выбрали α на более "
           "ранних датах. В таблице приведены только фильмы с 1–9 голосами к началу периода.",
           16, until=189)
    windows = {}
    for x in read("period_stability.csv"):
        if x["group"] == "1–9":
            key = (x["start"], x["end"], x["alpha"], x["n_events"])
            windows.setdefault(key, {})[x["method"]] = num(x["rmse"])
    r.table(191, ["Период", "α", "Оценок", "RMSE среднего", "RMSE сглаживания"],
            [[date(a) + " – " + date(b), k, n, v["movie_mean"], v["smoothed_mean"]]
             for (a, b, k, n), v in windows.items()], [238, 50, 93, 177, 210], size=14.7, step=30)
    r.label(M, 345, f"Δ RMSE = {num(rare['delta'])} на тесте. 95%-й интервал от "
            f"{num(rare['low'])} до +{num(rare['high'])}.", 17.5, RED, True)
    r.text(367, f"Из RMSE сглаживания вычли RMSE среднего фильма. По {count(cfg['analysis']['bootstrap_repeats'])} выборкам "
           "фильмов с возвращением получили интервал, включающий ноль. Среднее фильма точнее общего, "
           "а выигрыш от сглаживания у редких фильмов зависит от состава выборки. "
           "Оба вывода относятся к нашей модели.", 15.5)

    r.start("Приложение", "Вклад участников и повторный запуск",
            "Полные результаты в runs/main/report.md. Код, зависимости и команды описаны в README.md.")
    for i, (name, role) in enumerate(team()):
        y = 115 + i * 70
        r.label(M, y + 15, name, 15, RED, True)
        r.text(y + 22, role, 13.2, until=y + 67)
    r.line(M, 399, W - M)
    r.label(M, 425, "Короткая проверка", 14, GRAY)
    r.label(M + 200, 425, "python run.py --profile quick", 14, bold=True)
    r.label(M, 451, "Основной расчёт", 14, GRAY)
    r.label(M + 200, 451, "python run.py --profile main", 14, bold=True)
    r.label(M, 476, f"Python 3.11     CPU     seed = {profile['seed']}     "
            f"Проверок основного запуска — {len(read('checks.csv'))}", 13, GRAY)
    r.c.save()


if __name__ == "__main__":
    main()
