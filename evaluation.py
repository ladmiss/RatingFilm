"""Оценка методов на сохранённых данных проекта и журнал проверки."""

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from analysis import METHODS, fit, metrics, predict, select_alpha, temporal_split
from generate import generate
from verify_results import verify

ROOT = Path(__file__).resolve().parent


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(ratings, settings):
    train, validation, test = temporal_split(ratings)
    alpha, validation_scores = select_alpha(
        validation, fit(train), settings["alphas"], settings["alpha_tolerance"]
    )
    history = pd.concat([train, validation], ignore_index=True)
    predictions = predict(test, fit(history), alpha)
    scores = metrics(predictions, groups=True)
    return {
        "parts": (train, validation, test),
        "alpha": alpha,
        "validation_metrics": validation_scores,
        "test_metrics": scores,
        "test_predictions": predictions,
    }


def validate_data(movies, users, ratings, profile):
    checks = {}
    checks["Размеры таблиц"] = (len(movies), len(users), len(ratings)) == (
        profile["movies"],
        profile["users"],
        profile["ratings"],
    )
    checks["Нет пропусков в открытых таблицах"] = all(
        not frame.isna().any().any() for frame in (movies, users, ratings)
    )
    checks["Уникальные идентификаторы"] = all(
        frame[column].is_unique
        for frame, column in (
            (movies, "movie_id"),
            (users, "user_id"),
            (ratings, "rating_id"),
        )
    )
    checks["Уникальные пары пользователь–фильм"] = not ratings.duplicated(
        ["user_id", "movie_id"]
    ).any()
    checks["Ссылки на фильмы и пользователей"] = (
        ratings.movie_id.isin(movies.movie_id).all()
        and ratings.user_id.isin(users.user_id).all()
    )
    checks["Соединения сохраняют число событий"] = len(
        ratings.merge(movies, on="movie_id", validate="many_to_one")
    ) == len(ratings) and len(
        ratings.merge(users, on="user_id", validate="many_to_one")
    ) == len(ratings)
    checks["Диапазон и шаг оценок"] = (
        ratings.rating.between(1, 5).all() and ratings.rating.mul(2).mod(1).eq(0).all()
    )
    return {name: bool(passed) for name, passed in checks.items()}


def check_reproducibility(folder, profile, rules):
    catalog, ratings = generate(profile, rules)
    repeated_catalog, repeated_ratings = generate(profile, rules)
    checks = {
        "Генератор воспроизводится с тем же seed": ratings.equals(repeated_ratings)
        and all(
            frame.equals(getattr(repeated_catalog, name))
            for name, frame in vars(catalog).items()
        )
    }
    generated = {
        "data/movies.csv": catalog.movies,
        "data/users.csv": catalog.users,
        "data/ratings.csv": ratings,
        "data/private/movie_parameters.csv": catalog.movie_parameters,
        "data/private/user_parameters.csv": catalog.user_parameters,
    }
    # сравнение после округления до точности выгрузки
    for relative, frame in generated.items():
        saved = pd.read_csv(folder / relative)
        rounded = pd.read_csv(StringIO(frame.to_csv(index=False, float_format="%.10g")))
        try:
            pd.testing.assert_frame_equal(saved, rounded, check_exact=True)
        except AssertionError as error:
            raise ValueError(
                f"Генератор не воспроизвёл сохранённый файл {relative}"
            ) from error
    checks["Генератор воспроизводит сохранённые открытые и скрытые данные"] = True
    return checks


def write_csv(frame, path):
    frame.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.10g")


def run(profile_name, folder, output):
    started_at = datetime.now(timezone.utc).isoformat()
    started = perf_counter()
    if output.exists():
        raise FileExistsError(f"Для проверки нужна новая папка: {output}")
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    profile, settings = config["profiles"][profile_name], config["analysis"]
    source_files = sorted(folder.rglob("*.csv"))
    before = {str(path.relative_to(folder)): sha256(path) for path in source_files}
    movies = pd.read_csv(folder / "data/movies.csv")
    users = pd.read_csv(folder / "data/users.csv")
    ratings = pd.read_csv(folder / "data/ratings.csv", parse_dates=["timestamp"])
    checks = validate_data(movies, users, ratings, profile)
    if not all(checks.values()):
        raise ValueError(
            {name: passed for name, passed in checks.items() if not passed}
        )
    checks.update(check_reproducibility(folder, profile, config["generator"]))
    result = evaluate(ratings, settings)
    train, validation, test = result["parts"]
    ids = [set(part.rating_id) for part in result["parts"]]
    checks["Части не пересекаются и покрывают все события"] = not (
        ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]
    ) and set.union(*ids) == set(ratings.rating_id)
    checks["Части строго следуют по времени"] = bool(
        train.timestamp.max() < validation.timestamp.min()
        and validation.timestamp.max() < test.timestamp.min()
    )
    predictions = result["test_predictions"]
    checks["Одинаковые тестовые события для трёх методов"] = (
        predictions.rating_id.equals(test.rating_id)
        and bool(predictions[list(METHODS)].notna().all().all())
    )
    repeated = evaluate(ratings, settings)
    for name in ("validation_metrics", "test_metrics", "test_predictions"):
        pd.testing.assert_frame_equal(result[name], repeated[name], check_exact=True)
    checks["Оценка воспроизводится при повторном расчёте"] = True
    verify(profile_name, folder)
    checks["Независимая сверка прогнозов, рейтингов и метрик"] = True
    checks["Исходные CSV не изменены"] = before == {
        str(path.relative_to(folder)): sha256(path) for path in source_files
    }
    if not all(checks.values()):
        raise ValueError(checks)
    output.mkdir(parents=True)
    for name in ("validation_metrics", "test_metrics", "test_predictions"):
        write_csv(result[name], output / f"{name}.csv")
    write_csv(
        result["test_metrics"].loc[lambda frame: frame.group.ne("Все")],
        output / "group_metrics.csv",
    )
    write_csv(
        pd.concat(
            [
                part[["rating_id"]].assign(part=name)
                for name, part in zip(("train", "validation", "test"), result["parts"])
            ],
            ignore_index=True,
        ),
        output / "split_events.csv",
    )
    split = [
        {
            "part": name,
            "n_events": len(part),
            "start": str(part.timestamp.min()),
            "end": str(part.timestamp.max()),
        }
        for name, part in zip(("train", "validation", "test"), result["parts"])
    ]
    write_csv(pd.DataFrame(split), output / "split.csv")
    write_csv(
        pd.DataFrame(
            [
                {"check": name, "status": "ok" if passed else "failed"}
                for name, passed in checks.items()
            ]
        ),
        output / "checks.csv",
    )
    journal = {
        "started_at": started_at,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "seconds": perf_counter() - started,
        "status": "passed",
        "profile": profile_name,
        "source": str(folder),
        "selected_alpha": result["alpha"],
        "alphas": settings["alphas"],
        "tolerance": settings["alpha_tolerance"],
        "test_history": "train + validation; fixed during test",
        "split": split,
        "checks_passed": len(checks),
        "config_sha256": sha256(ROOT / "config.json"),
        "source_csv_sha256": before,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "command": sys.argv,
    }
    (output / "run_log.json").write_text(
        json.dumps(journal, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(f"QA: alpha={result['alpha']}, checks={len(checks)}, output={output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile", choices=("main", "quick", "fallback"), default="main"
    )
    parser.add_argument("--run-dir", type=Path, help="Папка исходного запуска")
    parser.add_argument(
        "--output", type=Path, required=True, help="Новая папка для результатов QA"
    )
    args = parser.parse_args()
    run(args.profile, args.run_dir or ROOT / "runs" / args.profile, args.output)
