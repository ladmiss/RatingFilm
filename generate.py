import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from verify_data import verify_data

ROOT = Path(__file__).resolve().parent
GENRES = ["Драма", "Комедия", "Фантастика", "Детектив", "Приключения"]
# Первый день условного года общий для всех профилей
START_DATE = pd.Timestamp("2025-01-01")


@dataclass
class Catalog:
    movies: pd.DataFrame
    users: pd.DataFrame
    movie_parameters: pd.DataFrame
    user_parameters: pd.DataFrame


def make_catalog(profile, rules, rng):
    n_movies, n_users = profile["movies"], profile["users"]
    catalog_path = Path(__file__).with_name("movie_titles.tsv")
    titles = pd.read_csv(catalog_path, sep="\t", encoding="utf-8")
    if not 1 <= n_movies <= len(titles):
        raise ValueError(f"Число фильмов должно быть от 1 до {len(titles)}")
    movie_ids = np.arange(1, n_movies + 1)
    user_ids = np.arange(1, n_users + 1)

    # Названия и жанры перемешиваем отдельно
    shuffled = titles.iloc[rng.permutation(len(titles))]
    genres = rng.permutation(np.resize(GENRES, n_movies))
    choices = {genre: iter(rows["title"]) for genre, rows in shuffled.groupby("genre")}
    movies = pd.DataFrame({
        "movie_id": movie_ids,
        "title": [next(choices[genre]) for genre in genres],
        "genre": genres,
    })
    users = pd.DataFrame({"user_id": user_ids})
    movie_parameters = pd.DataFrame({
        "movie_id": movie_ids,
        "base_rating": rng.normal(rules["quality_mean"], rules["quality_sd"], n_movies),
        "popularity_weight": rng.lognormal(0, rules["popularity_log_sd"], n_movies),
    })
    user_parameters = pd.DataFrame({
        "user_id": user_ids,
        "rating_bias": rng.normal(0, rules["user_bias_sd"], n_users),
    })
    return Catalog(movies, users, movie_parameters, user_parameters)


def make_ratings(catalog, profile, rules, rng):
    n_movies, n_users = len(catalog.movies), len(catalog.users)
    n_ratings = profile["ratings"]
    weights = catalog.movie_parameters["popularity_weight"].to_numpy()
    probabilities = np.tile(weights, n_users)
    probabilities /= probabilities.sum()
    # Номер кодирует пару зрителя и фильма поэтому берём номера без возврата
    pairs = rng.choice(n_users * n_movies, n_ratings, replace=False, p=probabilities)
    user_positions, movie_positions = np.divmod(pairs, n_movies)
    scores = (
        catalog.movie_parameters["base_rating"].to_numpy()[movie_positions]
        + catalog.user_parameters["rating_bias"].to_numpy()[user_positions]
        + rng.normal(0, rules["noise_sd"], n_ratings)
    )
    days = rng.integers(0, profile["days"], size=n_ratings)
    return pd.DataFrame({
        "rating_id": np.arange(1, n_ratings + 1),
        "user_id": catalog.users["user_id"].to_numpy()[user_positions],
        "movie_id": catalog.movies["movie_id"].to_numpy()[movie_positions],
        "timestamp": START_DATE + pd.to_timedelta(days, unit="D"),
        "rating": np.clip(np.rint(scores * 2) / 2, 1, 5),
    }).sort_values(["timestamp", "rating_id"], ignore_index=True)


def generate(profile, rules):
    rng = np.random.default_rng(profile["seed"])
    catalog = make_catalog(profile, rules, rng)
    return catalog, make_ratings(catalog, profile, rules, rng)


def generator_profile(catalog, ratings):
    """Описательные показатели того, как генератор реализовал заложенные правила.

    Скрытые параметры используются только здесь, для проверки генератора.
    В прогнозы они не передаются.
    """
    params = catalog.movie_parameters.set_index("movie_id")
    bias = catalog.user_parameters.set_index("user_id")["rating_bias"]
    n_users = len(catalog.users)
    counts = ratings.groupby("movie_id").size().reindex(params.index, fill_value=0)
    observed = ratings.groupby("movie_id")["rating"].mean()
    rated_20 = counts.index[counts.ge(20)]
    saturated = counts.ge(0.9 * n_users)
    expected = params["popularity_weight"] / params["popularity_weight"].sum() * len(ratings)
    latent = (params["base_rating"].reindex(ratings["movie_id"]).to_numpy()
              + bias.reindex(ratings["user_id"]).to_numpy())
    rows = [
        ("films_without_ratings", int(counts.eq(0).sum()),
         "Фильмы без единой оценки за весь период"),
        ("max_ratings_per_film", int(counts.max()),
         f"Наибольшее число оценок у фильма; потолок равен числу зрителей ({n_users})"),
        ("max_expected_without_cap", float(expected.max()),
         "Сколько оценок получил бы самый популярный фильм, если бы потолка не было"),
        ("films_rated_by_90pct_users", int(saturated.sum()),
         "Фильмы, которые оценили не менее 90% зрителей: их число оценок упирается в потолок"),
        ("share_ratings_in_saturated_films", float(counts[saturated].sum() / len(ratings)),
         "Доля всех оценок, пришедшаяся на такие фильмы"),
        ("share_rating_1", float(ratings["rating"].eq(1).mean()),
         "Доля оценок на нижней границе шкалы"),
        ("share_rating_5", float(ratings["rating"].eq(5).mean()),
         "Доля оценок на верхней границе шкалы"),
        ("clip_round_shift", float(ratings["rating"].mean() - latent.mean()),
         "Среднее наблюдаемых оценок минус среднее «балл фильма + смещение зрителя»: "
         "сдвиг из-за шума, округления и обрезки до 1–5"),
        ("corr_base_vs_log_popularity",
         float(np.corrcoef(params["base_rating"], np.log(params["popularity_weight"]))[0, 1]),
         "Корреляция скрытого балла и логарифма веса популярности; генерируются независимо"),
        ("corr_observed_vs_base_20plus",
         float(np.corrcoef(observed[rated_20], params.loc[rated_20, "base_rating"])[0, 1]),
         f"Корреляция наблюдаемого среднего и скрытого балла у {len(rated_20)} фильмов с 20+ оценками"),
    ]
    return pd.DataFrame(rows, columns=["metric", "value", "description"])


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.10g", lineterminator="\r\n")


def write_dataset(catalog: Catalog, ratings: pd.DataFrame, output: Path) -> None:
    write_csv(catalog.movies, output / "movies.csv")
    write_csv(catalog.users, output / "users.csv")
    write_csv(ratings, output / "ratings.csv")
    write_csv(catalog.movie_parameters, output / "private/movie_parameters.csv")
    write_csv(catalog.user_parameters, output / "private/user_parameters.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description="Сгенерировать CSV с синтетическими данными RatingFilm")
    parser.add_argument("--profile", choices=("quick", "main", "fallback"), default="main")
    parser.add_argument("--output", type=Path, required=True, help="Новый каталог для таблиц CSV")
    args = parser.parse_args()
    output = args.output
    try:
        if output.exists():
            raise ValueError(f"Каталог {output} уже существует. Укажите новый путь.")
        config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
        profile = config["profiles"][args.profile]
        catalog, ratings = generate(profile, config["generator"])
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".ratingfilm-", dir=output.parent) as temp:
            staged = Path(temp) / "data"
            write_dataset(catalog, ratings, staged)
            verify_data(staged, profile, include_private=True)
            staged.rename(output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Выгрузка не выполнена. {error}\n")
    print(f"Данные сохранены в {output}. Фильмов {len(catalog.movies)}, "
          f"пользователей {len(catalog.users)}, оценок {len(ratings)}.")


if __name__ == "__main__":
    main()
