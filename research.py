import numpy as np
import pandas as pd

from analysis import GROUPS


def paired_intervals(predictions, seed, repeats):
    """Оценить разброс разницы RMSE при повторном выборе фильмов.

    В каждой выборке набираем с возвращением столько фильмов, сколько их
    в группе. Все оценки выбранного фильма и оба прогноза идут вместе.
    Границы интервала берём по процентилям 2,5% и 97,5% разницы RMSE.
    """
    rng = np.random.default_rng(seed)
    subsets = {"Все": predictions}
    subsets.update({g: predictions.loc[predictions["group"].eq(g)] for g in GROUPS})
    rows = []
    for group, events in subsets.items():
        squared = pd.DataFrame({
            "movie_id": events["movie_id"],
            "raw": (events["movie_mean"] - events["rating"]) ** 2,
            "smooth": (events["smoothed_mean"] - events["rating"]) ** 2,
        })
        totals = squared.groupby("movie_id").agg(
            n=("raw", "size"),
            raw=("raw", "sum"),
            smooth=("smooth", "sum"),
        )
        result = {"group": group, "films": len(totals), "events": len(events),
                  "delta": np.nan, "low": np.nan, "high": np.nan}
        if not events.empty:
            rmse_raw = np.sqrt(totals["raw"].sum() / len(events))
            rmse_smooth = np.sqrt(totals["smooth"].sum() / len(events))
            result["delta"] = rmse_smooth - rmse_raw
        if len(totals) >= 2:
            draws = rng.integers(len(totals), size=(repeats, len(totals)))
            counts = totals.n.to_numpy()[draws].sum(axis=1)
            raw = np.sqrt(totals.raw.to_numpy()[draws].sum(axis=1) / counts)
            smoothed = np.sqrt(totals.smooth.to_numpy()[draws].sum(axis=1) / counts)
            result["low"], result["high"] = np.quantile(smoothed - raw, [0.025, 0.975])
        rows.append(result)
    return pd.DataFrame(rows)


def error_examples(predictions, movies):
    rare = predictions.loc[predictions["group"].eq("1–9")].copy()
    raw_error = (rare["movie_mean"] - rare["rating"]).abs()
    smooth_error = (rare["smoothed_mean"] - rare["rating"]).abs()
    rare["gain"] = raw_error - smooth_error
    ranked = rare.sort_values(["gain", "rating_id"], ascending=[False, True])
    examples = pd.concat([ranked.head(1), ranked.tail(1)]).drop_duplicates("rating_id")
    return examples.merge(movies[["movie_id", "title"]], on="movie_id", validate="many_to_one")
