import csv
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis import (
    METHODS,
    fit,
    metrics,
    predict,
    select_alpha,
    smooth,
    temporal_split,
)
from evaluation import ROOT, evaluate, validate_data
from generate import generate
from verify_results import verify


def history_events():
    return pd.DataFrame(
        {
            "rating_id": [1, 2, 3, 4],
            "movie_id": [1, 1, 2, 2],
            "timestamp": pd.to_datetime(["2025-01-01"] * 4),
            "rating": [4.0, 4.0, 2.0, 2.0],
        }
    )


class EvaluationTests(unittest.TestCase):
    def test_manual_smoothing_example(self):
        self.assertEqual(smooth(8, 2, 3, 2), 3.5)

    def test_new_movie_uses_global_mean(self):
        history = fit(history_events())
        events = pd.DataFrame(
            {
                "movie_id": [999],
                "rating": [5.0],
                "timestamp": pd.to_datetime(["2025-01-02"]),
            }
        )
        result = predict(events, history, 20)
        self.assertTrue(result[list(METHODS)].eq(3.0).all().all())
        self.assertEqual(result.group.iloc[0], "0")

    def test_split_keeps_tied_timestamps_in_earlier_part(self):
        events = pd.DataFrame(
            {
                "rating_id": range(10),
                "timestamp": pd.to_datetime(
                    [
                        "2025-01-01",
                        "2025-01-02",
                        "2025-01-03",
                        "2025-01-04",
                        "2025-01-05",
                        "2025-01-06",
                        "2025-01-06",
                        "2025-01-07",
                        "2025-01-08",
                        "2025-01-09",
                    ]
                ),
            }
        ).sample(frac=1, random_state=7)
        train, validation, test = temporal_split(events)
        self.assertEqual([len(train), len(validation), len(test)], [7, 1, 2])
        self.assertLess(train.timestamp.max(), validation.timestamp.min())
        self.assertLess(validation.timestamp.max(), test.timestamp.min())
        ids = [set(part.rating_id) for part in (train, validation, test)]
        self.assertEqual(set.union(*ids), set(events.rating_id))
        self.assertFalse(ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])

    def test_empty_split_is_rejected(self):
        with self.assertRaises(ValueError):
            temporal_split(pd.DataFrame(columns=["timestamp", "rating_id"]))

    def test_split_with_only_one_timestamp_is_rejected(self):
        with self.assertRaises(ValueError):
            temporal_split(history_events())

    def test_overlapping_history_is_rejected(self):
        events = history_events()
        with self.assertRaises(ValueError):
            predict(events, fit(events), 5)

    def test_test_answers_do_not_change_forecasts(self):
        events = pd.DataFrame(
            {
                "movie_id": [1, 1, 999],
                "rating": [1.0, 5.0, 4.0],
                "timestamp": pd.to_datetime(["2025-01-02", "2025-01-03", "2025-01-04"]),
            }
        )
        history = fit(history_events())
        original_stats = history.by_movie.copy(deep=True)
        before = predict(events, history, 5)
        after = predict(events.assign(rating=[5.0, 1.0, 2.0]), history, 5)
        columns = [*METHODS, "group", "n_ratings"]
        pd.testing.assert_frame_equal(before[columns], after[columns])
        self.assertEqual(before.n_ratings.tolist(), [2, 2, 0])
        self.assertEqual(before.movie_mean.iloc[0], before.movie_mean.iloc[1])
        pd.testing.assert_frame_equal(history.by_movie, original_stats)

    def test_group_boundaries(self):
        past = pd.DataFrame(
            {
                "movie_id": [1] + [2] * 9 + [3] * 10,
                "rating": [3.0] * 20,
                "timestamp": pd.to_datetime(["2025-01-01"] * 20),
            }
        )
        future = pd.DataFrame(
            {
                "movie_id": [999, 1, 2, 3],
                "rating": [3.0] * 4,
                "timestamp": pd.to_datetime(["2025-01-02"] * 4),
            }
        )
        predictions = predict(future, fit(past), 5)
        self.assertEqual(predictions.group.tolist(), ["0", "1–9", "1–9", "10+"])

    def test_metric_formulas(self):
        predictions = pd.DataFrame(
            {"rating": [1.0, 3.0], **{method: [2.0, 1.0] for method in METHODS}}
        )
        result = metrics(predictions)
        np.testing.assert_allclose(result.rmse, np.sqrt(2.5))
        np.testing.assert_allclose(result.mae, 1.5)
        self.assertTrue(result.n_events.eq(2).all())

    def test_empty_groups_have_no_metric(self):
        events = pd.DataFrame(
            {
                "movie_id": [1],
                "rating": [5.0],
                "timestamp": pd.to_datetime(["2025-01-02"]),
            }
        )
        result = metrics(predict(events, fit(history_events()), 5), groups=True)
        empty = result[result.group.isin(["0", "10+"])]
        self.assertTrue(empty.n_events.eq(0).all())
        self.assertTrue(empty[["rmse", "mae"]].isna().all().all())
        self.assertTrue(empty.status.eq("нет наблюдений").all())

    def test_equal_validation_errors_choose_largest_alpha(self):
        events = pd.DataFrame(
            {
                "movie_id": [999],
                "rating": [4.0],
                "timestamp": pd.to_datetime(["2025-01-02"]),
            }
        )
        alpha, _ = select_alpha(events, fit(history_events()), [50, 5, 20], 0.001)
        self.assertEqual(alpha, 50)

    def test_generator_reproducibility(self):
        config = json.loads((ROOT / "config.json").read_text())
        first_catalog, first = generate(
            config["profiles"]["quick"], config["generator"]
        )
        second_catalog, second = generate(
            config["profiles"]["quick"], config["generator"]
        )
        pd.testing.assert_frame_equal(first, second, check_exact=True)
        for name, frame in vars(first_catalog).items():
            pd.testing.assert_frame_equal(
                frame, getattr(second_catalog, name), check_exact=True
            )

    def test_evaluation_reproducibility(self):
        config = json.loads((ROOT / "config.json").read_text())
        _, events = generate(config["profiles"]["quick"], config["generator"])
        first, second = (
            evaluate(events, config["analysis"]),
            evaluate(events, config["analysis"]),
        )
        self.assertEqual(first["alpha"], second["alpha"])
        for name in ("validation_metrics", "test_metrics", "test_predictions"):
            pd.testing.assert_frame_equal(first[name], second[name], check_exact=True)

    def test_duplicate_pairs_are_detected(self):
        config = json.loads((ROOT / "config.json").read_text())
        profile = config["profiles"]["quick"]
        catalog, events = generate(profile, config["generator"])
        modified = events.copy()
        modified.loc[1, ["user_id", "movie_id"]] = modified.loc[
            0, ["user_id", "movie_id"]
        ]
        checks = validate_data(catalog.movies, catalog.users, modified, profile)
        self.assertFalse(checks["Уникальные пары пользователь–фильм"])

    def test_independent_verifier_detects_changed_prediction(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / "main"
            shutil.copytree(ROOT / "runs/main", folder)
            path = folder / "results/test_predictions.csv"
            with path.open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                columns = reader.fieldnames
                predictions = list(reader)
            predictions[0]["smoothed_mean"] = str(
                float(predictions[0]["smoothed_mean"]) + 0.5
            )
            with path.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=columns)
                writer.writeheader()
                writer.writerows(predictions)
            with self.assertRaisesRegex(ValueError, "Оценка"):
                verify("main", folder)


if __name__ == "__main__":
    unittest.main()
