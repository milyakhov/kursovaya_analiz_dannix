#!/usr/bin/env python3
"""Сверка самописных разбиений с sklearn: индексы должны совпадать точно.

Запуск:
    python tests/test_splitters.py
    python -m pytest tests/test_splitters.py

Проверяются четыре кросс-валидатора и разовые деления. Для KFold,
StratifiedKFold, GroupKFold и TimeSeriesSplit сравниваются сами массивы индексов
(порядок и состав), для train_test_split сравниваются множества индексов, так как
sklearn возвращает строки в перемешанном порядке.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import splitters as my  # noqa: E402

from sklearn.model_selection import (  # noqa: E402
    GroupKFold,
    KFold,
    StratifiedKFold,
    TimeSeriesSplit,
    train_test_split,
)


def make_data(n_samples: int = 120, n_classes: int = 4, n_groups: int = 12, seed: int = 0):
    rng = np.random.RandomState(seed)
    X = rng.normal(size=(n_samples, 3))
    y = np.tile(np.arange(n_classes), n_samples // n_classes + 1)[:n_samples]
    rng.shuffle(y)
    groups = np.repeat(np.arange(n_groups), n_samples // n_groups + 1)[:n_samples]
    rng.shuffle(groups)
    return X, y, groups


class SplitterEquivalenceTests(unittest.TestCase):
    def assert_same_folds(self, mine, reference, message=""):
        mine_list = list(mine)
        reference_list = list(reference)
        self.assertEqual(len(mine_list), len(reference_list), f"число фолдов: {message}")
        for number, ((train_a, test_a), (train_b, test_b)) in enumerate(
            zip(mine_list, reference_list), start=1
        ):
            np.testing.assert_array_equal(
                train_a, train_b, err_msg=f"train фолда {number} ({message})"
            )
            np.testing.assert_array_equal(
                test_a, test_b, err_msg=f"test фолда {number} ({message})"
            )

    def test_kfold_matches_sklearn(self):
        """KFold: и с перемешиванием, и без — индексы совпадают со sklearn."""
        X, y, _ = make_data()
        for shuffle in (False, True):
            for seed in (0, 42, 12345):
                for n_splits in (3, 5):
                    with self.subTest(shuffle=shuffle, seed=seed, n_splits=n_splits):
                        # sklearn запрещает random_state при shuffle=False
                        state = seed if shuffle else None
                        self.assert_same_folds(
                            my.MyKFold(n_splits, shuffle=shuffle, random_state=state).split(X, y),
                            KFold(n_splits, shuffle=shuffle, random_state=state).split(X, y),
                            f"shuffle={shuffle}, seed={seed}, n_splits={n_splits}",
                        )

    def test_random_state_requires_shuffle(self):
        """Контракт как в sklearn: зерно бессмысленно без перемешивания."""
        X = np.zeros((20, 2))
        with self.assertRaises(ValueError):
            my.MyKFold(4, shuffle=False, random_state=1)
        with self.assertRaises(ValueError):
            my.MyStratifiedKFold(4, shuffle=False, random_state=1)
        with self.assertRaises(ValueError):
            KFold(4, shuffle=False, random_state=1)
        with self.assertRaises(ValueError):
            StratifiedKFold(4, shuffle=False, random_state=1)

    def test_kfold_uneven_sizes(self):
        """KFold: размеры фолдов при числе объектов, не кратном k."""
        for n_samples in (10, 17, 103):
            X = np.zeros((n_samples, 2))
            with self.subTest(n_samples=n_samples):
                self.assert_same_folds(
                    my.MyKFold(5, shuffle=True, random_state=7).split(X),
                    KFold(5, shuffle=True, random_state=7).split(X),
                    f"n_samples={n_samples}",
                )

    def test_stratified_kfold_matches_sklearn(self):
        """StratifiedKFold: доли классов и индексы совпадают со sklearn."""
        X, y, _ = make_data()
        for shuffle in (False, True):
            for seed in (0, 42, 2024):
                with self.subTest(shuffle=shuffle, seed=seed):
                    state = seed if shuffle else None
                    self.assert_same_folds(
                        my.MyStratifiedKFold(4, shuffle=shuffle, random_state=state).split(X, y),
                        StratifiedKFold(4, shuffle=shuffle, random_state=state).split(X, y),
                        f"shuffle={shuffle}, seed={seed}",
                    )

    def test_group_kfold_matches_sklearn(self):
        """GroupKFold: группы не пересекаются и раскладка совпадает со sklearn."""
        X, y, groups = make_data()
        self.assert_same_folds(
            my.MyGroupKFold(5).split(X, y, groups),
            GroupKFold(5).split(X, y, groups),
            "GroupKFold без перемешивания",
        )

    def test_group_kfold_keeps_groups_together(self):
        """GroupKFold: ни одна группа не встречается и в train, и в test."""
        X, y, groups = make_data()
        stats = my.fold_statistics(my.MyGroupKFold(5).split(X, y, groups), y=y, groups=groups)
        for item in stats:
            self.assertEqual(item["group_overlap"], 0, item)
            self.assertGreater(item["groups_in_test"], 0)

    def test_time_series_split_matches_sklearn(self):
        """TimeSeriesSplit: базовый вариант, gap, test_size и max_train_size."""
        X = np.zeros((60, 2))
        cases = [
            dict(n_splits=5),
            dict(n_splits=3, gap=2),
            dict(n_splits=4, test_size=5),
            dict(n_splits=4, max_train_size=10),
        ]
        for params in cases:
            with self.subTest(**params):
                self.assert_same_folds(
                    my.MyTimeSeriesSplit(**params).split(X),
                    TimeSeriesSplit(**params).split(X),
                    str(params),
                )

    def test_time_series_split_is_chronological(self):
        """TimeSeriesSplit: обучение всегда на прошлом, проверка — на будущем."""
        X = np.zeros((50, 2))
        for train_index, test_index in my.MyTimeSeriesSplit(5).split(X):
            self.assertLess(train_index.max(), test_index.min())

    def test_train_test_split_same_sets(self):
        """train_test_split: те же объекты в тех же частях, что у sklearn."""
        X, y, _ = make_data(n_samples=97)
        for test_size in (0.2, 0.3):
            for seed in (0, 5):
                with self.subTest(test_size=test_size, seed=seed):
                    train_mine, test_mine = my.my_train_test_split(
                        len(y), test_size=test_size, random_state=seed
                    )
                    train_ref, test_ref, _, _ = train_test_split(
                        X, y, test_size=test_size, random_state=seed
                    )
                    reference_train = np.sort(
                        np.setdiff1d(np.arange(len(y)), _index_of(X, test_ref))
                    )
                    reference_test = np.sort(_index_of(X, test_ref))
                    self.assertEqual(len(test_mine), len(reference_test))
                    np.testing.assert_array_equal(test_mine, reference_test)
                    np.testing.assert_array_equal(train_mine, reference_train)

    def test_train_val_test_shares(self):
        """train/val/test: доли совпадают с заданными, части не пересекаются."""
        for val_size, test_size in ((0.15, 0.15), (0.2, 0.2)):
            with self.subTest(val_size=val_size, test_size=test_size):
                train, val, test = my.my_train_val_test_split(
                    1000, val_size=val_size, test_size=test_size, random_state=42
                )
                self.assertEqual(len(train) + len(val) + len(test), 1000)
                self.assertEqual(len(set(train) & set(val)), 0)
                self.assertEqual(len(set(train) & set(test)), 0)
                self.assertEqual(len(set(val) & set(test)), 0)
                self.assertAlmostEqual(len(val) / 1000, val_size, delta=0.002)
                self.assertAlmostEqual(len(test) / 1000, test_size, delta=0.002)

    def test_group_holdout_no_leakage(self):
        """Групповое деление: ни одна группа не попадает в две выборки."""
        X, y, groups = make_data(n_samples=200, n_groups=20)
        result = my.my_split_by_group(groups, val_size=0.2, test_size=0.2, random_state=1)
        seen = {}
        for split in ("train", "val", "test"):
            for group in np.unique(groups[result[split]]):
                self.assertNotIn(group, seen, f"группа {group} в двух выборках")
                seen[group] = split
        self.assertEqual(len(seen), len(np.unique(groups)))

    def test_group_holdout_shares(self):
        """Групповое деление: доли близки к заданным, группы не дробятся."""
        groups = np.repeat(np.arange(10), [500, 300, 200, 100, 50, 40, 30, 20, 10, 10])
        result = my.my_split_by_group(groups, val_size=0.15, test_size=0.15, random_state=3)
        shares = {name: result["objects"][name] / len(groups) for name in ("train", "val", "test")}
        self.assertAlmostEqual(shares["val"], 0.15, delta=0.02)
        self.assertAlmostEqual(shares["test"], 0.15, delta=0.02)
        # каждый выезд целиком в одной выборке
        for group in np.unique(groups):
            memberships = {name for name in ("train", "val", "test")
                           if group in set(groups[result[name]])}
            self.assertEqual(len(memberships), 1, f"группа {group} раздроблена")

    def test_group_holdout_string_groups(self):
        """Групповое деление работает со строковыми идентификаторами выездов."""
        groups = np.repeat(np.array([f"U{number:03d}" for number in range(8)]), 25)
        result = my.my_split_by_group(groups, val_size=0.2, test_size=0.2, random_state=2)
        self.assertEqual(sum(result["objects"].values()), len(groups))
        for group in np.unique(groups):
            memberships = [name for name in ("train", "val", "test")
                           if group in set(groups[result[name]])]
            self.assertEqual(len(memberships), 1, f"группа {group} раздроблена")

    def test_split_by_date_bounds(self):
        """Деление по датам: границы соблюдаются."""
        dates = np.array(
            ["2026-01-01", "2026-02-01", "2026-03-01", "2026-04-01"], dtype="datetime64[D]"
        )
        result = my.my_split_by_date(dates, val_date="2026-02-01", test_date="2026-03-01")
        np.testing.assert_array_equal(result["train"], [0])
        np.testing.assert_array_equal(result["val"], [1])
        np.testing.assert_array_equal(result["test"], [2, 3])

    def test_fold_statistics_reports_balance(self):
        """fold_statistics: доли классов в фолдах близки к исходным."""
        X, y, _ = make_data(n_samples=400, n_classes=4)
        overall = {value: count / len(y) for value, count in zip(*np.unique(y, return_counts=True))}
        folds = list(my.MyStratifiedKFold(4, shuffle=True, random_state=3).split(X, y))
        for item in my.fold_statistics(folds, y=y):
            for klass, share in item["class_share"].items():
                self.assertAlmostEqual(share, overall[int(klass)], delta=0.03)

    def test_errors_for_bad_input(self):
        """Понятные ошибки на некорректных данных."""
        with self.assertRaises(ValueError):
            my.MyKFold(1)
        with self.assertRaises(ValueError):
            my.my_train_test_split(10, test_size=1.5)
        with self.assertRaises(ValueError):
            my.my_train_val_test_split(10, val_size=0.6, test_size=0.6)
        with self.assertRaises(ValueError):
            list(my.MyGroupKFold(5).split(np.zeros((6, 2)), groups=np.array([1, 1, 2, 2, 3, 3])))
        with self.assertRaises(ValueError):
            # фолдов больше, чем объектов
            list(my.MyTimeSeriesSplit(20).split(np.zeros((12, 2))))
        with self.assertRaises(ValueError):
            # тестовые окна не помещаются в выборку
            list(my.MyTimeSeriesSplit(5, test_size=10).split(np.zeros((20, 2))))


def _index_of(X, rows) -> np.ndarray:
    """Позиции строк rows в X (X уникален, поэтому поиск однозначен)."""
    lookup = {tuple(row): index for index, row in enumerate(X)}
    return np.array([lookup[tuple(row)] for row in rows])


if __name__ == "__main__":
    unittest.main(verbosity=2)
