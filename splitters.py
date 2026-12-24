#!/usr/bin/env python3
"""Самописные разбиения выборки: holdout и кросс-валидация.

Модуль повторяет поведение sklearn.model_selection, но без обращения к sklearn:
алгоритмы перенесены из исходников scikit-learn 1.10
(`sklearn/model_selection/_split.py`) и сверены с ними по индексам в
`tests/test_splitters.py` и в ноутбуке `kursovaya.ipynb`.

Классы:
    MyKFold              — K-кратная кросс-валидация;
    MyStratifiedKFold    — стратификация по классам;
    MyGroupKFold         — группы не пересекаются между train и test;
    MyTimeSeriesSplit    — раскрывающееся окно по времени.

Функции:
    my_train_test_split        — деление на две части;
    my_train_val_test_split    — деление на train / val / test;
    my_split_by_group          — деление без пересечения групп (по выездам);
    my_split_by_date           — деление по датам съёмки;
    fold_statistics            — сводка по фолдам (размеры, баланс классов, группы).

Зависимости: только numpy.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "MyKFold",
    "MyStratifiedKFold",
    "MyGroupKFold",
    "MyTimeSeriesSplit",
    "my_train_test_split",
    "my_train_val_test_split",
    "my_split_by_group",
    "my_split_by_date",
    "fold_statistics",
]


def _check_random_state(seed):
    """Аналог sklearn.utils.check_random_state для целых seed, None и RandomState."""
    if seed is None or seed is np.random:
        return np.random.mtrand._rand
    if isinstance(seed, (int, np.integer)):
        return np.random.RandomState(seed)
    if isinstance(seed, np.random.RandomState):
        return seed
    raise ValueError(f"не понимаю seed: {seed!r}")


class _BaseSplitter:
    """Общая часть: split() отдаёт отсортированные индексы, как sklearn."""

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.n_splits

    def split(self, X, y=None, groups=None):
        n_samples = X.shape[0] if hasattr(X, "shape") else len(X)
        indices = np.arange(n_samples)
        for test_mask in self._iter_test_masks(X, y, groups):
            test_index = indices[test_mask]
            train_index = indices[np.logical_not(test_mask)]
            yield train_index, test_index

    def _iter_test_masks(self, X, y=None, groups=None):
        raise NotImplementedError


class MyKFold(_BaseSplitter):
    """K-кратная кросс-валидация.

    Алгоритм sklearn: индексы перемешиваются одним RandomState (если
    shuffle=True), затем делятся на блоки; размеры блоков различаются не более
    чем на единицу.
    """

    def __init__(self, n_splits: int = 5, shuffle: bool = False, random_state=None):
        if n_splits < 2:
            raise ValueError("n_splits должно быть не меньше 2")
        if not shuffle and random_state is not None:
            # тот же контракт, что у sklearn: при shuffle=False зерно ни на что не влияет
            raise ValueError(
                "random_state не влияет при shuffle=False: оставьте его по умолчанию "
                "или включите shuffle"
            )
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state

    def _iter_test_masks(self, X, y=None, groups=None):
        n_samples = X.shape[0] if hasattr(X, "shape") else len(X)
        indices = np.arange(n_samples)
        if self.shuffle:
            _check_random_state(self.random_state).shuffle(indices)

        fold_sizes = np.full(self.n_splits, n_samples // self.n_splits, dtype=int)
        fold_sizes[: n_samples % self.n_splits] += 1

        current = 0
        for fold_size in fold_sizes:
            mask = np.zeros(n_samples, dtype=bool)
            mask[indices[current:current + fold_size]] = True
            yield mask
            current += fold_size

    def __repr__(self) -> str:
        return (f"MyKFold(n_splits={self.n_splits}, shuffle={self.shuffle}, "
                f"random_state={self.random_state})")


class MyGroupKFold(_BaseSplitter):
    """K-кратная кросс-валидация с непересекающимися группами.

    Алгоритм sklearn: группы взвешиваются по числу объектов и распределяются от
    самой крупной к самой мелкой в текущую самую «лёгкую» часть. Результат
    детерминирован: перемешивания нет.
    """

    def __init__(self, n_splits: int = 5):
        if n_splits < 2:
            raise ValueError("n_splits должно быть не меньше 2")
        self.n_splits = n_splits

    def _iter_test_masks(self, X, y=None, groups=None):
        if groups is None:
            raise ValueError("для групповой кросс-валидации нужен массив groups")
        groups = np.asarray(groups)
        unique_groups, group_idx = np.unique(groups, return_inverse=True)
        n_groups = len(unique_groups)
        if self.n_splits > n_groups:
            raise ValueError(f"n_splits={self.n_splits} больше числа групп ({n_groups})")

        n_samples_per_group = np.bincount(group_idx)
        order = np.argsort(n_samples_per_group, kind="stable")[::-1]
        n_samples_per_group = n_samples_per_group[order]

        n_samples_per_fold = np.zeros(self.n_splits)
        group_to_fold = np.zeros(len(unique_groups))

        for position, weight in enumerate(n_samples_per_group):
            lightest_fold = int(np.argmin(n_samples_per_fold))
            n_samples_per_fold[lightest_fold] += weight
            group_to_fold[order[position]] = lightest_fold

        fold_of_sample = group_to_fold[group_idx]
        for fold in range(self.n_splits):
            yield fold_of_sample == fold

    def __repr__(self) -> str:
        return f"MyGroupKFold(n_splits={self.n_splits})"


class MyStratifiedKFold(_BaseSplitter):
    """Стратифицированная кросс-валидация: доли классов сохраняются в фолдах.

    Алгоритм sklearn: для каждого класса считается, сколько его объектов должно
    попасть в каждый тестовый фолд, затем объекты класса разбиваются на блоки
    (при shuffle=True блоки перемешиваются тем же RandomState, класс за классом
    в порядке появления меток).
    """

    def __init__(self, n_splits: int = 5, shuffle: bool = False, random_state=None):
        if n_splits < 2:
            raise ValueError("n_splits должно быть не меньше 2")
        if not shuffle and random_state is not None:
            raise ValueError(
                "random_state не влияет при shuffle=False: оставьте его по умолчанию "
                "или включите shuffle"
            )
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state

    def _make_test_folds(self, y) -> np.ndarray:
        y = np.asarray(y)
        if y.ndim != 1:
            raise ValueError("ожидается одномерный массив меток")
        rng = _check_random_state(self.random_state)

        _, y_idx, y_inv = np.unique(y, return_index=True, return_inverse=True)
        _, class_perm = np.unique(y_idx, return_inverse=True)
        y_encoded = class_perm[y_inv]

        n_classes = len(y_idx)
        y_counts = np.bincount(y_encoded)
        if np.all(self.n_splits > y_counts):
            raise ValueError(f"n_splits={self.n_splits} больше числа объектов в каждом классе")

        y_order = np.sort(y_encoded)
        allocation = np.asarray(
            [
                np.bincount(y_order[position :: self.n_splits], minlength=n_classes)
                for position in range(self.n_splits)
            ]
        )

        test_folds = np.empty(len(y), dtype=int)
        for klass in range(n_classes):
            folds_for_class = np.arange(self.n_splits).repeat(allocation[:, klass])
            if self.shuffle:
                rng.shuffle(folds_for_class)
            test_folds[y_encoded == klass] = folds_for_class
        return test_folds

    def _iter_test_masks(self, X, y=None, groups=None):
        if y is None:
            raise ValueError("для стратификации нужен массив меток y")
        test_folds = self._make_test_folds(y)
        for fold in range(self.n_splits):
            yield test_folds == fold

    def __repr__(self) -> str:
        return (f"MyStratifiedKFold(n_splits={self.n_splits}, shuffle={self.shuffle}, "
                f"random_state={self.random_state})")


class MyTimeSeriesSplit(_BaseSplitter):
    """Кросс-валидация по времени: обучение на прошлом, проверка на будущем.

    Алгоритм sklearn: выборка делится на n_splits+1 частей; в k-м фолде обучение —
    все части до k+1, проверка — часть k+2.
    """

    def __init__(self, n_splits: int = 5, max_train_size=None, test_size=None, gap: int = 0):
        if n_splits < 2:
            raise ValueError("n_splits должно быть не меньше 2")
        self.n_splits = n_splits
        self.max_train_size = max_train_size
        self.test_size = test_size
        self.gap = gap

    def split(self, X, y=None, groups=None):
        """Индексы фолдов; порядок объектов считается хронологическим."""
        n_samples = X.shape[0] if hasattr(X, "shape") else len(X)
        n_folds = self.n_splits + 1
        test_size = self.test_size if self.test_size is not None else n_samples // n_folds

        if n_folds > n_samples:
            raise ValueError(f"число частей {n_folds} больше числа объектов {n_samples}")
        if n_samples - self.gap - test_size * self.n_splits <= 0:
            raise ValueError(
                f"слишком много фолдов ({self.n_splits}) для {n_samples} объектов "
                f"при test_size={test_size} и gap={self.gap}"
            )

        indices = np.arange(n_samples)
        test_starts = range(n_samples - self.n_splits * test_size, n_samples, test_size)
        for test_start in test_starts:
            train_end = test_start - self.gap
            if self.max_train_size and self.max_train_size < train_end:
                yield (
                    indices[train_end - self.max_train_size : train_end],
                    indices[test_start : test_start + test_size],
                )
            else:
                yield indices[:train_end], indices[test_start : test_start + test_size]

    def __repr__(self) -> str:
        return (f"MyTimeSeriesSplit(n_splits={self.n_splits}, "
                f"max_train_size={self.max_train_size}, test_size={self.test_size}, "
                f"gap={self.gap})")


# --------------------------------------------------------------------------
# разовые деления (holdout)
# --------------------------------------------------------------------------


def my_train_test_split(n_samples: int, test_size: float = 0.2,
                        random_state=None) -> tuple[np.ndarray, np.ndarray]:
    """Случайное деление на две части.

    Механика как у sklearn.model_selection.train_test_split: одно перемешивание
    индексов, первые n_test идут в тест. Отличие в том, что возвращаются
    отсортированные индексы, а не перемешанные строки выборки. Число тестовых
    объектов — ceil(test_size * n_samples), как в sklearn.
    """
    if not 0 < test_size < 1:
        raise ValueError("test_size должно быть в интервале (0, 1)")
    rng = _check_random_state(random_state)
    indices = rng.permutation(n_samples)
    n_test = int(np.ceil(test_size * n_samples))

    test_index = np.sort(indices[:n_test])
    train_index = np.sort(indices[n_test:])
    return train_index, test_index


def my_train_val_test_split(n_samples: int, val_size: float = 0.15, test_size: float = 0.15,
                            random_state=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Случайное деление на train / val / test одним перемешиванием.

    Индексы перемешиваются один раз и режутся на три части по заданным долям,
    поэтому итоговые доли совпадают с целевыми с точностью до округления.
    """
    if val_size + test_size >= 1:
        raise ValueError("сумма val_size и test_size должна быть меньше 1")
    rng = _check_random_state(random_state)
    indices = rng.permutation(n_samples)

    n_test = int(round(n_samples * test_size))
    n_val = int(round(n_samples * val_size))

    test_index = np.sort(indices[:n_test])
    val_index = np.sort(indices[n_test:n_test + n_val])
    train_index = np.sort(indices[n_test + n_val:])
    return train_index, val_index, test_index


def my_split_by_group(groups, val_size: float = 0.15, test_size: float = 0.15,
                      random_state=None, tolerance: float = 0.5) -> dict:
    """Деление на train / val / test без пересечения групп.

    Группы (выезды, поля, пациенты) целиком уходят в одну выборку: это защита от
    утечки, когда объекты одной группы похожи между собой.

    Группы сильно различаются по размеру, поэтому «набрать долю» первыми попавшимися
    группами нельзя: один крупный выезд перекрывает всю долю сразу. Здесь каждая
    выборка набирается группами, размер которых ближе всего к оставшейся
    потребности; группа, которая не помещается в долю даже с запасом `tolerance`,
    пропускается и уходит в train. Поэтому val и test могут недобрать долю — это
    честнее, чем отдать в проверку случайно оказавшийся большим выезд.
    """
    groups = np.asarray(groups)
    unique_groups = np.unique(groups)
    if len(unique_groups) < 3:
        raise ValueError("нужно хотя бы три группы, чтобы получить три выборки")

    rng = _check_random_state(random_state)
    sizes = {group: int(np.sum(groups == group)) for group in unique_groups}
    total = sum(sizes.values())

    # случайный порядок, но крупные группы впереди: устойчивая сортировка
    # сохраняет случайный порядок внутри групп одинакового размера
    remaining = list(unique_groups)
    rng.shuffle(remaining)
    remaining.sort(key=lambda group: -sizes[group])

    assignment = {}
    for name, share in (("val", val_size), ("test", test_size)):
        target = total * share
        filled = 0
        while remaining and filled < target * 0.98:
            need = target - filled
            fitting = [group for group in remaining if sizes[group] <= need * (1 + tolerance)]
            if not fitting:
                break
            chosen = min(fitting, key=lambda group: (abs(sizes[group] - need), sizes[group]))
            remaining.remove(chosen)
            assignment[chosen] = name
            filled += sizes[chosen]

    for group in remaining:
        assignment[group] = "train"

    def indices_for(split_name: str) -> np.ndarray:
        chosen = [group for group, name in assignment.items() if name == split_name]
        return np.where(np.isin(groups, chosen))[0]

    def objects_in(split_name: str) -> int:
        return int(sum(sizes[group] for group, name in assignment.items() if name == split_name))

    return {
        "train": indices_for("train"),
        "val": indices_for("val"),
        "test": indices_for("test"),
        "group_assignment": assignment,
        "objects": {"train": objects_in("train"), "val": objects_in("val"),
                    "test": objects_in("test")},
    }


def my_split_by_date(dates, val_date, test_date) -> dict:
    """Деление по датам: раньше val_date — train, до test_date — val, позже — test."""
    values = np.asarray(dates)
    val_date = np.datetime64(val_date)
    test_date = np.datetime64(test_date)

    train_index = np.where(values < val_date)[0]
    val_index = np.where((values >= val_date) & (values < test_date))[0]
    test_index = np.where(values >= test_date)[0]
    return {"train": train_index, "val": val_index, "test": test_index}


# --------------------------------------------------------------------------
# сводка по фолдам
# --------------------------------------------------------------------------


def fold_statistics(folds, y=None, groups=None) -> list:
    """Размеры фолдов, доли классов и число групп в каждом тестовом фолде."""
    result = []
    y = None if y is None else np.asarray(y)
    groups = None if groups is None else np.asarray(groups)

    for number, (train_index, test_index) in enumerate(folds, start=1):
        item = {
            "fold": number,
            "train_size": int(len(train_index)),
            "test_size": int(len(test_index)),
        }
        if y is not None:
            values, counts = np.unique(y[test_index], return_counts=True)
            item["class_share"] = {
                str(value): float(count / len(test_index))
                for value, count in zip(values, counts)
            }
        if groups is not None:
            train_groups = set(groups[train_index].tolist())
            test_groups = set(groups[test_index].tolist())
            item["groups_in_test"] = len(test_groups)
            item["group_overlap"] = len(train_groups & test_groups)
        result.append(item)
    return result
