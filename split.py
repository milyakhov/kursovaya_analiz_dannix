#!/usr/bin/env python3
"""Разбиение размеченного набора изображений на train / val / test.

Скрипт читает манифест релиза датасета (CSV с полями image_sha256, file, job,
unit, visit_date, crop, kind, class) и делит объекты на три выборки так, чтобы:

  * все объекты одного изображения попали в одну выборку;
  * все изображения одного выезда (unit) попали в одну выборку;
  * доли выборок по числу объектов совпали с заданными (отклонение <= допуска);
  * каждая культура (crop), встречающаяся не менее чем в N выездах, была
    представлена и в val, и в test;
  * при одном входном файле и одном --seed результат совпадал до байта.

Единица разбиения — выезд: изображение целиком принадлежит одному выезду,
поэтому первых двух условий достаточно, чтобы исключить утечку между выборками.

Запуск:
    python split.py --manifest examples_manifest.csv --out-dir out_split
    python split.py --manifest examples_manifest.csv --compare
    python split.py --manifest examples_manifest.csv --method random --no-optimize
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

SPLITS = ("train", "val", "test")
METHODS = ("random", "greedy", "stratified", "hash", "date")

# Вес одной непокрытой культуры в целевой функции, в процентных пунктах.
# Покрытие — обязательное условие задания, поэтому оно «дороже» отклонения доли:
# одна непокрытая культура стоит столько же, сколько 10 п.п. отклонения.
COVERAGE_WEIGHT = 10.0
# Сколько проходов локального поиска делать без улучшения, прежде чем остановиться.
PATIENCE = 2
MAX_PASSES = 60
# Вес одной непокрытой болезни (класса) в целевой функции, в процентных пунктах.
# Классы — не обязательное требование задания, а цель «покрыть как можно больше»,
# поэтому они весят вдвое меньше культур.
CLASS_COVERAGE_WEIGHT = 5.0
# Штраф за выход максимального отклонения за допуск, в единицах оценки на 1 п. п.
# Большой вес делает допуск жёстким ограничением: лучше не покрыть редкий класс,
# чем выйти за допуск.
EXCESS_WEIGHT = 100.0
# Вес потерянного уже покрытого класса: пока класс нельзя терять, покрытие
# классов может только расти.
KEEP_WEIGHT = 1000.0
# Сколько проходов делает быстрый поиск при проверке покрытия одного класса.
REFINE_PASSES = 12
# Сколько троек «выезд в train, выезд в val, выезд в test» перебираем для класса.
MAX_PAIRS = 4


# --------------------------------------------------------------------------
# чтение манифеста
# --------------------------------------------------------------------------


@dataclass
class Unit:
    """Выезд: единица разбиения, которую нельзя дробить между выборками."""

    name: str
    objects: int = 0
    images: set = field(default_factory=set)
    crops: dict = field(default_factory=dict)
    kinds: dict = field(default_factory=dict)
    classes: set = field(default_factory=set)
    class_counts: dict = field(default_factory=dict)
    class_images: dict = field(default_factory=dict)
    date: str = ""

    @property
    def dominant_crop(self) -> str:
        """Культура, к которой относится больше всего объектов выезда."""
        if not self.crops:
            return ""
        return max(sorted(self.crops), key=lambda name: self.crops[name])


@dataclass
class Dataset:
    """Манифест, сгруппированный по выездам."""

    units: list
    objects: int
    images: int
    crops: int
    classes: int

    @property
    def units_by_name(self):
        return {unit.name: unit for unit in self.units}


def read_manifest(
    path: Path,
    unit_field: str = "unit",
    crop_field: str = "crop",
    kind_field: str = "kind",
    class_field: str = "class",
    image_field: str = "image_sha256",
    date_field: str = "visit_date",
) -> Dataset:
    """Прочитать манифест и сгруппировать объекты по выездам."""
    units: dict[str, Unit] = {}
    order: list[str] = []
    images: set = set()
    crops: set = set()
    classes: set = set()
    objects = 0

    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        header = reader.fieldnames or []
        missing = [name for name in (unit_field, crop_field, image_field) if name not in header]
        if missing:
            raise SystemExit(f"в манифесте нет обязательных полей: {', '.join(missing)}")

        for row in reader:
            name = row[unit_field]
            unit = units.get(name)
            if unit is None:
                unit = units[name] = Unit(name=name)
                order.append(name)

            objects += 1
            unit.objects += 1
            image = row[image_field]
            unit.images.add(image)
            images.add(image)

            crop = row.get(crop_field, "") or ""
            unit.crops[crop] = unit.crops.get(crop, 0) + 1
            crops.add(crop)

            kind = row.get(kind_field, "") or ""
            unit.kinds[kind] = unit.kinds.get(kind, 0) + 1

            klass = row.get(class_field, "") or ""
            unit.classes.add(klass)
            unit.class_counts[klass] = unit.class_counts.get(klass, 0) + 1
            unit.class_images.setdefault(klass, set()).add(image)
            classes.add(klass)

            if not unit.date:
                unit.date = row.get(date_field, "") or ""

    if not order:
        raise SystemExit("манифест пуст")

    return Dataset(
        units=[units[name] for name in order],
        objects=objects,
        images=len(images),
        crops=len(crops),
        classes=len(classes),
    )


# --------------------------------------------------------------------------
# базовые стратегии разбиения
# --------------------------------------------------------------------------


def relative_deficit(rows: dict, targets: dict, total: int, split: str) -> float:
    """Насколько выборка недобрала своей доли объектов (в долях от цели)."""
    target_rows = targets[split] * total
    if target_rows <= 0:
        return float("-inf")
    return (target_rows - rows[split]) / target_rows


def assign_random(units: list, targets: dict, seed: int) -> dict:
    """Случайное отнесение выезда к выборке — базовый уровень без балансировки."""
    rng = random.Random(seed)
    assign = {}
    for unit in units:
        draw = rng.random()
        if draw < targets["train"]:
            assign[unit.name] = "train"
        elif draw < targets["train"] + targets["val"]:
            assign[unit.name] = "val"
        else:
            assign[unit.name] = "test"
    return assign


def assign_greedy(units: list, targets: dict) -> dict:
    """Жадное размещение: крупные выезды первыми, каждый — в самую «голодную» выборку."""
    total = sum(unit.objects for unit in units)
    rows = {split: 0 for split in SPLITS}
    assign = {}
    for unit in sorted(units, key=lambda item: (-item.objects, item.name)):
        split = max(SPLITS, key=lambda name: relative_deficit(rows, targets, total, name))
        assign[unit.name] = split
        rows[split] += unit.objects
    return assign


def assign_stratified(units: list, targets: dict) -> dict:
    """То же жадное размещение, но выезды обходятся группами по культуре.

    Так каждая культура «размазывается» по всем трём выборкам, а не остаётся
    внутри одной.
    """
    total = sum(unit.objects for unit in units)
    rows = {split: 0 for split in SPLITS}
    assign = {}

    groups: dict[str, list] = defaultdict(list)
    for unit in units:
        groups[unit.dominant_crop].append(unit)

    for _, group in sorted(
        groups.items(), key=lambda item: (-sum(u.objects for u in item[1]), item[0])
    ):
        for unit in sorted(group, key=lambda item: (-item.objects, item.name)):
            split = max(SPLITS, key=lambda name: relative_deficit(rows, targets, total, name))
            assign[unit.name] = split
            rows[split] += unit.objects
    return assign


def assign_hash(units: list, targets: dict) -> dict:
    """Детерминированное разбиение по хэшу имени выезда — воспроизводимо без seed."""
    assign = {}
    for unit in units:
        digest = hashlib.sha256(unit.name.encode("utf-8")).hexdigest()[:12]
        position = int(digest, 16) / float(16 ** 12)
        if position < targets["train"]:
            assign[unit.name] = "train"
        elif position < targets["train"] + targets["val"]:
            assign[unit.name] = "val"
        else:
            assign[unit.name] = "test"
    return assign


def assign_by_date(units: list, targets: dict) -> dict:
    """Хронологическое разбиение: прошлое — train, середина — val, свежее — test."""
    total = sum(unit.objects for unit in units)
    ordered = sorted(units, key=lambda unit: (unit.date, unit.name))
    assign = {}
    seen = 0
    for unit in ordered:
        share = seen / total if total else 0.0
        if share < targets["train"]:
            assign[unit.name] = "train"
        elif share < targets["train"] + targets["val"]:
            assign[unit.name] = "val"
        else:
            assign[unit.name] = "test"
        seen += unit.objects
    return assign


def make_assignment(method: str, units: list, targets: dict, seed: int) -> dict:
    if method == "random":
        return assign_random(units, targets, seed)
    if method == "greedy":
        return assign_greedy(units, targets)
    if method == "stratified":
        return assign_stratified(units, targets)
    if method == "hash":
        return assign_hash(units, targets)
    if method == "date":
        return assign_by_date(units, targets)
    raise SystemExit(f"неизвестный метод: {method}")


# --------------------------------------------------------------------------
# оценка качества разбиения и локальный поиск
# --------------------------------------------------------------------------


def row_counts(assign: dict, units: list) -> dict:
    rows = {split: 0 for split in SPLITS}
    for unit in units:
        rows[assign[unit.name]] += unit.objects
    return rows


def split_crops(assign: dict, units: list) -> dict:
    present = {split: set() for split in SPLITS}
    for unit in units:
        present[assign[unit.name]] |= set(unit.crops)
    return present


def eligible_crops(units: list, min_units: int) -> dict[str, int]:
    """Культуры, встречающиеся не менее чем в min_units выездах.

    Их присутствие в val и test обязательно.
    """
    counts: dict[str, set] = defaultdict(set)
    for unit in units:
        for crop in unit.crops:
            counts[crop].add(unit.name)
    return {crop: len(names) for crop, names in counts.items() if len(names) >= min_units}


def eligible_classes(units: list, min_units: int) -> dict[str, int]:
    """Классы, которые в принципе можно покрыть.

    Для покрытия нужен выезд в train, выезд в val и выезд в test, поэтому класс,
    размеченный в одном-двух выездах, покрыть нельзя, сколько выезды ни
    переставляй. Такие классы попадают в отчёт с причиной «мало выездов».
    """
    counts: dict[str, set] = defaultdict(set)
    for unit in units:
        for klass in unit.class_counts:
            counts[klass].add(unit.name)
    return {klass: len(names) for klass, names in counts.items() if len(names) >= min_units}


def present_classes(assign: dict, units: list, names) -> dict:
    """В каких выборках встречается каждый класс из names."""
    present = {split: set() for split in SPLITS}
    wanted = set(names)
    for unit in units:
        hit = wanted.intersection(unit.class_counts)
        if hit:
            present[assign[unit.name]] |= hit
    return present


def covered_classes(assign: dict, units: list, names) -> set:
    """Классы из names, которые уже присутствуют во всех трёх выборках."""
    present = present_classes(assign, units, names)
    return {
        klass
        for klass in names
        if all(klass in present[split] for split in SPLITS)
    }


def objective(assign: dict, units: list, targets: dict, total: int, eligible: dict,
              eligible_classes: dict | None = None, tolerance_pp: float = 3.0,
              keep_classes=None, strict_tolerance: bool = False):
    """Целевая функция разбиения.

    Порядок важности задан весами: сначала допуск по долям (жёсткое требование
    задания), затем обязательные культуры, затем «покрыть как можно больше
    классов» и только потом — меньшее отклонение внутри допуска.
    """
    rows = row_counts(assign, units)
    deviations = {split: 100.0 * (rows[split] / total - targets[split]) for split in SPLITS}
    max_deviation = max(abs(value) for value in deviations.values())
    excess = max(0.0, max_deviation - tolerance_pp) if strict_tolerance else 0.0

    present = split_crops(assign, units)
    uncovered = [
        crop
        for crop in eligible
        if crop not in present["val"] or crop not in present["test"]
    ]

    watched = set(eligible_classes or ()) | set(keep_classes or ())
    uncovered_classes = []
    kept_violations = 0
    if watched:
        class_present = present_classes(assign, units, watched)
        uncovered_classes = sorted(
            klass
            for klass in watched
            if not all(klass in class_present[split] for split in SPLITS)
        )
        if keep_classes:
            kept_violations = sum(1 for klass in keep_classes if klass in uncovered_classes)

    score = (
        EXCESS_WEIGHT * excess
        + COVERAGE_WEIGHT * len(uncovered)
        + CLASS_COVERAGE_WEIGHT * len(uncovered_classes)
        + KEEP_WEIGHT * kept_violations
        + max_deviation
    )
    return score, max_deviation, deviations, rows, uncovered


def optimize(assign: dict, units: list, targets: dict, total: int, eligible: dict,
             eligible_classes: dict | None = None, tolerance_pp: float = 3.0,
             keep_classes=None, strict_tolerance: bool = False,
             verbose: bool = False) -> dict:
    """Локальный поиск: переносы и обмены выездов.

    Побочный эффект оптимизации — покрытие обязательных культур и как можно
    большего числа классов: за них отвечает штраф в целевой функции.
    """
    def score_of(candidate: dict) -> float:
        return objective(candidate, units, targets, total, eligible,
                         eligible_classes, tolerance_pp, keep_classes,
                         strict_tolerance)[0]

    best = dict(assign)
    best_score = score_of(best)
    stale = 0

    for step in range(MAX_PASSES):
        improved = False

        # перенос одного выезда в другую выборку
        for unit in units:
            current = best[unit.name]
            for candidate in SPLITS:
                if candidate == current:
                    continue
                best[unit.name] = candidate
                score = score_of(best)
                if score < best_score - 1e-9:
                    best_score, current, improved = score, candidate, True
                else:
                    best[unit.name] = current

        # обмен двух выездов между выборками
        for index, first in enumerate(units):
            for second in units[index + 1:]:
                left, right = best[first.name], best[second.name]
                if left == right:
                    continue
                best[first.name], best[second.name] = right, left
                score = score_of(best)
                if score < best_score - 1e-9:
                    best_score, improved = score, True
                else:
                    best[first.name], best[second.name] = left, right

        if verbose:
            print(f"  проход {step + 1}: оценка {best_score:.3f}", flush=True)

        if improved:
            stale = 0
        else:
            stale += 1
            if stale >= PATIENCE:
                break

    return best


def greedy_fill(units: list, targets: dict, total: int, fixed: dict) -> dict:
    """Разложить выезды: фиксированные — как задано, остальные — жадно по дефициту."""
    by_name = {unit.name: unit for unit in units}
    rows = {split: 0 for split in SPLITS}
    for name, split in fixed.items():
        rows[split] += by_name[name].objects
    assign = dict(fixed)
    movables = sorted(
        (unit for unit in units if unit.name not in fixed),
        key=lambda unit: (-unit.objects, unit.name),
    )
    for unit in movables:
        best_split = max(
            SPLITS, key=lambda split: (relative_deficit(rows, targets, total, split), split)
        )
        assign[unit.name] = best_split
        rows[best_split] += unit.objects
    return assign


def refine(assign: dict, units: list, targets: dict, total: int, eligible: dict,
           eligible_classes=None, tolerance_pp: float = 3.0, keep_classes=None,
           strict_tolerance: bool = True, fixed=(), passes: int = REFINE_PASSES) -> dict:
    """Быстрый локальный поиск только переносами: фиксированные выезды не двигаем."""
    hold = set(fixed)

    def score_of(candidate: dict) -> float:
        return objective(candidate, units, targets, total, eligible,
                         eligible_classes, tolerance_pp, keep_classes,
                         strict_tolerance)[0]

    best = dict(assign)
    best_score = score_of(best)
    for _ in range(passes):
        improved = False
        for unit in units:
            if unit.name in hold:
                continue
            current = best[unit.name]
            for candidate in SPLITS:
                if candidate == current:
                    continue
                best[unit.name] = candidate
                score = score_of(best)
                if score < best_score - 1e-9:
                    best_score, current, improved = score, candidate, True
                else:
                    best[unit.name] = current
        if not improved:
            break
    return best


def cover_class(units: list, targets: dict, total: int, eligible: dict,
                eligible_classes: dict, klass: str, tolerance_pp: float,
                keep_classes=None, max_pairs: int = MAX_PAIRS, passes: int = REFINE_PASSES):
    """Попробовать покрыть один класс, не выходя за допуск.

    Перебираем тройки «выезд класса в val, выезд класса в test, выезд класса в
    train»: фиксированные выезды гарантируют, что класс окажется во всех трёх
    выборках. Остальные выезды раскладываем жадно и подправляем переносами.
    Возвращаем лучший найденный вариант: (assign, max_deviation, feasible).
    Отклонение — наименьшее из найденных, то есть для больших таблиц это оценка,
    а не доказанный минимум.
    """
    class_units = sorted(
        (unit for unit in units if klass in unit.class_counts),
        key=lambda unit: (unit.objects, unit.name),
    )
    if len(class_units) < 3:
        return None, float("inf"), False

    candidates = class_units[:2]
    if class_units[-1].name not in {unit.name for unit in candidates}:
        candidates.append(class_units[-1])
    triples = [
        (first, second, third)
        for first in candidates
        for second in candidates
        for third in candidates
        if len({first.name, second.name, third.name}) == 3
    ]

    best_assign, best_deviation = None, float("inf")
    for val_unit, test_unit, train_unit in triples[:max_pairs]:
        fixed = {
            val_unit.name: "val",
            test_unit.name: "test",
            train_unit.name: "train",
        }
        attempt = greedy_fill(units, targets, total, fixed)
        attempt = refine(attempt, units, targets, total, eligible, eligible_classes,
                         tolerance_pp, keep_classes, strict_tolerance=True,
                         fixed=fixed, passes=passes)
        max_deviation = objective(attempt, units, targets, total, eligible,
                                  eligible_classes, tolerance_pp,
                                  strict_tolerance=True)[1]
        if max_deviation < best_deviation:
            best_assign, best_deviation = attempt, max_deviation
        if max_deviation <= tolerance_pp + 1e-9:
            return attempt, max_deviation, True
    return best_assign, best_deviation, False


def cover_extra(assign: dict, units: list, targets: dict, total: int, eligible: dict,
                eligible_classes: dict, tolerance_pp: float, verbose: bool = False) -> dict:
    """Дожать покрытие редких классов направленным поиском.

    Класс считается покрытым, если найден вариант в пределах допуска, где он есть
    во всех трёх выборках и не потеряны уже покрытые классы.
    """
    best = dict(assign)
    for _ in range(3):
        class_present = present_classes(best, units, set(eligible_classes))
        covered = {
            klass
            for klass in eligible_classes
            if all(klass in class_present[split] for split in SPLITS)
        }
        uncovered = [klass for klass in eligible_classes if klass not in covered]
        improved = False
        for klass in uncovered:
            attempt, deviation, feasible = cover_class(
                units, targets, total, eligible, eligible_classes, klass,
                tolerance_pp, keep_classes=covered,
            )
            if attempt is None or not feasible:
                continue
            attempt_classes = present_classes(attempt, units, covered)
            attempt_crops = split_crops(attempt, units)
            keeps_classes = all(
                all(klass in attempt_classes[split] for split in SPLITS) for klass in covered
            )
            keeps_crops = all(
                crop in attempt_crops["val"] and crop in attempt_crops["test"]
                for crop in eligible
            )
            if not (keeps_classes and keeps_crops):
                continue
            best = attempt
            improved = True
            if verbose:
                print(f"  покрыт класс {klass} (отклонение {deviation:.3f} п.п.)", flush=True)
            break
        if not improved:
            break
    return best


def class_stats(assign: dict, units: list) -> dict:
    """По каждому классу: объекты, кадры и выезды в каждой выборке."""
    stats: dict = {}
    for unit in units:
        split = assign[unit.name]
        for klass, count in unit.class_counts.items():
            item = stats.setdefault(
                klass,
                {
                    "objects": {name: 0 for name in SPLITS},
                    "images": {name: set() for name in SPLITS},
                    "units": {name: set() for name in SPLITS},
                },
            )
            item["objects"][split] += count
            item["units"][split].add(unit.name)
            item["images"][split] |= unit.class_images.get(klass, set())
    return stats


def _split_stats(item: dict, split: str) -> dict:
    """Сколько объектов, кадров и выездов даёт класс в одной выборке."""
    return {
        "objects": item["objects"][split],
        "images": len(item["images"][split]),
        "units": len(item["units"][split]),
    }


def class_coverage(assign: dict, units: list, targets: dict, total: int, eligible: dict,
                   eligible_classes: dict, tolerance_pp: float, min_units: int) -> list:
    """Таблица покрытия всех классов с причиной для каждого непокрытого.

    Причины проверяются по порядку: сначала «мало выездов» — класс физически
    нельзя покрыть, потому что для покрытия нужны выезды в train, val и test;
    затем «конфликт» — класс покрывается сам по себе, но не вместе с уже
    покрытыми классами; затем «мешает допуск» — класс покрывается только с
    отклонением долей больше допуска; иначе «не найдено».
    """
    stats = class_stats(assign, units)
    class_present = present_classes(assign, units, set(eligible_classes))
    covered = {
        klass
        for klass in eligible_classes
        if all(klass in class_present[split] for split in SPLITS)
    }

    table = []
    for klass in sorted(stats):
        item = stats[klass]
        class_units = set().union(*item["units"].values())
        entry = {
            "class": klass,
            "objects": sum(item["objects"].values()),
            "independent_units": len(class_units),
            "train": _split_stats(item, "train"),
            "val": _split_stats(item, "val"),
            "test": _split_stats(item, "test"),
        }
        is_covered = all(item["objects"][split] > 0 for split in SPLITS)
        entry["covered"] = is_covered
        entry["reason"] = None
        if is_covered:
            table.append(entry)
            continue

        if len(class_units) < min_units:
            entry["reason"] = {
                "code": "too_few_units",
                "text": REASON_LABELS["too_few_units"],
                "units": len(class_units),
            }
            table.append(entry)
            continue

        attempt, deviation, feasible = cover_class(
            units, targets, total, eligible, eligible_classes, klass,
            tolerance_pp, keep_classes=covered,
        )
        kept_ok = False
        if attempt is not None:
            attempt_present = present_classes(attempt, units, covered)
            kept_ok = all(
                all(k in attempt_present[split] for split in SPLITS) for k in covered
            )
        if feasible and not kept_ok:
            entry["reason"] = {
                "code": "conflict",
                "text": REASON_LABELS["conflict"],
                "note": CONFLICT_NOTE,
                "best_deviation_pp": round(deviation, 3),
            }
        elif feasible:
            entry["reason"] = {
                "code": "not_found",
                "text": "вариант в пределах допуска найден, но он не улучшил разбиение",
                "best_deviation_pp": round(deviation, 3),
            }
        elif deviation < float("inf"):
            entry["reason"] = {
                "code": "tolerance",
                "text": REASON_LABELS["tolerance"],
                "note": TOLERANCE_NOTE,
                "best_deviation_pp": round(deviation, 3),
            }
        else:
            entry["reason"] = {"code": "not_found", "text": REASON_LABELS["not_found"]}
        table.append(entry)
    return table


def write_run_log(path: Path, args: argparse.Namespace, dataset: Dataset, report: dict,
                  runtime: float) -> None:
    """Журнал запуска: время, пути, машина, длительность.

    В split_report.json этих сведений нет: иначе отчёт не совпадал бы при повторе.
    """
    import platform

    method = args.method
    if args.optimize and args.method != "date":
        method += " + локальный поиск"
    lines = [
        f"запуск: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"машина: {platform.node()}",
        f"манифест: {args.manifest.resolve()}",
        f"манифест sha256: {report['manifest']['sha256']}",
        f"куда: {args.out_dir.resolve()}",
        f"метод: {method}",
        f"доли: train {1.0 - args.val_size - args.test_size:.4f}, "
        f"val {args.val_size:.4f}, test {args.test_size:.4f}",
        f"допуск, п.п.: {args.tolerance_pp}",
        f"seed: {args.seed}",
        f"объектов: {dataset.objects}, выездов: {len(dataset.units)}, кадров: {dataset.images}",
        f"максимальное отклонение, п.п.: {report['checks']['max_deviation_pp']}",
        f"покрыто классов: {report['class_coverage']['covered']} "
        f"из {report['class_coverage']['total']}",
        f"время, с: {runtime:.1f}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------
# проверки и отчёт
# --------------------------------------------------------------------------

# Человеческие названия причин непокрытия — одни и те же в отчёте и в печати.
# Пояснения к причинам, где вывод получен направленным поиском, а не перебором.
CONFLICT_NOTE = (
    "по результатам направленного поиска: вариант, покрывающий класс, найден, "
    "но в нём теряются уже покрытые классы"
)
TOLERANCE_NOTE = (
    "наименьшее найденное отклонение среди делений, где класс покрыт: для больших "
    "таблиц это оценка, а не доказанный минимум"
)

REASON_LABELS = {
    "too_few_units": "мало выездов: для покрытия нужны выезды в train, val и test",
    "conflict": "конфликт: класс покрывается сам по себе, но не вместе с уже покрытыми",
    "tolerance": "мешает допуск: класс покрывается только с отклонением больше допуска",
    "not_found": "решение не найдено за отведённое число шагов поиска",
}


def check_leakage(assign: dict, units: list) -> tuple[int, int]:
    """Сколько изображений и выездов попало более чем в одну выборку."""
    unit_splits: dict[str, set] = defaultdict(set)
    image_splits: dict[str, set] = defaultdict(set)
    for unit in units:
        unit_splits[unit.name].add(assign[unit.name])
        for image in unit.images:
            image_splits[image].add(assign[unit.name])
    unit_leaks = sum(1 for splits in unit_splits.values() if len(splits) > 1)
    image_leaks = sum(1 for splits in image_splits.values() if len(splits) > 1)
    return unit_leaks, image_leaks


def tv_distance(left: dict, right: dict) -> float:
    """Расстояние полной вариации между двумя распределениями."""
    keys = set(left) | set(right)
    left_total = sum(left.values()) or 1
    right_total = sum(right.values()) or 1
    return 0.5 * sum(
        abs(left.get(key, 0) / left_total - right.get(key, 0) / right_total) for key in keys
    )


def assignment_digest(assign: dict) -> str:
    payload = ";".join(f"{name}:{assign[name]}" for name in sorted(assign))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_report(
    dataset: Dataset,
    assign: dict,
    targets: dict,
    eligible: dict,
    args: argparse.Namespace,
    manifest: Path,
) -> dict:
    units = dataset.units
    total = dataset.objects
    classes = eligible_classes(units, args.min_class_units)
    _, max_deviation, deviations, rows, uncovered = objective(
        assign, units, targets, total, eligible, classes, args.tolerance_pp
    )
    unit_leaks, image_leaks = check_leakage(assign, units)

    splits_report = {}
    for split in SPLITS:
        chosen = [unit for unit in units if assign[unit.name] == split]
        splits_report[split] = {
            "units": len(chosen),
            "images": len({image for unit in chosen for image in unit.images}),
            "objects": rows[split],
            "share": round(rows[split] / total, 6),
            "target": targets[split],
            "deviation_pp": round(deviations[split], 3),
        }

    present = split_crops(assign, units)
    unit_counts = eligible_crops(units, 1)
    coverage_missing = []
    for crop in sorted(set(unit_counts) | set(eligible)):
        if crop in eligible and crop in present["val"] and crop in present["test"]:
            continue
        in_units = unit_counts.get(crop, 0)
        if crop in eligible:
            reason = "не удалось разместить, не нарушив доли выборок"
        else:
            reason = f"встречается только в {in_units} выезд(ах), меньше порога {args.min_crop_units}"
        coverage_missing.append(
            {
                "crop": crop,
                "units": in_units,
                "objects": sum(unit.crops.get(crop, 0) for unit in units),
                "in_val": crop in present["val"],
                "in_test": crop in present["test"],
                "reason": reason,
            }
        )

    crop_shares = {}
    kind_shares = {}
    for split in SPLITS:
        chosen = [unit for unit in units if assign[unit.name] == split]
        crops: dict[str, int] = defaultdict(int)
        kinds: dict[str, int] = defaultdict(int)
        for unit in chosen:
            for crop, count in unit.crops.items():
                crops[crop] += count
            for kind, count in unit.kinds.items():
                kinds[kind] += count
        crop_shares[split] = dict(crops)
        kind_shares[split] = {
            kind: round(count / max(sum(kinds.values()), 1), 6) for kind, count in kinds.items()
        }

    digest = assignment_digest(assign)
    class_table = class_coverage(
        assign, units, targets, total, eligible, classes, args.tolerance_pp,
        args.min_class_units,
    )
    class_reasons: dict = defaultdict(int)
    for entry in class_table:
        if entry["reason"]:
            class_reasons[entry["reason"]["code"]] += 1
    checks = {
        "units_assigned_exactly_once": len(assign) == len(units),
        "unit_leakage": unit_leaks,
        "image_leakage": image_leaks,
        "object_leakage": 0,  # объект принадлежит одному изображению, а оно — одному выезду
        "tolerance_pp": args.tolerance_pp,
        "max_deviation_pp": round(max_deviation, 3),
        "within_tolerance": max_deviation <= args.tolerance_pp + 1e-9,
        "eligible_crops": len(eligible),
        "eligible_crops_covered": len(eligible) - len(uncovered),
        "crop_coverage_ok": not uncovered,
        "classes_total": len(class_table),
        "classes_covered": sum(1 for entry in class_table if entry["covered"]),
        "class_reasons": dict(sorted(class_reasons.items())),
    }

    return {
        "manifest": {
            "path": manifest.name,
            "sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
            "objects": dataset.objects,
            "units": len(units),
            "images": dataset.images,
            "crops": dataset.crops,
            "classes": dataset.classes,
        },
        "parameters": {
            "method": args.method,
            "optimized": args.optimize,
            "val_size": args.val_size,
            "test_size": args.test_size,
            "train_size": round(targets["train"], 6),
            "seed": args.seed,
            "min_crop_units": args.min_crop_units,
            "min_class_units": args.min_class_units,
            "cover_classes": bool(args.cover_classes),
        },
        "splits": splits_report,
        "checks": checks,
        "crop_coverage": {
            "min_units": args.min_crop_units,
            "eligible": len(eligible),
            "covered_in_val": len([c for c in eligible if c in present["val"]]),
            "covered_in_test": len([c for c in eligible if c in present["test"]]),
            "not_covered": coverage_missing,
        },
        "class_coverage": {
            "min_units": args.min_class_units,
            "total": len(class_table),
            "covered": sum(1 for entry in class_table if entry["covered"]),
            "not_covered": sum(1 for entry in class_table if not entry["covered"]),
            "reasons": dict(sorted(class_reasons.items())),
            "classes": class_table,
        },
        "distribution": {
            "crop_tv_distance": {
                "train_val": round(tv_distance(crop_shares["train"], crop_shares["val"]), 4),
                "train_test": round(tv_distance(crop_shares["train"], crop_shares["test"]), 4),
                "val_test": round(tv_distance(crop_shares["val"], crop_shares["test"]), 4),
            },
            "kind_shares": kind_shares,
        },
        "reproducibility": {
            "seed": args.seed,
            "assignment_sha256": digest,
            "note": "при том же манифесте, seed и методе разбиение совпадает до байта",
        },
    }


def write_assignments(path: Path, dataset: Dataset, assign: dict) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["unit", "split", "objects", "images", "dominant_crop", "date", "crops"])
        for unit in sorted(dataset.units, key=lambda item: (assign[item.name], -item.objects)):
            writer.writerow(
                [
                    unit.name,
                    assign[unit.name],
                    unit.objects,
                    len(unit.images),
                    unit.dominant_crop,
                    unit.date,
                    len(unit.crops),
                ]
            )


def print_summary(report: dict, method_label: str) -> None:
    splits = report["splits"]
    print(f"\nРазбиение: {method_label}")
    print(f"  объектов {report['manifest']['objects']}, выездов {report['manifest']['units']}, "
          f"изображений {report['manifest']['images']}")
    header = f"  {'выборка':<8}{'объектов':>10}{'доля':>9}{'цель':>8}{'откл., п.п.':>13}"
    print(header)
    for split in SPLITS:
        item = splits[split]
        print(
            f"  {split:<8}{item['objects']:>10}{item['share'] * 100:>8.2f}%"
            f"{item['target'] * 100:>7.1f}%{item['deviation_pp']:>13.2f}"
        )
    checks = report["checks"]
    print(f"  утечка выездов/изображений: {checks['unit_leakage']}/{checks['image_leakage']}")
    print(
        f"  культур из {checks['eligible_crops']} обязательных покрыто: "
        f"{checks['eligible_crops_covered']}"
    )
    coverage = report["class_coverage"]
    print(
        f"  классов всего {coverage['total']}, во всех выборках {coverage['covered']}, "
        f"не покрыто {coverage['not_covered']}"
    )
    for code, count in coverage["reasons"].items():
        print(f"    {REASON_LABELS.get(code, code)}: {count}")
    print(
        f"  максимум отклонения {checks['max_deviation_pp']} п.п. "
        f"(допуск {checks['tolerance_pp']}) — "
        f"{'в норме' if checks['within_tolerance'] else 'ВЫШЕ ДОПУСКА'}"
    )
    print(f"  sha256 разбиения: {report['reproducibility']['assignment_sha256'][:16]}…")


# --------------------------------------------------------------------------
# сравнение методов
# --------------------------------------------------------------------------


def run_once(dataset: Dataset, args: argparse.Namespace, method: str, use_optimizer: bool,
             val_size: float, test_size: float, verbose: bool = False) -> dict:
    """Одно разбиение: базовый метод, затем (необязательно) локальный поиск."""
    targets = {
        "train": 1.0 - val_size - test_size,
        "val": val_size,
        "test": test_size,
    }
    total = dataset.objects
    eligible = eligible_crops(dataset.units, args.min_crop_units)
    classes = eligible_classes(dataset.units, args.min_class_units)

    assign = make_assignment(method, dataset.units, targets, args.seed)
    if use_optimizer and method != "date":
        assign = optimize(assign, dataset.units, targets, total, eligible,
                          verbose=verbose)
        kept = covered_classes(assign, dataset.units, classes)
        assign = optimize(assign, dataset.units, targets, total, eligible,
                          classes, args.tolerance_pp, keep_classes=kept,
                          strict_tolerance=True, verbose=verbose)
        if args.cover_classes:
            assign = cover_extra(assign, dataset.units, targets, total, eligible,
                                 classes, args.tolerance_pp, verbose=verbose)

    _, max_deviation, deviations, rows, uncovered = objective(
        assign, dataset.units, targets, total, eligible, classes, args.tolerance_pp
    )
    unit_leaks, image_leaks = check_leakage(assign, dataset.units)
    return {
        "method": method,
        "optimized": bool(use_optimizer and method != "date"),
        "val_size": val_size,
        "test_size": test_size,
        "shares": {split: rows[split] / total for split in SPLITS},
        "deviations_pp": deviations,
        "max_deviation_pp": max_deviation,
        "within_tolerance": max_deviation <= args.tolerance_pp + 1e-9,
        "uncovered_crops": len(uncovered),
        "unit_leakage": unit_leaks,
        "image_leakage": image_leaks,
        "assignment_sha256": assignment_digest(assign),
        "assign": assign,
    }


def compare(args: argparse.Namespace, dataset: Dataset) -> list:
    """Матрица: методы × пропорции × (с оптимизацией и без)."""
    proportions = [(0.15, 0.15), (0.20, 0.20)]
    rows = []
    for val_size, test_size in proportions:
        for method in METHODS:
            for use_optimizer in (False, True):
                if method == "date" and not use_optimizer:
                    continue
                result = run_once(dataset, args, method, use_optimizer, val_size, test_size)
                rows.append(result)
                if not args.quiet:
                    print(
                        f"  {method:<11}{'с поиском' if result['optimized'] else 'базовый':<10}"
                        f"{int((1 - val_size - test_size) * 100)}/{int(val_size * 100)}"
                        f"/{int(test_size * 100):<4} "
                        f"макс. откл. {result['max_deviation_pp']:>6.2f} п.п. "
                        f"непокрытых культур {result['uncovered_crops']:>3}",
                        flush=True,
                    )
    return rows


def write_comparison(out_dir: Path, rows: list) -> None:
    path = out_dir / "split_comparison.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            [
                "method", "optimized", "val_size", "test_size",
                "train_share", "val_share", "test_share",
                "max_deviation_pp", "within_tolerance", "uncovered_crops",
                "unit_leakage", "image_leakage", "assignment_sha256",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    row["method"],
                    int(row["optimized"]),
                    f"{row['val_size']:.2f}",
                    f"{row['test_size']:.2f}",
                    f"{row['shares']['train']:.4f}",
                    f"{row['shares']['val']:.4f}",
                    f"{row['shares']['test']:.4f}",
                    f"{row['max_deviation_pp']:.3f}",
                    int(row["within_tolerance"]),
                    row["uncovered_crops"],
                    row["unit_leakage"],
                    row["image_leakage"],
                    row["assignment_sha256"],
                ]
            )
    print(f"\nСравнение методов: {path}")


# --------------------------------------------------------------------------
# точка входа
# --------------------------------------------------------------------------


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Разбиение манифеста датасета на train / val / test без утечки",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--manifest", required=True, type=Path, help="CSV-манифест релиза")
    parser.add_argument("--out-dir", type=Path, default=Path("out_split"),
                        help="куда положить отчёт и назначения выездов")
    parser.add_argument("--val-size", type=float, default=0.15, help="доля val")
    parser.add_argument("--test-size", type=float, default=0.15, help="доля test")
    parser.add_argument("--seed", type=int, default=42, help="зерно воспроизводимости")
    parser.add_argument("--method", choices=METHODS, default="greedy",
                        help="базовая стратегия разбиения")
    parser.add_argument("--no-optimize", dest="optimize", action="store_false",
                        help="выключить локальный поиск (базовое разбиение как есть)")
    parser.add_argument("--min-crop-units", type=int, default=3,
                        help="с какого числа выездов культура обязана быть в val и test")
    parser.add_argument("--min-class-units", type=int, default=3,
                        help="с какого числа выездов класс попадает в цели покрытия")
    parser.add_argument("--no-cover-classes", dest="cover_classes", action="store_false",
                        help="не дожимать покрытие редких классов направленным поиском")
    parser.add_argument("--tolerance-pp", type=float, default=3.0,
                        help="допустимое отклонение доли, процентных пунктов")
    parser.add_argument("--compare", action="store_true",
                        help="прогнать матрицу методов и пропорций 70/15/15 и 60/20/20")
    parser.add_argument("--strict", action="store_true",
                        help="вернуть код 1, если проверки не выполнены")
    parser.add_argument("--quiet", action="store_true", help="меньше печати")
    parser.add_argument("--verbose", action="store_true", help="печатать проходы поиска")
    parser.set_defaults(optimize=True, cover_classes=True)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if not args.manifest.exists():
        raise SystemExit(f"файл не найден: {args.manifest}")
    if not 0 < args.val_size < 1 or not 0 < args.test_size < 1:
        raise SystemExit("доли val и test должны быть в интервале (0, 1)")
    if args.val_size + args.test_size >= 1:
        raise SystemExit("сумма долей val и test должна быть меньше 1")

    started = time.perf_counter()
    dataset = read_manifest(args.manifest)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.compare:
        print(f"Манифест: {args.manifest.name} — объектов {dataset.objects}, "
              f"выездов {len(dataset.units)}, изображений {dataset.images}")
        rows = compare(args, dataset)
        write_comparison(args.out_dir, rows)
        return 0

    targets = {
        "train": 1.0 - args.val_size - args.test_size,
        "val": args.val_size,
        "test": args.test_size,
    }
    eligible = eligible_crops(dataset.units, args.min_crop_units)
    classes = eligible_classes(dataset.units, args.min_class_units)
    assign = make_assignment(args.method, dataset.units, targets, args.seed)
    if args.optimize and args.method != "date":
        assign = optimize(assign, dataset.units, targets, dataset.objects, eligible,
                          verbose=args.verbose)
        kept = covered_classes(assign, dataset.units, classes)
        assign = optimize(assign, dataset.units, targets, dataset.objects, eligible,
                          classes, args.tolerance_pp, keep_classes=kept,
                          strict_tolerance=True, verbose=args.verbose)
        if args.cover_classes:
            assign = cover_extra(assign, dataset.units, targets, dataset.objects, eligible,
                                 classes, args.tolerance_pp, verbose=args.verbose)

    runtime = time.perf_counter() - started
    report = build_report(dataset, assign, targets, eligible, args, args.manifest)

    report_path = args.out_dir / "split_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_assignments(args.out_dir / "split_assignments.csv", dataset, assign)
    write_run_log(args.out_dir / "run.log", args, dataset, report, runtime)

    if not args.quiet:
        label = args.method + (" + локальный поиск" if args.optimize and args.method != "date" else "")
        print_summary(report, label)
        print(f"\nОтчёт: {report_path}")
        print(f"Назначения выездов: {args.out_dir / 'split_assignments.csv'}")
        print(f"Журнал запуска: {args.out_dir / 'run.log'}")

    if args.strict:
        checks = report["checks"]
        ok = (
            checks["within_tolerance"]
            and checks["unit_leakage"] == 0
            and checks["image_leakage"] == 0
            and checks["crop_coverage_ok"]
        )
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
