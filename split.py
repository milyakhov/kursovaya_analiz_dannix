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


def objective(assign: dict, units: list, targets: dict, total: int, eligible: dict):
    """Целевая функция: максимальное отклонение доли + штраф за непокрытые культуры."""
    rows = row_counts(assign, units)
    deviations = {split: 100.0 * (rows[split] / total - targets[split]) for split in SPLITS}
    max_deviation = max(abs(value) for value in deviations.values())

    present = split_crops(assign, units)
    uncovered = [
        crop
        for crop in eligible
        if crop not in present["val"] or crop not in present["test"]
    ]
    score = max_deviation + COVERAGE_WEIGHT * len(uncovered)
    return score, max_deviation, deviations, rows, uncovered


def optimize(assign: dict, units: list, targets: dict, total: int, eligible: dict,
             verbose: bool = False) -> dict:
    """Локальный поиск: переносы и обмены выездов, уменьшающие отклонение долей.

    Побочный эффект оптимизации — покрытие обязательных культур: за него в
    целевой функции отвечает штраф.
    """
    best = dict(assign)
    best_score = objective(best, units, targets, total, eligible)[0]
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
                score = objective(best, units, targets, total, eligible)[0]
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
                score = objective(best, units, targets, total, eligible)[0]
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


# --------------------------------------------------------------------------
# проверки и отчёт
# --------------------------------------------------------------------------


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
    runtime: float,
) -> dict:
    units = dataset.units
    total = dataset.objects
    _, max_deviation, deviations, rows, uncovered = objective(
        assign, units, targets, total, eligible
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

    classes_present = {split: set() for split in SPLITS}
    for unit in units:
        classes_present[assign[unit.name]] |= unit.classes
    classes_missing = sorted(
        klass
        for klass in {k for unit in units for k in unit.classes}
        if klass not in classes_present["val"] or klass not in classes_present["test"]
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
    }

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "manifest": {
            "path": manifest.name,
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
        "object_classes": {
            "total": dataset.classes,
            "missing_from_val_or_test": classes_missing,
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
        "runtime_seconds": round(runtime, 3),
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

    assign = make_assignment(method, dataset.units, targets, args.seed)
    if use_optimizer and method != "date":
        assign = optimize(assign, dataset.units, targets, total, eligible, verbose=verbose)

    _, max_deviation, deviations, rows, uncovered = objective(
        assign, dataset.units, targets, total, eligible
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
    parser.add_argument("--tolerance-pp", type=float, default=3.0,
                        help="допустимое отклонение доли, процентных пунктов")
    parser.add_argument("--compare", action="store_true",
                        help="прогнать матрицу методов и пропорций 70/15/15 и 60/20/20")
    parser.add_argument("--strict", action="store_true",
                        help="вернуть код 1, если проверки не выполнены")
    parser.add_argument("--quiet", action="store_true", help="меньше печати")
    parser.add_argument("--verbose", action="store_true", help="печатать проходы поиска")
    parser.set_defaults(optimize=True)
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
    assign = make_assignment(args.method, dataset.units, targets, args.seed)
    if args.optimize and args.method != "date":
        assign = optimize(assign, dataset.units, targets, dataset.objects, eligible,
                          verbose=args.verbose)

    runtime = time.perf_counter() - started
    report = build_report(dataset, assign, targets, eligible, args, args.manifest, runtime)

    report_path = args.out_dir / "split_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_assignments(args.out_dir / "split_assignments.csv", dataset, assign)

    if not args.quiet:
        label = args.method + (" + локальный поиск" if args.optimize and args.method != "date" else "")
        print_summary(report, label)
        print(f"\nОтчёт: {report_path}")
        print(f"Назначения выездов: {args.out_dir / 'split_assignments.csv'}")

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
