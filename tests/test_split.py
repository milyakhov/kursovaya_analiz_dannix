#!/usr/bin/env python3
"""Тесты split.py: утечка, доли, покрытие культур, воспроизводимость.

Запуск:
    python tests/test_split.py            # стандартным unittest
    python -m pytest tests/test_split.py  # если установлен pytest

Тесты не требуют настоящего манифеста: они собирают синтетический CSV во
временной подпапке tests/_work (никаких системных временных каталогов).
"""

from __future__ import annotations

import csv
import json
import random
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import split as split_module  # noqa: E402

WORK = Path(__file__).resolve().parent / "_work"
WORK.mkdir(parents=True, exist_ok=True)

CROPS = [f"crop_{index:02d}" for index in range(12)]
RARE_CROPS = {"rare_one": 1, "rare_two": 2}


def build_manifest(path: Path, units: int = 40, seed: int = 7) -> Path:
    """Синтетический манифест.

    У каждого выезда своя дата и несколько изображений; в выезде встречается
    несколько культур (как в реальном манифесте), один выезд — крупный, чтобы
    случайное разбиение заметно «плыло» по долям.
    """
    rng = random.Random(seed)
    rows = []
    unit_ids = [f"U{index:03d}" for index in range(units)]

    def pick(index: int) -> str:
        return unit_ids[index % len(unit_ids)]

    rare_plan = {"rare_one": [pick(5)], "rare_two": [pick(6), pick(7)]}

    for position, name in enumerate(unit_ids):
        date = f"2026-{(position % 12) + 1:02d}-{(position % 27) + 1:02d}"
        size = 800 if position == 0 else 20 + rng.randint(0, 100)
        crops = [CROPS[(position + step) % len(CROPS)] for step in range(6)]
        for rare, owners in rare_plan.items():
            if name in owners:
                crops = [rare]
        crops = list(dict.fromkeys(crops))
        images = max(1, min(3, size))
        for index in range(size):
            crop = crops[index % len(crops)]
            kind = "weed" if crop.startswith("crop_") and position % 3 == 0 else "crop"
            rows.append(
                {
                    "image_sha256": f"{name}_img{index % images}",
                    "file": f"{name}_{index % images}.jpg",
                    "job": 100 + position % 5,
                    "unit": name,
                    "visit_date": date,
                    "crop": crop,
                    "kind": kind,
                    "class": f"{kind}__{crop}",
                }
            )

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return path


def run_split(manifest: Path, out_dir: Path, *extra: str) -> tuple[int, dict]:
    code = split_module.main(
        ["--manifest", str(manifest), "--out-dir", str(out_dir), *extra]
    )
    report = json.loads((out_dir / "split_report.json").read_text(encoding="utf-8"))
    return code, report


class SplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = build_manifest(WORK / "manifest.csv")

    def out(self, name: str) -> Path:
        path = WORK / name
        path.mkdir(parents=True, exist_ok=True)
        return path

    def test_shares_and_tolerance(self):
        """Доли всех трёх выборок укладываются в допуск для обеих пропорций."""
        for val_size, test_size, label in ((0.15, 0.15, "70/15/15"), (0.20, 0.20, "60/20/20")):
            with self.subTest(proportion=label):
                code, report = run_split(
                    self.manifest,
                    self.out(f"shares_{label.replace('/', '_')}"),
                    "--val-size", str(val_size), "--test-size", str(test_size), "--strict",
                )
                self.assertEqual(code, 0, report["checks"])
                self.assertTrue(report["checks"]["within_tolerance"])
                self.assertLessEqual(report["checks"]["max_deviation_pp"], 3.0)
                for split in ("train", "val", "test"):
                    target = report["splits"][split]["target"]
                    self.assertAlmostEqual(report["splits"][split]["share"], target, delta=0.03)

    def test_no_leakage(self):
        """Выезд и изображение не могут оказаться в двух выборках."""
        for method in split_module.METHODS:
            with self.subTest(method=method):
                _, report = run_split(
                    self.manifest, self.out(f"leak_{method}"), "--method", method
                )
                self.assertEqual(report["checks"]["unit_leakage"], 0)
                self.assertEqual(report["checks"]["image_leakage"], 0)
                self.assertEqual(report["checks"]["object_leakage"], 0)
                self.assertTrue(report["checks"]["units_assigned_exactly_once"])

    def test_assignment_covers_every_unit(self):
        """Каждый выезд манифеста попал ровно в одну выборку."""
        out = self.out("coverage_units")
        _, report = run_split(self.manifest, out)
        with (out / "split_assignments.csv").open(encoding="utf-8") as handle:
            names = [row["unit"] for row in csv.DictReader(handle)]
        self.assertEqual(len(names), report["manifest"]["units"])
        self.assertEqual(len(set(names)), len(names))

    def test_crop_coverage(self):
        """Культуры из >= 3 выездов присутствуют и в val, и в test."""
        _, report = run_split(self.manifest, self.out("crops"))
        self.assertTrue(report["checks"]["crop_coverage_ok"])
        self.assertEqual(
            report["checks"]["eligible_crops_covered"], report["checks"]["eligible_crops"]
        )
        for item in report["crop_coverage"]["not_covered"]:
            # в отчёте остаются только культуры, которым не хватило выездов
            self.assertLess(item["units"], report["crop_coverage"]["min_units"])

    def test_rare_crops_reported_with_reason(self):
        """Редкие культуры попадают в отчёт с причиной, а не молча теряются."""
        _, report = run_split(self.manifest, self.out("rare"))
        reported = {item["crop"]: item for item in report["crop_coverage"]["not_covered"]}
        for crop in RARE_CROPS:
            self.assertIn(crop, reported)
            self.assertIn("меньше порога", reported[crop]["reason"])

    def test_reproducibility_same_seed(self):
        """Один вход и одно зерно дают побитово одинаковое разбиение."""
        _, first = run_split(self.manifest, self.out("repro_a"), "--seed", "13")
        _, second = run_split(self.manifest, self.out("repro_b"), "--seed", "13")
        self.assertEqual(
            first["reproducibility"]["assignment_sha256"],
            second["reproducibility"]["assignment_sha256"],
        )
        self.assertEqual(first["splits"], second["splits"])

    def test_different_seed_changes_random_split(self):
        """У случайного метода другое зерно даёт другое разбиение."""
        _, first = run_split(
            self.manifest, self.out("seed_a"), "--method", "random", "--no-optimize", "--seed", "1"
        )
        _, second = run_split(
            self.manifest, self.out("seed_b"), "--method", "random", "--no-optimize", "--seed", "2"
        )
        self.assertNotEqual(
            first["reproducibility"]["assignment_sha256"],
            second["reproducibility"]["assignment_sha256"],
        )

    def test_hash_method_ignores_seed(self):
        """Хэш-разбиение воспроизводимо без зерна."""
        _, first = run_split(self.manifest, self.out("hash_a"), "--method", "hash", "--seed", "1")
        _, second = run_split(self.manifest, self.out("hash_b"), "--method", "hash", "--seed", "99")
        self.assertEqual(
            first["reproducibility"]["assignment_sha256"],
            second["reproducibility"]["assignment_sha256"],
        )

    def test_date_method_is_chronological(self):
        """Хронологическое разбиение не перемешивает даты между выборками."""
        out = self.out("dates")
        run_split(self.manifest, out, "--method", "date")
        dates = {"train": [], "val": [], "test": []}
        with (out / "split_assignments.csv").open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                dates[row["split"]].append(row["date"])
        self.assertLessEqual(max(dates["train"]), min(dates["val"]))
        self.assertLessEqual(max(dates["val"]), min(dates["test"]))

    def test_optimizer_beats_baseline(self):
        """Локальный поиск не хуже базового случайного разбиения по отклонению."""
        _, baseline = run_split(
            self.manifest, self.out("base"), "--method", "random", "--no-optimize"
        )
        _, tuned = run_split(self.manifest, self.out("tuned"), "--method", "random")
        self.assertLessEqual(
            tuned["checks"]["max_deviation_pp"], baseline["checks"]["max_deviation_pp"]
        )
        self.assertGreater(baseline["checks"]["max_deviation_pp"], 3.0)

    def test_compare_matrix(self):
        """Режим сравнения создаёт таблицу по всем методам и пропорциям."""
        out = self.out("compare")
        code = split_module.main(
            ["--manifest", str(self.manifest), "--out-dir", str(out), "--compare", "--quiet"]
        )
        self.assertEqual(code, 0)
        rows = list(csv.DictReader((out / "split_comparison.csv").open(encoding="utf-8")))
        methods = {row["method"] for row in rows}
        self.assertEqual(methods, set(split_module.METHODS))
        proportions = {(row["val_size"], row["test_size"]) for row in rows}
        self.assertIn(("0.15", "0.15"), proportions)
        self.assertIn(("0.20", "0.20"), proportions)
        for row in rows:
            self.assertEqual(int(row["unit_leakage"]), 0)
            self.assertEqual(int(row["image_leakage"]), 0)

    def test_tiny_manifest_does_not_crash(self):
        """На манифесте из трёх выездов скрипт работает и объясняет ограничения."""
        tiny = build_manifest(WORK / "tiny.csv", units=3, seed=3)
        code, report = run_split(tiny, self.out("tiny"))
        self.assertEqual(code, 0)
        self.assertEqual(report["manifest"]["units"], 3)
        self.assertEqual(report["checks"]["unit_leakage"], 0)
        self.assertTrue(report["crop_coverage"]["not_covered"])

    def test_bad_proportions_rejected(self):
        """Некорректные доли отвергаются с понятной ошибкой."""
        with self.assertRaises(SystemExit):
            split_module.main(
                ["--manifest", str(self.manifest), "--val-size", "0.5", "--test-size", "0.6"]
            )

    def test_missing_manifest_rejected(self):
        """Отсутствующий файл — понятная ошибка, а не трассировка."""
        with self.assertRaises(SystemExit):
            split_module.main(["--manifest", str(WORK / "нет_такого.csv")])


    def test_classes_documented_with_reasons(self):
        """У каждого класса в отчёте: либо объекты во всех выборках, либо причина."""
        _, report = run_split(self.manifest, self.out("classes"))
        coverage = report["class_coverage"]
        self.assertEqual(coverage["total"], len(coverage["classes"]))
        self.assertEqual(coverage["covered"] + coverage["not_covered"], coverage["total"])
        for item in coverage["classes"]:
            if item["covered"]:
                self.assertIsNone(item["reason"])
                for split in ("train", "val", "test"):
                    self.assertGreater(item[split]["objects"], 0, item["class"])
            else:
                self.assertIsNotNone(item["reason"], item["class"])
                self.assertIn(item["reason"]["code"], split_module.REASON_LABELS)
        rare = next(item for item in coverage["classes"] if item["class"] == "crop__rare_one")
        self.assertFalse(rare["covered"])
        self.assertEqual(rare["reason"]["code"], "too_few_units")
        self.assertEqual(sum(coverage["reasons"].values()), coverage["not_covered"])

    def test_report_has_no_runtime_or_paths(self):
        """В отчёте нет времени, машины и путей: они уходят в журнал запуска."""
        out = self.out("runtime")
        _, report = run_split(self.manifest, out)
        blob = json.dumps(report, ensure_ascii=False)
        self.assertNotIn("DESKTOP", blob)
        self.assertNotIn("run.log", blob)
        self.assertIsNone(re.search(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}", blob), blob[:200])
        self.assertIsNone(re.search(r"[A-Za-z]:\\", blob))
        log = (out / "run.log").read_text(encoding="utf-8")
        self.assertIn("запуск:", log)
        self.assertIn(report["manifest"]["sha256"], log)


if __name__ == "__main__":
    unittest.main(verbosity=2)
