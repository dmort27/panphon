"""Consistency tests for the [ant]/[back] specification scheme (issue #47).

[ant] and [back] jointly encode primary place of articulation:

* [ant] splits anterior (labial, dental, alveolar) from non-anterior places.
* [back] is dependent on [ant]: it splits the non-anterior places (palatal
  vs. velar/uvular) and is therefore 0 on anterior consonants, unless
  [back] is the only thing separating the segment from a neighbour
  (e.g. l vs. ɫ).
* Vowels have no consonantal place, so [ant] is 0 on them.
"""

import csv
import unittest
from importlib.resources import files
from typing import Dict, List

Row = Dict[str, str]

# Anterior consonants whose base-level [back] value is contrastive.
ANTERIOR_WITH_BACK = {"ɫ", "ɹ", "l", "l̪"}


def read_table(name: str) -> List[Row]:
    """Read a feature table from the package data directory.

    Args:
        name (str): file name of the CSV file (e.g. "ipa_bases.csv").

    Returns:
        List[Row]: one dict per row, mapping column names to values.
    """
    with (files("panphon") / "data" / name).open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def segments(rows: List[Row]) -> List[Row]:
    """Drop suprasegmental rows (tone letters), which have syl == "0"."""
    return [r for r in rows if r["syl"] != "0"]


class TestAntBackBases(unittest.TestCase):
    def setUp(self) -> None:
        self.rows = segments(read_table("ipa_bases.csv"))

    def test_vowels_have_no_ant_but_have_back(self) -> None:
        for r in self.rows:
            if r["syl"] == "+":
                self.assertEqual(r["ant"], "0", r["ipa"])
                self.assertIn(r["back"], "+-", r["ipa"])

    def test_non_vowels_specify_ant(self) -> None:
        for r in self.rows:
            if r["syl"] == "-":
                self.assertIn(r["ant"], "+-", r["ipa"])

    def test_back_specified_on_non_anterior(self) -> None:
        for r in self.rows:
            if r["ant"] == "-":
                self.assertIn(r["back"], "+-", r["ipa"])

    def test_back_unspecified_on_anterior(self) -> None:
        for r in self.rows:
            if r["ant"] == "+" and r["ipa"] not in ANTERIOR_WITH_BACK:
                self.assertEqual(r["back"], "0", r["ipa"])

    def test_labial_velars_pattern_with_w(self) -> None:
        by_ipa = {r["ipa"]: r for r in self.rows}
        for ipa in ("k͡p", "ɡ͡b", "w", "ʍ"):
            self.assertEqual((by_ipa[ipa]["ant"], by_ipa[ipa]["back"]), ("-", "+"), ipa)

    def test_plain_and_velarized_lateral_contrast(self) -> None:
        by_ipa = {r["ipa"]: r for r in self.rows}
        self.assertEqual((by_ipa["l"]["ant"], by_ipa["l"]["back"]), ("+", "-"))
        self.assertEqual((by_ipa["ɫ"]["ant"], by_ipa["ɫ"]["back"]), ("+", "+"))


class TestAntBackAll(unittest.TestCase):
    def setUp(self) -> None:
        self.rows = segments(read_table("ipa_all.csv"))
        self.by_ipa = {r["ipa"]: r for r in self.rows}

    def test_back_specified_whenever_non_anterior(self) -> None:
        for r in self.rows:
            if r["ant"] == "-":
                self.assertIn(r["back"], "+-", r["ipa"])

    def test_secondary_articulations_set_back(self) -> None:
        expected = {"tʲ": "-", "tʷ": "+", "tˠ": "+", "tˤ": "+"}
        for ipa, back in expected.items():
            self.assertEqual(self.by_ipa[ipa]["ant"], "+", ipa)
            self.assertEqual(self.by_ipa[ipa]["back"], back, ipa)

    def test_plain_anterior_stop_has_unspecified_back(self) -> None:
        self.assertEqual(self.by_ipa["t"]["back"], "0")
        self.assertEqual(self.by_ipa["t̪"]["back"], "0")


if __name__ == "__main__":
    unittest.main()
