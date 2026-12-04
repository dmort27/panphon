"""Tests that [delrel] is 0 on all syllabic sonorants (vowels), issue #26."""

import csv
import unittest
from importlib.resources import files
from typing import Dict, List

from panphon import panphonvec

Row = Dict[str, str]


def read_table(name: str) -> List[Row]:
    """Read a feature table from the package data directory.

    Args:
        name (str): file name of the CSV file (e.g. "ipa_bases.csv").

    Returns:
        List[Row]: one dict per row, mapping column names to values.
    """
    with (files("panphon") / "data" / name).open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


class TestVowelDelrel(unittest.TestCase):
    def check_table(self, name: str) -> None:
        vowels = [
            r for r in read_table(name) if r["syl"] == "+" and r["son"] == "+"
        ]
        self.assertTrue(vowels)
        for r in vowels:
            self.assertEqual(r["delrel"], "0", f"{name}: {r['ipa']}")

    def test_bases(self) -> None:
        self.check_table("ipa_bases.csv")

    def test_all(self) -> None:
        self.check_table("ipa_all.csv")

    def test_panphonvec_vowels_and_syllabic_consonants(self) -> None:
        idx = panphonvec.get_features().feature_names.index("delrel")
        for ipa in ("a", "ɛ", "ɛ̃", "n̩", "l̩", "m̩"):
            self.assertEqual(panphonvec.encode(ipa)[0][idx], 0, ipa)

    def test_panphonvec_nonsyllabic_sonorant_unchanged(self) -> None:
        idx = panphonvec.get_features().feature_names.index("delrel")
        self.assertEqual(panphonvec.encode("n")[0][idx], -1)

    def test_syllabic_round_trip(self) -> None:
        for ipa in ("n̩", "l̩", "ɛ"):
            self.assertEqual(
                panphonvec.decode(panphonvec.encode(ipa)), ipa, ipa
            )


if __name__ == "__main__":
    unittest.main()
