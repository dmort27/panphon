"""Tests for the specification of [strid] (issue #42).

[strid] is + on fricatives and affricates that are alveolar, post-alveolar,
labiodental or uvular, - on all other fricatives and affricates, and 0 on all
other segments.
"""

import csv
import unicodedata
import unittest
from importlib.resources import files
from typing import Dict, List

from panphon import FeatureTable, panphonvec

Row = Dict[str, str]

PLUS = "s z s̪ z̪ ʃ ʒ ʂ ʐ ɕ ʑ f v χ ʁ t͡s d͡z t͡ʃ d͡ʒ t͡ɕ d͡ʑ p͡f b͡v q͡χ ɢ͡ʁ".split()
MINUS = "ɸ β θ ð ç ʝ x ɣ ħ ʕ ɬ ɮ p͡ɸ b͡β c͡ç ɟ͡ʝ k͡x ɡ͡ɣ t͡ɬ".split()
ZERO = "p t k q ʔ b d ɡ m n ŋ ɱ ɾ r ɹ l j w ʋ h ɦ ʍ ʘ ǃ i a ə u".split()


def nfd(s: str) -> str:
    """Normalize a string to NFD (the form used in the data files)."""
    return unicodedata.normalize("NFD", s)


def read_table(name: str) -> Dict[str, Row]:
    """Read a feature table from the package data directory.

    Args:
        name (str): file name of the CSV file (e.g. "ipa_bases.csv").

    Returns:
        Dict[str, Row]: rows keyed by NFD-normalized segment.
    """
    with (files("panphon") / "data" / name).open("r", encoding="utf-8") as f:
        return {nfd(row["ipa"]): row for row in csv.DictReader(f)}


def is_obstruent_continuant_or_affricate(row: Row) -> bool:
    """Whether a base row is a fricative or affricate. (h, ɦ and ʍ are
    [+son] approximants in PanPhon and are not included.)"""
    return (
        row["syl"] == "-"
        and row["son"] == "-"
        and row["cons"] == "+"
        and (row["cont"] == "+" or row["delrel"] == "+")
    )


class TestStridentTables(unittest.TestCase):
    def check_table(self, name: str) -> None:
        table = read_table(name)
        for ipa in PLUS:
            self.assertEqual(table[nfd(ipa)]["strid"], "+", f"{name}: {ipa}")
        for ipa in MINUS:
            self.assertEqual(table[nfd(ipa)]["strid"], "-", f"{name}: {ipa}")
        for ipa in ZERO:
            self.assertEqual(table[nfd(ipa)]["strid"], "0", f"{name}: {ipa}")

    def test_bases(self) -> None:
        self.check_table("ipa_bases.csv")

    def test_all(self) -> None:
        self.check_table("ipa_all.csv")

    def test_bases_specified_exactly_on_fricatives_and_affricates(self) -> None:
        listed = {nfd(s) for s in PLUS + MINUS}
        for ipa, row in read_table("ipa_bases.csv").items():
            expected_specified = is_obstruent_continuant_or_affricate(row) or ipa in listed
            self.assertEqual(row["strid"] != "0", expected_specified, ipa)

    def test_diacritic_variants_inherit_strid(self) -> None:
        table = read_table("ipa_all.csv")
        for ipa, expected in (("sʼ", "+"), ("ʃʰ", "+"), ("s̩", "+"), ("xʼ", "-"),
                              ("t͡sʰ", "+"), ("tʰ", "0"), ("ã", "0")):
            self.assertEqual(table[nfd(ipa)]["strid"], expected, ipa)


class TestStridentApis(unittest.TestCase):
    def test_featuretable(self) -> None:
        ft = FeatureTable()
        idx = ft.names.index("strid")
        for ipa in ("s", "ʃ", "f", "χ"):
            self.assertEqual(ft.fts(ipa).numeric()[idx], 1, ipa)
        for ipa in ("θ", "x", "ɬ"):
            self.assertEqual(ft.fts(ipa).numeric()[idx], -1, ipa)
        for ipa in ("t", "m", "a", "h", "ɦ", "ʍ"):
            self.assertEqual(ft.fts(ipa).numeric()[idx], 0, ipa)

    def test_panphonvec(self) -> None:
        idx = panphonvec.get_features().feature_names.index("strid")
        for ipa, expected in (("s", 1), ("t͡ʃ", 1), ("x", -1), ("k͡x", -1), ("t", 0)):
            self.assertEqual(panphonvec.encode(ipa)[0][idx], expected, ipa)


if __name__ == "__main__":
    unittest.main()
