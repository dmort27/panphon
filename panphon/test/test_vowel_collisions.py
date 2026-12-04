"""Tests for the treatment of central vowels.

PanPhon has no feature that separates central from front or back vowels, so:

* central unrounded vowels are [+back] and *collide* with back unrounded
  vowels (and with each other);
* central rounded vowels are [-back] and *collide* with front rounded vowels
  (and with each other).

Segments that collide have identical feature vectors, so decoding a vector
returns the highest-ranked symbol in ``canonical_phonemes.csv``.
"""

import csv
import unittest
from importlib.resources import files
from typing import Dict, List

from panphon import FeatureTable, panphonvec
from panphon.canonical import read_canonical_ranks

Row = Dict[str, str]

CENTRAL_UNROUNDED = ["ɨ", "ə", "ɘ", "ɜ", "ɐ"]
CENTRAL_ROUNDED = ["ʉ", "ɵ", "ɞ"]

# (central vowel, vowel it must collide with)
COLLISIONS = [
    ("ɨ", "ɯ"),  # close central / back unrounded
    ("ɘ", "ɤ"),  # close-mid
    ("ɐ", "ʌ"),  # (near-)open-mid
    ("ʉ", "y"),  # close central / front rounded
    ("ɵ", "ø"),  # close-mid
    ("ɞ", "œ"),  # open-mid
]

# Symbol returned when decoding the vector shared by each group
DECODES_TO = {
    "ɨ": "ɨ", "ɯ": "ɨ",
    "ʌ": "ʌ", "ɐ": "ʌ", "ɤ": "ʌ", "ɘ": "ʌ",
    "y": "y", "ʉ": "y",
    "ø": "ø", "ɵ": "ø",
    "œ": "œ", "ɞ": "œ",
}


def read_table(name: str) -> Dict[str, Row]:
    """Read a feature table from the package data directory.

    Args:
        name (str): file name of the CSV file (e.g. "ipa_bases.csv").

    Returns:
        Dict[str, Row]: rows keyed by segment (first occurrence wins).
    """
    with (files("panphon") / "data" / name).open("r", encoding="utf-8") as f:
        table: Dict[str, Row] = {}
        for row in csv.DictReader(f):
            table.setdefault(row["ipa"], row)
        return table


def vector(row: Row) -> List[str]:
    """Return a row's feature values, without the segment itself."""
    return [v for k, v in row.items() if k != "ipa"]


class TestCentralVowelTables(unittest.TestCase):
    def test_tables(self) -> None:
        for name in ("ipa_bases.csv", "ipa_all.csv"):
            table = read_table(name)
            for ipa in CENTRAL_UNROUNDED:
                self.assertEqual(table[ipa]["back"], "+", f"{name}: {ipa}")
                self.assertEqual(table[ipa]["round"], "-", f"{name}: {ipa}")
            for ipa in CENTRAL_ROUNDED:
                self.assertEqual(table[ipa]["back"], "-", f"{name}: {ipa}")
                self.assertEqual(table[ipa]["round"], "+", f"{name}: {ipa}")
            for central, other in COLLISIONS:
                self.assertEqual(
                    vector(table[central]), vector(table[other]), f"{name}: {central}"
                )

    def test_no_duplicate_segments_in_ipa_all(self) -> None:
        with (files("panphon") / "data" / "ipa_all.csv").open(encoding="utf-8") as f:
            segments = [row["ipa"] for row in csv.DictReader(f)]
        self.assertEqual(len(segments), len(set(segments)))


class TestCentralVowelDecoding(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ft = FeatureTable()

    def test_canonical_rank_order(self) -> None:
        ranks = read_canonical_ranks()
        for ipa, expected in DECODES_TO.items():
            self.assertLessEqual(ranks[expected], ranks[ipa], ipa)

    def test_panphonvec_decode(self) -> None:
        for ipa, expected in DECODES_TO.items():
            self.assertEqual(panphonvec.decode(panphonvec.encode(ipa)), expected, ipa)

    def test_featuretable_decode(self) -> None:
        for ipa, expected in DECODES_TO.items():
            vectors = self.ft.word_to_vector_list(ipa, numeric=True)
            self.assertEqual(self.ft.vector_list_to_word(vectors), expected, ipa)

    def test_non_colliding_vowels_round_trip(self) -> None:
        for ipa in ("i", "e", "ɛ", "u", "o", "ɔ", "ə", "æ", "a"):
            vectors = self.ft.word_to_vector_list(ipa, numeric=True)
            self.assertEqual(self.ft.vector_list_to_word(vectors), ipa, ipa)
            self.assertEqual(panphonvec.decode(panphonvec.encode(ipa)), ipa, ipa)


if __name__ == "__main__":
    unittest.main()
