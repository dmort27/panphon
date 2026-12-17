"""Tests for the fortis diacritic ͈ (U+0348, extIPA "strong articulation").

G2P systems such as Epitran's kor-Hang mapping write Korean tense (fortis)
obstruents with this diacritic (k͈ t͈ p͈ s͈ t͡ɕ͈). Previously PanPhon did not
know the diacritic and silently dropped it, so k͈ was read as k (e.g. 까다
"k͈ata" and 가다 "kata" got identical feature vectors).
"""

import unittest

from panphon import FeatureTable
from panphon.distance import Distance

FORTIS = "k͈ t͈ p͈ s͈ t͡ɕ͈".split()


class TestFortis(unittest.TestCase):
    def setUp(self):
        self.ft = FeatureTable()
        self.names = self.ft.names

    def test_segments_are_kept(self):
        self.assertEqual(self.ft.ipa_segs("k͈ata"), ["k͈", "a", "t", "a"])
        self.assertEqual(self.ft.validate_word("k͈ata"), True)

    def test_only_tense_differs_from_plain(self):
        for seg in FORTIS:
            base = seg.replace("͈", "")
            fortis = self.ft.fts(seg)
            plain = self.ft.fts(base)
            self.assertIsNotNone(fortis, seg)
            diff = [n for n in self.names if fortis[n] != plain[n]]
            self.assertEqual(diff, ["tense"], seg)
            self.assertEqual(fortis["tense"], 1, seg)

    def test_not_applied_to_sonorants(self):
        self.assertEqual(self.ft.ipa_segs("n͈"), ["n"])

    def test_distance_separates_fortis(self):
        dst = Distance()
        self.assertGreater(dst.feature_edit_distance("k͈ata", "kata"), 0)


if __name__ == "__main__":
    unittest.main()
