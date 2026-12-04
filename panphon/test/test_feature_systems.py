import csv
import dataclasses
import io
import os
import tempfile
import unicodedata
import unittest
import warnings
import zipfile
from pathlib import Path

import pandas as pd

from panphon import _panphon, distance, featuretable, permissive, sonority
from panphon.feature_systems import (
    DATA_DIR,
    CitationReminder,
    available_feature_systems,
    collapse_contour,
    get_feature_system,
    phoible_parameters_to_table,
    validate_table,
)

PHOIBLE_FEATURES = [
    "tone", "stress", "syllabic", "short", "long", "consonantal", "sonorant",
    "continuant", "delayedRelease", "approximant", "tap", "trill", "nasal",
    "lateral", "labial", "round", "labiodental", "coronal", "anterior",
    "distributed", "strident", "dorsal", "high", "low", "front", "back", "tense",
    "retractedTongueRoot", "advancedTongueRoot", "periodicGlottalSource",
    "epilaryngealSource", "spreadGlottis", "constrictedGlottis", "fortis",
    "raisedLarynxEjective", "loweredLarynxImplosive", "click",
]

VOWEL = {"syllabic": "+", "sonorant": "+", "continuant": "+",
         "approximant": "+", "dorsal": "+", "periodicGlottalSource": "+"}


def phoible_row(name, **specs):
    row = {"ID": name, "Name": name, "Description": "", "SegmentClass": "x"}
    row.update({f: "-" for f in PHOIBLE_FEATURES})
    row.update(specs)
    return row


FIXTURE_ROWS = [
    phoible_row("p", consonantal="+", labial="+"),
    phoible_row("b", consonantal="+", labial="+", periodicGlottalSource="+"),
    phoible_row("a", low="+", **VOWEL),
    phoible_row("i", high="+", front="+", **VOWEL),
    phoible_row("ai", low="+,-", high="-,+", front="-,+", **VOWEL),
    phoible_row("\u00e3", low="+", nasal="+", **VOWEL),  # precomposed ã
    phoible_row("n̪|n", consonantal="+", nasal="+", coronal="+"),
    {**phoible_row("ɻ̹̩"), **{f: "N" for f in PHOIBLE_FEATURES}},
]


def phoible_fixture_archive(path):
    """Write a zip archive laid out like PHOIBLE's CLDF release."""
    parameters = io.StringIO()
    writer = csv.DictWriter(parameters, fieldnames=list(FIXTURE_ROWS[0]))
    writer.writeheader()
    writer.writerows(FIXTURE_ROWS)
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("cldf-datasets-phoible-x/cldf/parameters.csv", parameters.getvalue())
        zf.writestr("cldf-datasets-phoible-x/cldf/values.csv", "ID\n")


class PhoibleFixtureMixin:
    """Provides `self.phoible`: the PHOIBLE system, downloading from a local fixture."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.archive = self.tmp / "phoible.zip"
        phoible_fixture_archive(self.archive)
        self.phoible = dataclasses.replace(
            get_feature_system("phoible"),
            table_path=self.tmp / "data" / "phoible_ipa_all.csv",
            source_url=self.archive.as_uri(),
        )
        self.addCleanup(self._tmp.cleanup)
        catcher = warnings.catch_warnings()
        catcher.__enter__()
        self.addCleanup(catcher.__exit__, None, None, None)
        warnings.simplefilter("ignore", CitationReminder)


class TestRegistry(unittest.TestCase):
    def test_default_system_is_panphon(self):
        self.assertEqual(featuretable.FeatureTable().system.name, "panphon")

    def test_available_systems(self):
        self.assertTrue({"panphon", "phoible"} <= set(available_feature_systems()))

    def test_spe_plus_is_alias_of_panphon(self):
        self.assertIs(get_feature_system("spe+"), get_feature_system("panphon"))

    def test_unknown_system(self):
        with self.assertRaises(ValueError):
            featuretable.FeatureTable(system="nonexistent")

    def test_feature_set_is_deprecated_alias(self):
        with self.assertWarns(DeprecationWarning):
            ft = featuretable.FeatureTable(feature_set="spe+")
        self.assertEqual(ft.system.name, "panphon")

    def test_panphon_data_is_bundled(self):
        system = get_feature_system("panphon")
        self.assertEqual(system.table_path.parent, DATA_DIR)
        self.assertTrue(system.table_path.exists())
        self.assertIsNone(system.source_url)

    def test_phoible_data_location(self):
        system = get_feature_system("phoible")
        self.assertEqual(system.table_path.parent, DATA_DIR)
        self.assertIn("@book{phoible", system.citation)


class TestPanphonFeatureCounts(unittest.TestCase):
    """The number and order of features come from the columns of ipa_all.csv."""

    @classmethod
    def setUpClass(cls):
        with open(DATA_DIR / "ipa_all.csv", encoding="utf-8") as f:
            cls.csv_names = next(csv.reader(f))[1:]
        weights = pd.read_csv(DATA_DIR / "feature_weights.csv").iloc[0]
        cls.named_weights = {k: float(v) for k, v in weights.items()}

    def check_table(self, ft):
        self.assertEqual(ft.names, self.csv_names)
        self.assertEqual(len(ft.weights), len(self.csv_names))
        self.assertEqual(dict(zip(ft.names, ft.weights)), self.named_weights)

    def test_segment_model(self):
        ft = featuretable.FeatureTable()
        self.check_table(ft)
        self.assertEqual(len(ft.fts("p").numeric()), len(self.csv_names))
        self.assertEqual(ft.fts("p").weights, ft.weights)

    def test_strict_model(self):
        self.check_table(_panphon.FeatureTable())

    def test_permissive_model(self):
        self.check_table(permissive.PermissiveFeatureTable())


class TestWeights(unittest.TestCase):
    def test_shipped_phoible_weights_are_uniform(self):
        weights = get_feature_system("phoible").read_weights(PHOIBLE_FEATURES)
        self.assertEqual(weights, [1.0] * len(PHOIBLE_FEATURES))

    def test_weights_follow_requested_order(self):
        system = get_feature_system("panphon")
        self.assertEqual(system.read_weights(["long", "syl", "velaric"]), [0.125, 1.0, 0.25])

    def test_missing_weight_is_an_error(self):
        with self.assertRaises(ValueError):
            get_feature_system("panphon").read_weights(["syl", "nonexistent"])


class TestPhoiblePreprocessing(unittest.TestCase):
    def test_collapse_contour(self):
        self.assertEqual(collapse_contour("+"), "+")
        self.assertEqual(collapse_contour("-,-"), "-")
        self.assertEqual(collapse_contour("-,+"), "0")
        self.assertEqual(collapse_contour("+,-,+"), "0")
        self.assertEqual(collapse_contour("0,+"), "0")
        self.assertEqual(collapse_contour("N"), "N")

    def test_parameters_to_table(self):
        table = phoible_parameters_to_table(pd.DataFrame(FIXTURE_ROWS))
        self.assertEqual(list(table.columns), ["ipa"] + PHOIBLE_FEATURES)
        self.assertEqual(
            list(table["ipa"]),
            ["p", "b", "a", "i", "ai", unicodedata.normalize("NFD", "\u00e3")],
        )
        validate_table(table, "phoible")
        ai = table.set_index("ipa").loc["ai"]
        self.assertEqual((ai["high"], ai["low"], ai["front"], ai["syllabic"]), ("0", "0", "0", "+"))

    def test_validate_table_rejects_bad_values(self):
        with self.assertRaises(ValueError):
            validate_table(pd.DataFrame({"ipa": ["p"], "voi": ["x"]}), "test")
        with self.assertRaises(ValueError):
            validate_table(pd.DataFrame({"seg": ["p"], "voi": ["+"]}), "test")


class TestLazyDownload(PhoibleFixtureMixin, unittest.TestCase):
    def test_downloaded_on_first_use_and_reused(self):
        self.assertFalse(self.phoible.table_path.exists())
        featuretable.FeatureTable(system=self.phoible)
        self.assertTrue(self.phoible.table_path.exists())
        self.archive.unlink()
        ft = featuretable.FeatureTable(system=self.phoible)
        self.assertEqual(ft.names, PHOIBLE_FEATURES)

    def test_stored_table_has_ipa_all_structure(self):
        self.phoible.ensure_table()
        with open(self.phoible.table_path, encoding="utf-8") as f:
            rows = list(csv.reader(f))
        self.assertEqual(rows[0], ["ipa"] + PHOIBLE_FEATURES)
        self.assertTrue(all(v in {"+", "-", "0"} for row in rows[1:] for v in row[1:]))

    def test_citation_reminder(self):
        with self.assertWarns(CitationReminder) as cm:
            featuretable.FeatureTable(system=self.phoible)
        self.assertIn("@book{phoible", str(cm.warning))
        self.assertIn("Steven Moran and Daniel McCloy", str(cm.warning))

    def test_no_reminder_for_panphon(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", CitationReminder)
            featuretable.FeatureTable()

    def test_missing_table_without_source(self):
        system = dataclasses.replace(self.phoible, source_url=None)
        with self.assertRaises(FileNotFoundError):
            featuretable.FeatureTable(system=system)


class TestPhoibleFeatureTable(PhoibleFixtureMixin, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.ft = featuretable.FeatureTable(system=self.phoible)

    def test_names_and_weights(self):
        self.assertEqual(self.ft.names, PHOIBLE_FEATURES)
        self.assertEqual(self.ft.weights, [1.0] * len(PHOIBLE_FEATURES))

    def test_fts(self):
        self.assertEqual(self.ft.fts("b")["periodicGlottalSource"], 1)
        self.assertEqual(self.ft.fts("p")["periodicGlottalSource"], -1)
        self.assertEqual(self.ft.fts("ai")["high"], 0)

    def test_segmentation(self):
        self.assertEqual(self.ft.ipa_segs("paib"), ["p", "ai", "b"])
        self.assertEqual(self.ft.ipa_segs("p\u00e3"), ["p", unicodedata.normalize("NFD", "\u00e3")])

    def test_vectors(self):
        vectors = self.ft.word_to_vector_list("pab", numeric=True)
        self.assertEqual([len(v) for v in vectors], [len(PHOIBLE_FEATURES)] * 3)
        self.assertEqual(self.ft.vector_list_to_word(vectors), "pab")
        self.assertEqual(len(self.ft.bag_of_features("pab")), 3 * len(PHOIBLE_FEATURES))

    def test_sorted_segments(self):
        keys = [tuple(seg.numeric()) for (_, seg) in self.ft.sorted_segments.segments]
        self.assertEqual(keys, sorted(keys))

    def test_strict_model(self):
        ft = _panphon.FeatureTable(system=self.phoible)
        self.assertEqual(ft.names, PHOIBLE_FEATURES)
        self.assertEqual(len(ft.weights), len(PHOIBLE_FEATURES))

    def test_permissive_model_is_panphon_only(self):
        with self.assertRaises(ValueError):
            permissive.PermissiveFeatureTable(system=self.phoible)

    def test_sonority_is_panphon_only(self):
        with self.assertRaises(ValueError):
            sonority.Sonority(feature_set=self.phoible)


class TestPhoibleDistance(PhoibleFixtureMixin, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.dist = distance.Distance(system=self.phoible)
        self.n = len(PHOIBLE_FEATURES)

    def test_unweighted(self):
        self.assertAlmostEqual(self.dist.feature_edit_distance("pa", "ba"), 1 / self.n)
        self.assertAlmostEqual(self.dist.hamming_feature_edit_distance("pa", "ba"), 1 / self.n)

    def test_weighted_uses_uniform_weights(self):
        self.assertEqual(self.dist.weighted_feature_edit_distance("pa", "ba"), 2.0)
        self.assertEqual(self.dist.weighted_insertion_cost([0] * self.n), float(self.n))

    def test_strict_model(self):
        dist = distance.Distance(system=self.phoible, feature_model="strict")
        self.assertAlmostEqual(dist.feature_edit_distance("pa", "ba"), 1 / self.n)

    def test_error_rates_use_system_segmentation(self):
        self.assertEqual(self.dist.phoneme_error_rate(["pai"], ["bai"]), 0.5)
        self.assertAlmostEqual(self.dist.feature_error_rate(["pai"], ["bai"]), 1 / (2 * self.n))

    def test_dolgopolsky_requires_panphon_features(self):
        with self.assertRaises(ValueError):
            self.dist.dolgo_prime_distance("pa", "ba")


@unittest.skipUnless(os.environ.get("PANPHON_TEST_NETWORK"), "set PANPHON_TEST_NETWORK=1 to download PHOIBLE")
class TestRealPhoibleDownload(unittest.TestCase):
    def test_download(self):
        with tempfile.TemporaryDirectory() as tmp:
            system = dataclasses.replace(
                get_feature_system("phoible"), table_path=Path(tmp) / "phoible_ipa_all.csv"
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", CitationReminder)
                ft = featuretable.FeatureTable(system=system)
        self.assertEqual(ft.names, PHOIBLE_FEATURES)
        self.assertGreater(len(ft.segments), 3000)
        self.assertEqual(ft.ipa_segs("t̠ʃai"), ["t̠ʃ", "ai"])


if __name__ == "__main__":
    unittest.main()
