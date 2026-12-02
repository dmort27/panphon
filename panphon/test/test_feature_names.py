"""Feature names are used consistently across data files, code, and docs."""

import csv
import unittest
from pathlib import Path

import regex as re
import yaml

from panphon import distance, featuretable, permissive, segment
from panphon.feature_systems import DATA_DIR, get_feature_system, validate_feature_names

README = Path(__file__).resolve().parents[2] / "README.md"


def csv_header(path):
    with open(path, encoding="utf-8") as f:
        return next(csv.reader(f))


def load_yaml(name):
    with open(DATA_DIR / name, encoding="utf-8") as f:
        return yaml.safe_load(f)


def readme_feature_list(heading):
    """Return the `* **name**:` bullets of the README section under `heading`."""
    text = README.read_text(encoding="utf-8")
    section = text.split(heading, 1)[1].split("\n#", 1)[0]
    return re.findall(r"^\* \*\*(\w+)\*\*:", section, flags=re.M)


PANPHON_NAMES = csv_header(DATA_DIR / "ipa_all.csv")[1:]


class TestFeatureSystemNames(unittest.TestCase):
    def test_feature_names_reads_header(self):
        self.assertEqual(get_feature_system("panphon").feature_names(), PANPHON_NAMES)


class TestDataFiles(unittest.TestCase):
    def test_ipa_bases_header_matches_ipa_all(self):
        self.assertEqual(csv_header(DATA_DIR / "ipa_bases.csv")[1:], PANPHON_NAMES)

    def test_weights_cover_exactly_the_features(self):
        self.assertCountEqual(csv_header(DATA_DIR / "feature_weights.csv"), PANPHON_NAMES)

    def test_feature_class_definitions(self):
        for name in ["dolgopolsky_prime.yml", "asjp.yml"]:
            for rule in load_yaml(name):
                with self.subTest(file=name, rule=rule["name"]):
                    segment.parse_feature_string(rule["def"], PANPHON_NAMES)

    def test_diacritic_definitions(self):
        for dia in load_yaml("diacritic_definitions.yml")["diacritics"]:
            with self.subTest(diacritic=dia["name"]):
                used = [*dia["content"], *(k for c in dia["conditions"] for k in c)]
                validate_feature_names(used, PANPHON_NAMES, dia["name"])

    def test_sort_order(self):
        validate_feature_names(
            [field["name"] for field in load_yaml("sort_order.yml")], PANPHON_NAMES, "sort"
        )


class TestCodeUsesTableNames(unittest.TestCase):
    def test_models_agree_on_names(self):
        for model in [featuretable.FeatureTable, permissive.PermissiveFeatureTable]:
            with self.subTest(model=model.__name__):
                self.assertEqual(model().names, PANPHON_NAMES)

    def test_segment_names_follow_table(self):
        ft = featuretable.FeatureTable()
        self.assertEqual(list(ft.fts("p")), PANPHON_NAMES)
        self.assertEqual(len(ft.fts("p")), len(PANPHON_NAMES))

    def test_dolgopolsky_classes_are_fully_parsed(self):
        labial_obstruents = distance.Distance().dolgo_prime[0][0]
        self.assertEqual(labial_obstruents, {"son": -1, "ant": 1, "cor": -1, "lab": 1})


class TestParseFeatureString(unittest.TestCase):
    def test_parses_values(self):
        self.assertEqual(
            segment.parse_feature_string("[+son, -syl; 0cor]"),
            {"son": 1, "syl": -1, "cor": 0},
        )

    def test_rejects_malformed(self):
        for ftstr in ["[-son + lab]", "[son]", "[+son ?]"]:
            with self.subTest(ftstr=ftstr), self.assertRaises(ValueError):
                segment.parse_feature_string(ftstr)

    def test_rejects_unknown_names(self):
        with self.assertRaises(ValueError):
            segment.parse_feature_string("[+son +coronal]", PANPHON_NAMES)

    def test_segment_rejects_unknown_names(self):
        with self.assertRaises(ValueError):
            segment.Segment(["son", "syl"], ftstr="[+son +cor]")

    def test_regex_from_str_honors_zero(self):
        ft = featuretable.FeatureTable()
        regex = ft.compile_regex_from_str("[+syl 0strid]")
        self.assertTrue(all(ft.fts(s)["strid"] == 0 for s in regex.pattern[1:-1].split("|")))
        with self.assertRaises(ValueError):
            ft.compile_regex_from_str("[+syl +nonexistent]")


class TestDocumentation(unittest.TestCase):
    def test_panphon_features_documented_in_order(self):
        self.assertEqual(
            readme_feature_list("### IPA Character Databases"), PANPHON_NAMES
        )

    def test_phoible_features_documented_in_order(self):
        names = csv_header(get_feature_system("phoible").weights_path)
        self.assertEqual(readme_feature_list("### PHOIBLE Features"), names)


if __name__ == "__main__":
    unittest.main()
