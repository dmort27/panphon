# -*- coding: utf-8 -*-

import unittest
import panphon
from panphon import distance
from panphon.feature_systems import get_feature_system

feature_model = 'segment'
dim = len(get_feature_system('panphon').feature_names())


class TestLevenshtein(unittest.TestCase):
    def setUp(self):
        self.dist = distance.Distance(feature_model=feature_model)

    def test_trivial1(self):
        self.assertEqual(self.dist.levenshtein_distance('pop', 'pʰop'), 1)

    def test_trivial2(self):
        self.assertEqual(self.dist.levenshtein_distance('pop', 'pʰom'), 2)


class TestDolgoPrime(unittest.TestCase):
    def setUp(self):
        self.dist = distance.Distance(feature_model=feature_model)

    def test_trivial1(self):
        self.assertEqual(self.dist.dolgo_prime_distance('pop', 'bob'), 0)

    def test_trivial2(self):
        self.assertEqual(self.dist.dolgo_prime_distance('pop', 'bab'), 0)


class TestUnweightedFeatureEditDist(unittest.TestCase):
    def setUp(self):
        self.dist = distance.Distance(feature_model=feature_model)

    def test_unweighted_substitution_cost(self):
        self.assertEqual(self.dist.unweighted_substitution_cost([0, 1, -1], [0, 1, 1]) * 3, 1)

    def test_unweighted_deletion_cost(self):
        self.assertEqual(self.dist.unweighted_deletion_cost([1, -1, 1, 0]) * 4, 3.5)

    def test_trivial1(self):
        self.assertEqual(self.dist.feature_edit_distance('bim', 'pym') * dim, 3)

    def test_trivial2(self):
        self.assertEqual(self.dist.feature_edit_distance('ti', 'tʰi') * dim, 1)

    def test_xsampa(self):
        self.assertEqual(self.dist.feature_edit_distance('t i', 't_h i', xsampa=True) * dim, 1)

    def test_xsampa2(self):
        self.assertEqual(self.dist.feature_edit_distance('p u n', 'p y n', xsampa=True) * dim, 1)

    def test_xsampa3(self):
        ipa = self.dist.jt_feature_edit_distance_div_maxlen('kʰin', 'pʰin')
        xs = self.dist.jt_feature_edit_distance_div_maxlen('k_h i n', 'p_h i n', xsampa=True)
        self.assertEqual(ipa, xs)


class TestWeightedFeatureEditDist(unittest.TestCase):
    def setUp(self):
        self.dist = distance.Distance(feature_model=feature_model)

    def test_trivial1(self):
        self.assertGreater(self.dist.weighted_feature_edit_distance('ti', 'tʰu'),
                           self.dist.weighted_feature_edit_distance('ti', 'tʰi'))

    def test_trivial2(self):
        self.assertGreater(self.dist.weighted_feature_edit_distance('ti', 'te'),
                           self.dist.weighted_feature_edit_distance('ti', 'tḭ'))

    def test_length_and_tenseness_weights(self):
        # The named weights are 0.125 for length and 0.25 for tenseness.
        # Changing a feature from -1 to +1 costs twice its weight.
        for model in ['segment', 'strict', 'permissive']:
            dist = distance.Distance(feature_model=model)
            for target, expected in [('biːt', 0.25), ('bɪt', 0.5)]:
                with self.subTest(model=model, target=target):
                    self.assertEqual(
                        dist.weighted_feature_edit_distance('bit', target),
                        expected)

    def test_segment_length_and_tenseness_weights(self):
        table = self.dist.fm
        for target, expected in [('iː', 0.25), ('ɪ', 0.5)]:
            with self.subTest(target=target):
                self.assertEqual(table.fts('i').weighted_distance(table.fts(target)),
                                 expected)

    def test_every_feature_has_a_positive_weight(self):
        for model in ['segment', 'strict', 'permissive']:
            table = distance.Distance(feature_model=model).fm
            with self.subTest(model=model):
                self.assertEqual(len(table.weights), len(table.names))
                self.assertTrue(all(w > 0 for w in table.weights))

    def test_tone_features_have_small_weights(self):
        table = self.dist.fm
        weights = dict(zip(table.names, table.weights))
        for name in ['hitone', 'hireg']:
            with self.subTest(feature=name):
                self.assertGreater(weights[name], 0)
                self.assertLess(weights[name], min(
                    w for n, w in weights.items() if n not in ('hitone', 'hireg')))

    def test_tone_differences_have_cost(self):
        for model in ['segment', 'strict', 'permissive']:
            dist = distance.Distance(feature_model=model)
            with self.subTest(model=model):
                self.assertGreater(
                    dist.weighted_feature_edit_distance('ta˥', 'ta˩'), 0)
                self.assertGreater(
                    dist.weighted_feature_edit_distance('ta˥', 'ta˩'),
                    dist.weighted_feature_edit_distance('ta˥', 'ta˦'))


class TestWeightsFollowFeatureNames(unittest.TestCase):
    """Weights are matched to features by name (length 0.125, tenseness 0.25)."""

    def test_length_and_tenseness_weights(self):
        for model in ['segment', 'strict', 'permissive']:
            dist = distance.Distance(feature_model=model)
            for target, expected in [('biːt', 0.25), ('bɪt', 0.5)]:
                with self.subTest(model=model, target=target):
                    self.assertEqual(dist.weighted_feature_edit_distance('bit', target), expected)

    def test_segment_weighted_distance(self):
        ft = distance.Distance().fm
        self.assertEqual(ft.fts('i').weighted_distance(ft.fts('iː')), 0.25)
        self.assertEqual(ft.fts('i').weighted_distance(ft.fts('ɪ')), 0.5)


class TestHammingFeatureEditDistanceDivMaxlen(unittest.TestCase):
    def setUp(self):
        self.dist = distance.Distance(feature_model=feature_model)

    def test_hamming_substitution_cost(self):
        self.assertEqual(self.dist.hamming_substitution_cost(['+', '-', '0'], ['0', '-', '0']) * 3, 1)

    def test_trivial1(self):
        self.assertEqual(self.dist.hamming_feature_edit_distance_div_maxlen('pa', 'ba') * dim * 2, 1)

    def test_trivial2(self):
        self.assertEqual(self.dist.hamming_feature_edit_distance_div_maxlen('i', 'pi') * 2, 1)

    def test_trivial3(self):
        self.assertEqual(self.dist.hamming_feature_edit_distance_div_maxlen('sɛks', 'ɛɡz'), (1 + (1 / dim) + (1 / dim)) / 4)

    def test_trivial4(self):
        self.assertEqual(self.dist.hamming_feature_edit_distance_div_maxlen('k', 'ɡ'), 1 / dim)


class TestMany(unittest.TestCase):
    def setUp(self):
        self.dist = distance.Distance(feature_model=feature_model)

    def test_fast_levenshtein_distance(self):
        self.assertEqual(self.dist.fast_levenshtein_distance('p', 'b'), 1)

    def test_fast_levenshtein_distance_div_maxlen(self):
        self.assertEqual(self.dist.fast_levenshtein_distance_div_maxlen('p', 'b'), 1)

    def test_dolgo_prime_distance(self):
        self.assertEqual(self.dist.dolgo_prime_distance('p', 'b'), 0)

    def test_dolgo_prime_div_maxlen(self):
        self.assertEqual(self.dist.dolgo_prime_distance_div_maxlen('p', 'b'), 0)

    def test_feature_edit_distance(self):
        self.assertEqual(self.dist.feature_edit_distance('p', 'b'), 1 / dim)

    def test_jt_feature_edit_distance(self):
        self.assertEqual(self.dist.jt_feature_edit_distance('p', 'b'), 1 / dim)

    def test_feature_edit_distance_div_maxlen(self):
        self.assertEqual(self.dist.feature_edit_distance_div_maxlen('p', 'b'), 1 / dim)

    def test_jt_feature_edit_distance_div_maxlen(self):
        self.assertEqual(self.dist.jt_feature_edit_distance_div_maxlen('p', 'b'), 1 / dim)

    def test_hamming_feature_edit_distance(self):
        self.assertEqual(self.dist.hamming_feature_edit_distance('p', 'b'), 1 / dim)

    def test_jt_hamming_feature_edit_distance(self):
        self.assertEqual(self.dist.jt_hamming_feature_edit_distance('p', 'b'), 1 / dim)

    def test_hamming_feature_edit_distance_div_maxlen(self):
        self.assertEqual(self.dist.hamming_feature_edit_distance_div_maxlen('p', 'b'), 1 / dim)

    def test_jt_hamming_feature_edit_distance_div_maxlen(self):
        self.assertEqual(self.dist.jt_hamming_feature_edit_distance_div_maxlen('p', 'b'), 1 / dim)

class TestXSampa(unittest.TestCase):
    def setUp(self):
        self.dist = distance.Distance(feature_model=feature_model)
        self.ft = panphon.FeatureTable()

    def test_feature_edit_distance(self):
        self.assertEqual(self.dist.feature_edit_distance("p_h", "p", xsampa=True), 1 / dim)

    def test_normalized_weighted_distance(self):
        pairs = [
            (('bit', 'biːt'), ('bit', 'bi:t')),
            (('bit', 'bɪt'), ('bit', 'bIt')),
            (('t͡ʃ', 'ʃ'), ('tS', 'S')),
            (('a', 'ã'), ('a', 'a~')),
            (('p', 'pʰ'), ('p', 'p_h')),
            (('', 'ʃ'), ('', 'S')),
            (('', ''), ('', '')),
        ]
        for model in ('segment', 'strict', 'permissive'):
            dist = distance.Distance(feature_model=model)
            normalized = dist.weighted_feature_edit_distance_div_maxlen
            for ipa, xs in pairs:
                with self.subTest(model=model, ipa=ipa):
                    self.assertEqual(normalized(*ipa),
                                     normalized(*xs, xsampa=True))
