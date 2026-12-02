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


class TestDistanceRegressions(unittest.TestCase):
    def setUp(self):
        self.dist = distance.Distance()

    def test_xsampa_flag_positional_and_keyword(self):
        ipa = self.dist.feature_edit_distance('tʰi', 'pi')
        self.assertEqual(self.dist.feature_edit_distance('t_hi', 'pi', True), ipa)
        self.assertEqual(self.dist.feature_edit_distance('t_hi', 'pi', xsampa=True), ipa)

    def test_feature_error_rate_xsampa(self):
        self.assertEqual(self.dist.feature_error_rate(['t_hi'], ['pi'], xsampa=True),
                         self.dist.feature_error_rate(['tʰi'], ['pi']))

    def test_decorated_methods_keep_metadata(self):
        for name in ('feature_edit_distance', 'jt_hamming_feature_edit_distance_div_maxlen'):
            method = getattr(distance.Distance, name)
            self.assertEqual(method.__name__, name)
            self.assertIn('Args:', method.__doc__)

    def test_div_maxlen_of_empty_strings_is_zero(self):
        for name in dir(self.dist):
            if name.endswith('_div_maxlen'):
                with self.subTest(method=name):
                    self.assertEqual(getattr(self.dist, name)('', ''), 0)

    def test_dolgo_prime_with_every_feature_model(self):
        expected = self.dist.dolgo_prime_distance('pʰat', 'bad')
        for feature_model in ('strict', 'permissive'):
            with self.subTest(feature_model=feature_model):
                d = distance.Distance(feature_model=feature_model)
                self.assertEqual(d.dolgo_prime_distance('pʰat', 'bad'), expected)

    def test_min_edit_distance_on_strings(self):
        def unit(_):
            return 1

        def sub(a, b):
            return 0 if a == b else 1

        self.assertEqual(self.dist.min_edit_distance(unit, unit, sub, '', 'kitten', 'sitting'), 3)
        self.assertEqual(self.dist.min_edit_distance(unit, unit, sub, '', '', 'abc'), 3)
        self.assertEqual(self.dist.min_edit_distance(unit, unit, sub, '', 'abc', ''), 3)

    def test_levenshtein_distance_returns_int(self):
        self.assertIs(type(self.dist.levenshtein_distance('kitten', 'sitting')), int)
