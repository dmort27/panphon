# -*- coding: utf-8 -*-

import collections
import csv
import unicodedata
from collections.abc import Sequence
from functools import reduce
from importlib.resources import files
from typing import Any, List, Dict, Tuple, cast

import numpy
import pandas as pd
import regex as re

from . import xsampa
from .feature_systems import DEFAULT_SYSTEM, FeatureSystem, resolve_system
from .segment import Segment, parse_feature_string


class SegmentSorter:
    """Lazily sort a list of (IPA, Segment) pairs by their numeric feature vectors.

    Note that the list passed in is sorted in place.

    Args:
        segments (List[Tuple[str, Segment]]): (IPA string, Segment) pairs
    """

    def __init__(self, segments: List[Tuple[str, Segment]]) -> None:
        self._segments = segments
        self._sorted = False

    @property
    def segments(self) -> List[Tuple[str, Segment]]:
        """The segments, sorted by numeric feature vector on first access.

        Returns:
            List[Tuple[str, Segment]]: sorted (IPA string, Segment) pairs
        """
        if not self._sorted:
            self.sort_segments()
        return self._segments

    def sort_segments(self) -> None:
        """Sort the segments in place by numeric feature vector."""
        self._segments.sort(key=self.segment_key)
        self._sorted = True

    @staticmethod
    def segment_key(segment_tuple: Tuple[str, Segment]) -> Tuple[int, ...]:
        """Return the sort key for an (IPA, Segment) pair.

        Args:
            segment_tuple (Tuple[str, Segment]): an (IPA string, Segment) pair

        Returns:
            Tuple[int, ...]: the numeric feature values of the Segment
        """
        return tuple(segment_tuple[1].numeric())


class FeatureTable(object):
    """The basic PanPhon object for representing the features of sets of segments.

    Parameters
    ----------
    system : str or FeatureSystem, optional
        The feature system to use: ``'panphon'`` (the default) or
        ``'phoible'``; see `panphon.feature_systems`. PHOIBLE data are
        downloaded the first time they are used.
    feature_set : str, optional
        Deprecated alias for `system`.
    """

    TRIE_LEAF_MARKER = None

    def __init__(
        self,
        system: str | FeatureSystem = DEFAULT_SYSTEM,
        *,
        feature_set: str | None = None,
    ) -> None:
        self.system = resolve_system(system, feature_set)
        table = self.system.read_table()
        self.names = list(table.columns[1:])
        self.weights = self.system.read_weights(self.names)
        self.segments, self.seg_dict = self._read_bases(table, self.weights)
        self.seg_regex = self._build_seg_regex()
        self.seg_trie = self._build_seg_trie()
        self.longest_seg = max([len(x) for x in self.seg_dict.keys()])
        self.xsampa = xsampa.XSampa()
        self.canonical_phonemes = self._build_canonical_phonemes()

        self.sorted_segments = SegmentSorter(
            self.segments
        )  # used for quick binary searches

        # Build hash table for feature vector to phoneme mapping
        self.vector_hash_table = self._build_vector_hash_table()

    @staticmethod
    def normalize(data: str) -> str:
        """Return the NFD Unicode normalization of a string

        Args:
            data (str): string to be normalized

        Returns:
            str: NFD-normalized version of `data`
        """
        return unicodedata.normalize("NFD", data)

    def _read_bases(
        self, table: pd.DataFrame, weights: list[float]
    ) -> tuple[list[tuple[str, Segment]], dict[str, Segment]]:
        spec_to_int = {"+": 1, "0": 0, "-": -1}
        df = table.copy()
        df["ipa"] = df["ipa"].apply(self.normalize)
        df[self.names] = df[self.names].map(lambda x: spec_to_int[x])
        segments = [
            (
                row["ipa"],
                Segment(
                    self.names, cast(dict[str, int], row[1:].to_dict()), weights=weights
                ),
            )
            for (_, row) in df.iterrows()
        ]
        return segments, dict(segments)

    def _build_seg_regex(self) -> re.Pattern:
        segs = sorted(self.seg_dict.keys(), key=lambda x: len(x), reverse=True)
        return re.compile(r"(?P<all>{})".format("|".join(map(re.escape, segs))))

    def _build_seg_trie(self) -> dict[str | None, Any]:
        trie: dict[str | None, Any] = {}
        for seg in self.seg_dict.keys():
            node = trie
            for char in seg:
                if char not in node:
                    node[char] = {}
                node = node[char]
            node[self.TRIE_LEAF_MARKER] = None
        return trie

    def _build_canonical_phonemes(self, fn: str = "canonical_phonemes.csv") -> List[str]:
        phonemes: list[str] = []
        with files("panphon").joinpath("data").joinpath(fn).open(encoding="utf-8") as f:
            reader = csv.reader(f)
            for row in reader:
                phonemes.append(row[0])
        return phonemes

    @staticmethod
    def _vector_to_hash(vector: tuple[int, ...]) -> int:
        """Convert a feature vector to a hashable key.

        Args:
            vector (tuple): Feature vector as a tuple of values

        Returns:
            int: Hash of the feature vector
        """
        return hash(vector)

    def _build_vector_hash_table(self) -> Dict[int, str]:
        """Build a hash table mapping feature vectors to phonemes.

        When multiple phonemes share the same feature vector, prefers:
        1. Phonemes in self.canonical_phonemes (preferring the first occurrence
           in the canonical_phonemes list)
        2. Otherwise, the first phoneme encountered in self.segments

        Returns:
            dict: Mapping from feature vector hash to phoneme string
        """
        # Build an index for canonical phonemes to track their order
        canonical_order = {
            phoneme: idx for idx, phoneme in enumerate(self.canonical_phonemes)
        }

        hash_table: Dict[int, str] = {}

        for ipa, segment in self.segments:
            # Convert segment data to a hashable tuple using the canonical order
            vector_tuple = tuple(segment.data.get(name, 0) for name in self.names)
            vector_hash = self._vector_to_hash(vector_tuple)

            # Determine if we should use this phoneme for this feature vector
            if vector_hash not in hash_table:
                # First phoneme with this feature vector
                hash_table[vector_hash] = ipa
            else:
                # Multiple phonemes with same feature vector
                current_phoneme = hash_table[vector_hash]

                # Get canonical status and order for both phonemes
                current_is_canonical = current_phoneme in canonical_order
                new_is_canonical = ipa in canonical_order

                if new_is_canonical and not current_is_canonical:
                    # Replace non-canonical with canonical phoneme
                    hash_table[vector_hash] = ipa
                elif new_is_canonical and current_is_canonical:
                    # Both are canonical - prefer the one that appears first in canonical_phonemes
                    if canonical_order[ipa] < canonical_order[current_phoneme]:
                        hash_table[vector_hash] = ipa
                # If both are non-canonical, keep the first one encountered

        return hash_table

    def fts(self, ipa: str, normalize: bool = True) -> Segment:
        """Return the Segment object corresponding to an IPA segment

        Args:
            ipa (str): IPA segment (consonant or vowel)
            normalize (bool): whether to pre-normalize the segment

        Returns:
            Segment: the features of `ipa`; if `ipa` is not in the database, a
                     Segment in which every feature is 0
        """
        if normalize:
            ipa = FeatureTable.normalize(ipa)
        if ipa in self.seg_dict:
            return self.seg_dict[ipa]
        else:
            return Segment(
                self.names, {name: 0 for name in self.names}, weights=self.weights
            )

    def longest_one_seg_prefix(self, word: str, normalize: bool = True) -> str:
        """Return longest Unicode IPA prefix of a word

        Args:
            word (str): input word as Unicode IPA string
            normalize (bool): whether the word should be pre-normalized

        Returns:
            str: longest single-segment prefix of `word` in database
        """
        if normalize:
            word = FeatureTable.normalize(word)
        last_found_length = 0
        node = self.seg_trie
        for pos in range(len(word) + 1):
            if pos == len(word) or word[pos] not in node:
                return word[:last_found_length]
            node = node[word[pos]]
            if self.TRIE_LEAF_MARKER in node:
                last_found_length = pos + 1
        return ""

    def ipa_segs(self, word: str, normalize: bool = True) -> list[str]:
        """Returns a list of segments from a word

        Args:
            word (str): input word as Unicode IPA string
            normalize (bool): whether to pre-normalize the word

        Returns:
            list: list of strings corresponding to segments found in `word`
        """
        if normalize:
            word = FeatureTable.normalize(word)
        return self._segs(word, include_invalid=False, normalize=normalize)

    def validate_word(self, word: str, normalize: bool = True) -> bool:
        """Returns True if `word` consists exhaustively of valid IPA segments

        Args:
            word (str): input word as Unicode IPA string
            normalize (bool): whether to pre-normalize the word

        Returns:
            bool: True if `word` can be divided exhaustively into IPA segments
                  that exist in the database

        """
        return not self._segs(
            word, include_valid=False, include_invalid=True, normalize=normalize
        )

    def word_fts(self, word: str, normalize: bool = True) -> list[Segment]:
        """Return a list of Segment objects corresponding to the segments in
           word.

        Args:
            word (str): word consisting of IPA segments
            normalize (bool): whether to pre-normalize the word

        Returns:
            list: list of Segment objects corresponding to word
        """
        return [self.fts(ipa, False) for ipa in self.ipa_segs(word, normalize)]

    def word_array(
        self, ft_names: list[str], word: str, normalize: bool = True
    ) -> numpy.ndarray:
        """Return a ndarray of features namd in ft_name for the segments in word

        Args:
            ft_names (list): strings naming subset of features in self.names
            word (str): word to be analyzed
            normalize (bool): whether to pre-normalize the word

        Returns:
            ndarray: segments in rows, features in columns as [-1, 0, 1]
        """
        return numpy.array(
            [
                [s.data.get(ft, 0) for ft in ft_names]
                for s in self.word_fts(word, normalize)
            ]
        )

    def bag_of_features(self, word: str, normalize: bool = True) -> numpy.ndarray:
        """Return a vector in which each dimension is the number of times a feature-value pair occurs in the word

        Args:
            word (str): word consisting of IPA segments
            normalize (bool): whether to pre-normalize the word

        Returns:
            array: array of integers corresponding to a bag of feature-value pair counts
        """
        word_features = self.word_fts(word, normalize)
        features = [v + f for f in self.names for v in ["+", "0", "-"]]
        bag = collections.OrderedDict()
        for f in features:
            bag[f] = 0
        vdict = {-1: "-", 0: "0", 1: "+"}
        for w in word_features:
            for f, v in w.items():
                bag[vdict[v] + f] += 1
        return numpy.array(list(bag.values()))

    def seg_known(self, segment: str, normalize: bool = True) -> bool:
        """Return True if `segment` is in segment <=> features database

        Args:
            segment (str): consonant or vowel
            normalize (bool): whether to pre-normalize the segment

        Returns:
            bool: True, if `segment` is in the database
        """
        if normalize:
            segment = FeatureTable.normalize(segment)
        return segment in self.seg_dict

    def segs_safe(self, word: str, normalize: bool = True) -> list[str]:
        """Return a list of segments (as strings) from a word

        Characters that are not valid segments are included in the list as
        individual characters.

        Args:
            word (str): word as an IPA string
            normalize (bool): whether to pre-normalize the word

        Returns:
            list: list of Unicode IPA strings corresponding to segments in
                  `word`
        """
        if normalize:
            word = FeatureTable.normalize(word)
        return self._segs(word, include_invalid=True, normalize=normalize)

    def _segs(
        self,
        word: str,
        *,
        include_valid: bool = True,
        include_invalid: bool,
        normalize: bool = True,
    ) -> list[str]:
        if normalize:
            word = FeatureTable.normalize(word)
        segs = []
        while word:
            m = self.longest_one_seg_prefix(word, False)
            if m:
                if include_valid:
                    segs.append(m)
                word = word[len(m) :]
            else:
                if include_invalid:
                    segs.append(word[0])
                word = word[1:]
        return segs

    def filter_segs(self, segs: list[str], normalize: bool = True) -> list[str]:
        """Given list of strings, return only those which are valid segments

        Args:
            segs (list): list of IPA Unicode strings
            normalize (bool): whether to pre-normalize the segments

        Return:
            list: list of IPA Unicode strings identical to `segs` but with
                  invalid segments filtered out
        """
        return list(filter(lambda seg: self.seg_known(seg, normalize), segs))

    def filter_string(self, word: str, normalize: bool = True) -> str:
        """Return a string like the input but containing only legal IPA segments

        Args:
            word (str): input string to be filtered
            normalize (bool): whether to pre-normalize the word (and return a normalized string)

        Returns:
            str: string identical to `word` but with invalid IPA segments
                     absent

        """
        return "".join(self.ipa_segs(word, normalize))

    def fts_intersection(self, segs: list[str], normalize: bool = True) -> Segment:
        """Return a Segment object containing the features shared by all segments

        Args:
            segs (list): IPA segments
            normalize (bool): whether to pre-normalize the segments

        Returns:
            Segment: the features shared by all segments in segs
        """
        return reduce(
            lambda a, b: a & b,
            [self.fts(s, normalize) for s in self.filter_segs(segs, normalize)],
        )

    def fts_match_all(
        self, fts: dict[str, int], inv: list[str], normalize: bool = True
    ) -> bool:
        """Return `True` if all segments in `inv` matches the features in fts

        Args:
            fts (dict): a dictionary of features
            inv (list): a collection of IPA segments represented as Unicode
                        strings
            normalize (bool): whether to pre-normalize the segments

        Returns:
            bool: `True` if all segments in `inv` match the features in `fts`
        """

        def matches_fts(seg: Segment, fts_dict: dict[str, int]) -> bool:
            """Return `True` if `seg` has every feature value in `fts_dict`

            Args:
                seg (Segment): segment to test
                fts_dict (dict): mapping from feature names to values

            Returns:
                bool: `True` if `seg` matches `fts_dict`
            """
            return all(seg.data.get(k, 0) == v for k, v in fts_dict.items())

        return all(matches_fts(self.fts(s, normalize), fts) for s in inv)

    def fts_match_any(
        self, fts: dict[str, int], inv: list[str], normalize: bool = True
    ) -> bool:
        """Return `True` if any segments in `inv` matches the features in fts

        Args:
            fts (dict): a dictionary of features
            inv (list): a collection of IPA segments represented as Unicode
                        strings
            normalize (bool): whether to pre-normalize the segments

        Returns:
            bool: `True` if any segments in `inv` matches the features in `fts`
        """

        def matches_fts(seg: Segment, fts_dict: dict[str, int]) -> bool:
            """Return `True` if `seg` has every feature value in `fts_dict`

            Args:
                seg (Segment): segment to test
                fts_dict (dict): mapping from feature names to values

            Returns:
                bool: `True` if `seg` matches `fts_dict`
            """
            return all(seg.data.get(k, 0) == v for k, v in fts_dict.items())

        return any(matches_fts(self.fts(s, normalize), fts) for s in inv)

    def fts_contrast(
        self, fs: dict[str, int], ft_name: str, inv: list[str], normalize: bool = True
    ) -> bool:
        """Return `True` if there is a segment in `inv` that contrasts in feature
        `ft_name`.

        Args:
            fs (dict): feature specifications used to filter `inv`.
            ft_name (str): name of the feature where contrast must be present.
            inv (list): collection of segments represented as Unicode strings.
            normalize (bool): whether to pre-normalize the segments

        Returns:
            bool: `True` if two segments in `inv` are identical in features except
                  for feature `ft_name`
        """

        def matches_fts(seg: Segment, fts_dict: dict[str, int]) -> bool:
            """Return `True` if `seg` has every feature value in `fts_dict`

            Args:
                seg (Segment): segment to test
                fts_dict (dict): mapping from feature names to values

            Returns:
                bool: `True` if `seg` matches `fts_dict`
            """
            return all(seg.data.get(k, 0) == v for k, v in fts_dict.items())

        inv_segs: filter = filter(
            lambda x: matches_fts(x, fs), map(lambda seg: self.fts(seg, normalize), inv)
        )
        for a in inv_segs:
            for b in inv_segs:
                if a != b:
                    if a.differing_specs(b) == [ft_name]:
                        return True
        return False

    def fts_count(
        self, fts: dict[str, int], inv: list[str], normalize: bool = True
    ) -> int:
        """Return the count of segments in an inventory matching a given
        feature mask.

        Args:
            fts (dict): feature mask mapping feature names to values
            inv (list): inventory of segments (as Unicode IPA strings)
            normalize (bool): whether to pre-normalize the segments

        Returns:
            int: number of segments in `inv` that match feature mask `fts`
        """

        def matches_fts(seg: Segment, fts_dict: dict[str, int]) -> bool:
            """Return `True` if `seg` has every feature value in `fts_dict`

            Args:
                seg (Segment): segment to test
                fts_dict (dict): mapping from feature names to values

            Returns:
                bool: `True` if `seg` matches `fts_dict`
            """
            return all(seg.data.get(k, 0) == v for k, v in fts_dict.items())

        return len(
            list(filter(lambda s: matches_fts(self.fts(s, normalize), fts), inv))
        )

    def match_pattern(
        self, pat: list[dict[str, int]], word: str, normalize: bool = True
    ) -> list[Segment] | None:
        """Implements fixed-width pattern matching.

        Matches just in case pattern is the same length (in segments) as the
        word and each of the segments in the pattern is a featural subset of the
        corresponding segment in the word. Matches return the corresponding list
        of feature sets; failed matches return None.

        Args:
           pat (list): pattern consisting of a sequence of feature dicts
           word (str): a Unicode IPA string consisting of zero or more
                           segments
           normalize (bool): whether to pre-normalize the word

        Returns:
            list: corresponding list of Segment objects or, if there is no match,
                  None
        """
        segs = self.word_fts(word, normalize)
        if len(pat) != len(segs):
            return None
        else:

            def matches_pattern(seg: Segment, pattern: dict[str, int]) -> bool:
                """Return `True` if `seg` has every feature value in `pattern`

                Args:
                    seg (Segment): segment to test
                    pattern (dict): mapping from feature names to values

                Returns:
                    bool: `True` if `seg` matches `pattern`
                """
                return all(seg.data.get(k, 0) == v for k, v in pattern.items())

            if all(matches_pattern(s, p) for s, p in zip(segs, pat)):
                return segs
            else:
                return None

    def match_pattern_seq(
        self, pat: list[dict[str, int]], const: list[str], normalize: bool = True
    ) -> bool:
        """Implements limited pattern matching. Matches just in case pattern is
        the same length (in segments) as the constituent and each of the
        segments in the pattern is a featural subset of the corresponding
        segment in the word.

        Args:
            pat (list): pattern consisting of a list of feature dicts, e.g.
                        [{'voi': 1}]
            const (list): a sequence of Unicode IPA strings consisting of zero
                          or more segments.
            normalize (bool): whether to pre-normalize the segments

        Returns:
            bool: `True` if `const` matches `pat`
        """
        segs = [self.fts(s, normalize) for s in const]
        if len(pat) != len(segs):
            return False
        else:

            def matches_pattern(seg: Segment, pattern: dict[str, int]) -> bool:
                """Return `True` if `seg` has every feature value in `pattern`

                Args:
                    seg (Segment): segment to test
                    pattern (dict): mapping from feature names to values

                Returns:
                    bool: `True` if `seg` matches `pattern`
                """
                return all(seg.data.get(k, 0) == v for k, v in pattern.items())

            return all(matches_pattern(s, p) for s, p in zip(segs, pat))

    def all_segs_matching_fts(self, ft_mask: dict[str, int]) -> list[str]:
        """Return segments matching a feature mask, a dict of features

        Args:
            ft_mask (dict): feature mask dict, e.g. {'voi': -1, 'cont': 1}.

        Returns:
            list: segments matching `ft_mask`, sorted in reverse order by length
        """
        matching_segs = [ipa for (ipa, fts) in self.segments if fts >= ft_mask]
        return sorted(matching_segs, key=lambda x: len(x), reverse=True)

    def compile_regex_from_str(self, pat: str) -> re.Pattern:
        """Given a string describing features masks for a sequence of segments,
        return a compiled regex matching the corresponding strings.

        Args:
            pat (str): feature masks, each enclosed in square brackets, in
            which the features are delimited by any standard delimiter.

        Returns:
           Pattern: regular expression pattern equivalent to `pat`
        """
        seg_res = []
        for mat in re.findall(r"\[[^]]+\]+", pat):
            ft_mask = parse_feature_string(mat, self.names)
            segs = self.all_segs_matching_fts(ft_mask)
            seg_res.append("({})".format("|".join(segs)))
        regexp = "".join(seg_res)
        return re.compile(regexp)

    def segment_to_vector(self, seg: str, normalize: bool = True) -> list[str]:
        """Given a Unicode IPA segment, return a list of feature specificiations
        in canonical order.

        Args:
            seg (str): IPA consonant or vowel
            normalize (bool): whether to pre-normalize the segment

        Returns:
            list: feature specifications ('+'/'-'/'0') in the order from
            `FeatureTable.names`
        """
        return self.fts(seg, normalize).strings()

    def standardize_tones(
        self, word: str, nonstandard_tones: list[str] = ["¹", "²", "³", "⁴", "⁵"]
    ) -> str:
        """Replace nonstandard tone markers with IPA tone letters

        Args:
            word (str): input word as Unicode IPA string
            nonstandard_tones (list): 5 nonstandard tone markers, mapped in
                                      order to ˩, ˨, ˧, ˦ and ˥

        Returns:
            str: `word` with each nonstandard tone marker replaced
        """
        standard_tones = ["˩", "˨", "˧", "˦", "˥"]
        tone_map = dict(zip(nonstandard_tones, standard_tones))
        standardized_word = "".join(tone_map.get(char, char) for char in word)
        return standardized_word

    def word_to_vector_list(
        self,
        word: str,
        numeric: bool = False,
        xsampa: bool = False,
        nonstandard_tones: list[str] | None = ["¹", "²", "³", "⁴", "⁵"],
        normalize: bool = True,
    ) -> list[list[str]] | list[list[int]]:
        """Return a list of feature vectors, given a Unicode IPA word.

        Args:
            word (str): string in IPA (or X-SAMPA, provided `xsampa` is True)
            numeric (bool): if True, return features as numeric values instead
                            of strings
            xsampa (bool): whether the word is in X-SAMPA instead of IPA
            normalize (bool): whether to pre-normalize the word (applies to IPA only)
            nonstandard_tones (list or None): list of 5 nonstandard tones to be conveted
                            to IPA tone markers.
                            The order and numbering of the tones can be changed to reflect data.
                            If None or empty, tones are not converted.
        Returns:
            list: a list of lists of '+'/'-'/'0' or 1/-1/0
        """
        if xsampa:
            word = self.xsampa.convert(word)
        if nonstandard_tones:
            word = self.standardize_tones(word, nonstandard_tones)
        segs = self.word_fts(word, normalize or xsampa)

        tensor: list[list[str]] | list[list[int]]
        if numeric:
            tensor = [x.numeric() for x in segs]
        else:
            tensor = [x.strings() for x in segs]
        return tensor

    def _compare_vectors(self, vector1: Sequence[int], vector2: Sequence[int]) -> int:
        """Compare two feature vectors digit by digit.

        Args:
            vector1 (list): First vector to compare.
            vector2 (list): Second vector to compare.

        Returns:
            int: -1 if vector1 < vector2, 1 if vector1 > vector2, 0 if they are equal.
        """
        for v1, v2 in zip(vector1, vector2):
            if v1 < v2:
                return -1
            elif v1 > v2:
                return 1
        return 0  # Vectors are equal

    def _binary_search(
        self,
        segment_list: list[tuple[str, Segment]],
        target: Sequence[int],
        fuzzy_search: bool = False,
    ) -> str | None:
        """Hash-based lookup to find the segment matching the target vector.

        Args:
            segment_list (list): List of segments (unused, kept for API compatibility).
            target (list): Target feature vector to search for.
            fuzzy_search (bool): whether to search for the closest vector match if an exact match is not found.
                If disabled and an exact match is not found, a None value is returned.

        Returns:
            str or None: The IPA segment matching the target vector, or None if not found.
        """
        # Convert target list to tuple for hashing
        target_tuple = tuple(target)
        target_hash = self._vector_to_hash(target_tuple)

        # Lookup in hash table
        if target_hash in self.vector_hash_table:
            return self.vector_hash_table[target_hash]

        # If fuzzy search is enabled and exact match not found, try to find closest match
        if fuzzy_search:
            # Fall back to finding the closest match by iterating through all segments
            best_match: str | None = None
            min_distance = float("inf")

            for ipa, segment in self.segments:
                # Calculate distance between target and this segment's feature vector
                vector_tuple = tuple(segment.data.get(name, 0) for name in self.names)
                distance = sum(abs(t - v) for t, v in zip(target, vector_tuple))

                if distance < min_distance:
                    min_distance = distance
                    best_match = ipa
                elif distance == min_distance and best_match is not None:
                    # If tied, prefer canonical phoneme or shorter segment
                    if (
                        ipa in self.canonical_phonemes
                        and best_match not in self.canonical_phonemes
                    ):
                        best_match = ipa
                    elif len(ipa) < len(best_match):
                        best_match = ipa

            return best_match

        return None

    def vector_list_to_word(
        self,
        tensor: Sequence[Sequence[int]],
        xsampa: bool = False,
        fuzzy_search: bool = False,
    ) -> str:
        """Return a Unicode IPA word, given a list of feature vectors.

        Args:
            tensor (list[list[int]]): a list of numeric feature vectors (lists
                of 1/-1/0), as returned by `word_to_vector_list(...,
                numeric=True)`
            xsampa (bool): whether to return the word in X-SAMPA instead of IPA
            fuzzy_search (bool): whether to search for the closest vector match if an exact match is not found.
                If disabled and an exact match is not found, a `ValueError` is raised.
        Returns:
            str: string in IPA (or X-SAMPA, provided `xsampa` is True)
        """

        word = ""
        for vector in tensor:
            match = self._binary_search(
                self.sorted_segments.segments, vector, fuzzy_search
            )
            if match:
                word += match
            else:
                raise ValueError(f"No matching segment found for vector: {vector}")
        if xsampa:
            word = self.xsampa.convert(word)

        return word
