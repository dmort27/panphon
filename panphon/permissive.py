# mypy: allow-redefinition
# (several functions rebind a parameter/local to a value of a different type)

import copy
import os.path
import sys
from collections.abc import Iterable, Iterator, Mapping
from importlib.resources import files
from typing import TYPE_CHECKING, NoReturn

import regex as re

import pandas as pd
import yaml

from . import _panphon, xsampa
from .feature_systems import (
    DEFAULT_SYSTEM,
    FeatureSystem,
    resolve_system,
    validate_feature_names,
)

if TYPE_CHECKING:
    if sys.version_info >= (3, 11):
        from importlib.resources.abc import Traversable
    else:
        from importlib.abc import Traversable


def flip(s: Iterable[tuple[str, str]]) -> list[tuple[str, str]]:
    """Swap the two elements of each pair in `s`.

    Args:
        s (Iterable[tuple[str, str]]): pairs such as (value, feature) tuples

    Returns:
        list[tuple[str, str]]: the pairs with their elements swapped
    """
    return [(b, a) for (a, b) in s]


def update_ft_set(
    seg: Iterable[tuple[str, str]], dia: Mapping[str, str]
) -> list[tuple[str, str]]:
    """Apply the feature changes of a diacritic to a segment.

    Args:
        seg (Iterable[tuple[str, str]]): (value, feature) tuples of the segment
        dia (Mapping[str, str]): mapping from feature names to the values the
                                 diacritic assigns to them

    Returns:
        list[tuple[str, str]]: (value, feature) tuples of the modified segment
    """
    seg = dict(flip(seg))
    seg.update(dia)
    return flip(set(seg.items()))


class PermissiveFeatureTable(_panphon.FeatureTable):
    """Encapsulate the segment <=> feature vector mapping implied by the files
    data/ipa_all.csv and diacritic_definitions.yml. Uses a more permissive
    algorithm for identifying base+diacritic combinations. To avoid a
    combinatorial explosion, it never generates all of the base-diacritic-
    modifier combinations, meaning it cannot easily make statements about the
    whole set of segments."""

    def __init__(
        self,
        system: str | FeatureSystem = DEFAULT_SYSTEM,
        feature_model: str = "strict",
        ipa_bases: str = os.path.join("data", "ipa_bases.csv"),
        dias: str = os.path.join("data", "diacritic_definitions.yml"),
        *,
        feature_set: str | None = None,
    ) -> None:
        """Construct a PermissiveFeatureTable object

        Args:
            system (str | FeatureSystem): feature system; only 'panphon' is
                supported because bases and diacritics are defined in terms of
                PanPhon's features
            feature_model (str): feature parsing model (for API compatibility)
            ipa_bases (str): path from panphon root to CSV file definining
                             features of bases (unmodified consonants and
                             vowels)
            dias (str): path from panphon root to YAML file containing rules
                        for diacritics and modifiers
            feature_set (str | None): deprecated alias for `system`
        """
        self.system = resolve_system(system, feature_set)
        if self.system.name != DEFAULT_SYSTEM:
            raise ValueError(
                "PermissiveFeatureTable supports only the "
                f"'{DEFAULT_SYSTEM}' feature system, not '{self.system.name}'."
            )
        dias = files("panphon") / dias
        self.bases, self.names = self._read_ipa_bases(ipa_bases)
        self.prefix_dias, self.postfix_dias = self._read_dias(dias)
        self.pre_regex, self.post_regex, self.seg_regex = \
            self._compile_seg_regexes(
                self.bases, self.prefix_dias, self.postfix_dias
            )
        self.xsampa = xsampa.XSampa()
        self.weights = self.system.read_weights(self.names)

    def _read_ipa_bases(
        self, fn: str
    ) -> tuple[dict[str, set[tuple[str, str]]], list[str]]:
        # Open file from package
        path = files("panphon") / fn
        with path.open(encoding='utf-8') as f:
            df = pd.read_csv(f)

        # Compute the
        names = list(df.columns[1:])  # feature names
        bases = {
            row["ipa"]: set(zip(row[1:], names))
            for _, row in df.iterrows()
        }

        return bases, names

    def _read_dias(
        self, dias: "Traversable"
    ) -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]]]:
        prefix: dict[str, dict[str, str]] = {}
        postfix: dict[str, dict[str, str]] = {}
        with dias.open('r', encoding='utf-8') as f:
            defs = yaml.load(f.read(), Loader=yaml.FullLoader)
            for dia in defs['diacritics']:
                validate_feature_names(
                    dia['content'], self.names, f"Diacritic '{dia['name']}'"
                )
                if dia['position'] == 'pre':
                    prefix[dia['marker']] = dia['content']
                else:
                    postfix[dia['marker']] = dia['content']
        return prefix, postfix

    def _compile_seg_regexes(
        self,
        bases: Mapping[str, set[tuple[str, str]]],
        prefix: Mapping[str, Mapping[str, str]],
        postfix: Mapping[str, Mapping[str, str]],
    ) -> tuple[re.Pattern, re.Pattern, re.Pattern]:
        pre_jnd = '|'.join(prefix.keys())
        post_jnd = '|'.join(postfix.keys())
        bases_jnd = '|'.join(bases.keys())
        pre_re = '({})'.format(pre_jnd)
        post_re = '({})'.format(post_jnd)
        seg_re = '(?P<all>(?P<pre>({})*)(?P<base>{})(?P<post>({})*))'.format(
            pre_jnd, bases_jnd, post_jnd
        )
        return re.compile(pre_re), re.compile(post_re), re.compile(seg_re)

    def _build_seg_regex(self) -> re.Pattern:
        return self.seg_regex

    # Returns a set (or None), unlike FeatureTable.fts, which returns a list.
    def fts(  # type: ignore[override]
        self, segment: str
    ) -> set[tuple[str, str]] | None:
        """Return features corresponding to segment as set of (value,
        feature) tuples

        Args:
            segment (str): segment for which features are to be returned as
                               Unicode string

        Returns:
            set[tuple[str, str]] | None: None if `segment` cannot be parsed;
                  otherwise, a set of the features of `segment` as (value,
                  feature) pairs
        """
        match = self.seg_regex.match(segment)
        if match:
            pre, base, post = \
                match.group('pre'), \
                match.group('base'), \
                match.group('post')
            seg = copy.deepcopy(self.bases[base])
            for m in reversed(pre):
                seg = update_ft_set(seg, self.prefix_dias[m])
            for m in post:
                seg = update_ft_set(seg, self.postfix_dias[m])
            return set(seg)
        else:
            return None

    # Unlike FeatureTable.fts_match, `segment` may not be None.
    def fts_match(  # type: ignore[override]
        self, fts_mask: Iterable[tuple[str, str]], segment: str
    ) -> bool | None:
        """Evaluates whether a set of features 'match' a segment (are a subset
        of that segment's features)

        Args:
            fts_mask (Iterable[tuple[str, str]]): (value, feature) tuples
            segment (str): IPA string corresponding to segment (consonant or
                           vowel)

        Returns:
            bool | None: None if `segment` cannot be parsed; True if the feature
                values of `fts_mask` are a subset of those for `segment`
        """
        fts_seg = self.fts(segment)
        if fts_seg:
            fts_mask = set(fts_mask)
            return fts_mask <= fts_seg
        else:
            return None

    # Unlike FeatureTable.longest_one_seg_prefix, takes no `normalize` flag.
    def longest_one_seg_prefix(self, word: str) -> str:  # type: ignore[override]
        """Return longest IPA Unicode prefix of `word`

        Args:
            word (str): word as IPA string

        Returns:
            str: longest single-segment prefix of `word`
        """
        match = self.seg_regex.match(word)
        if match:
            return match.group(0)
        else:
            return ''

    def seg_known(self, segment: str) -> bool:
        """Return True if the segment is valid

        Args:
            segment (str): a string which may or may not be a valid segment

        Returns:
            bool: True if segment can be parsed given the database of bases and
                  diacritics
        """
        if self.seg_regex.match(segment):
            return True
        else:
            return False

    def filter_segs(self, segs: list[str]) -> list[str]:
        """Given list of strings, return only those which are valid segments.

        Args:
            segs (list): list of str values

        Returns:
            list: values in `segs` that are valid segments (according to the
                  definitions of bases and diacritics/modifiers known to the
                  object
        """
        def whole_seg(seg: str) -> bool:
            """Return True if all of `seg` parses as a single segment.

            Args:
                seg (str): candidate segment

            Returns:
                bool: True if `seg` is exactly one valid segment
            """
            m = self.seg_regex.match(seg)
            if m and m.group(0) == seg:
                return True
            else:
                return False
        return list(filter(whole_seg, segs))

    def segment_word_segments(
        self, word: str
    ) -> Iterator[tuple[str, str, str]]:
        """Split each segment of `word` into prefix, base, and postfix.

        Args:
            word (str): word as IPA string

        Returns:
            Iterator[tuple[str, str, str]]: one (prefixed diacritics, base,
                postfixed diacritics) tuple per segment found in `word`
        """
        def n2s(s: str | None) -> str:
            """Return `s`, or the empty string if `s` is None.

            Args:
                s (str | None): string or None

            Returns:
                str: `s`, or '' if `s` is None
            """
            if s is None:
                return ''
            else:
                return s
        return ((n2s(m.group('pre')),
                 n2s(m.group('base')),
                 n2s(m.group('post')))
                for m in self.seg_regex.finditer(word))

    @property
    def all_segs_matching_fts(self) -> NoReturn:
        """Not supported by PermissiveFeatureTable.

        Its segment inventory is open-ended (bases combined with any
        diacritics), so it cannot be enumerated.

        Raises:
            AttributeError: always
        """
        raise AttributeError(
            "'PermissiveFeatureTable' object has no attribute " +
            "'all_segs_matching_fts'"
        )
