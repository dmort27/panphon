import os.path
from collections.abc import Callable, Sequence
from functools import cached_property, partial, wraps
from importlib.resources import files
from typing import Any, TypeVar, cast

import editdistance
import numpy as np
import yaml

from . import _panphon, featuretable, permissive, xsampa
from .feature_systems import (
    DEFAULT_SYSTEM,
    FeatureSystem,
    resolve_system,
    validate_feature_names,
)
from .segment import parse_feature_string

F = TypeVar('F', bound=Callable[..., Any])
T = TypeVar('T')


def _unit_cost(_: object) -> int:
    return 1


def _quarter_cost(_: object) -> float:
    return 0.25


def zerodiviszero(f: F) -> F:
    """Decorate a distance method so that it returns 0 instead of dividing by zero.

    Args:
        f (Callable): method that may raise ZeroDivisionError (e.g. when
            normalizing by the length of two empty strings)

    Returns:
        Callable: wrapped method
    """
    @wraps(f)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return f(*args, **kwargs)
        except ZeroDivisionError:
            return 0
    return cast(F, wrapper)


def xsampaopt(f: F) -> F:
    """Decorate a `Distance` method so that it accepts X-SAMPA input.

    The wrapped method takes `(source, target, xsampa=False)`; if `xsampa` is
    true (passed positionally or by keyword), `source` and `target` are
    converted from X-SAMPA to IPA before the method is called.

    Args:
        f (Callable): method taking `(self, source, target)`

    Returns:
        Callable: wrapped method
    """
    @wraps(f)
    def wrapper(self: "Distance", source: str, target: str, xsampa: bool = False) -> Any:
        if xsampa:
            source, target = self.xs.convert(source), self.xs.convert(target)
        return f(self, source, target)
    return cast(F, wrapper)


def ftstr2dict(ftstr: str) -> dict[str, int]:
    """Parse a feature string such as '[+son -syl]'; see `parse_feature_string`.

    Args:
        ftstr (str): feature specification string

    Returns:
        dict[str, int]: mapping from feature names to -1, 0, or 1
    """
    return parse_feature_string(ftstr)


class Distance(object):
    """Measures of phonological distance."""

    def __init__(
        self,
        system: str | FeatureSystem = DEFAULT_SYSTEM,
        feature_model: str = 'segment',
        *,
        feature_set: str | None = None,
    ) -> None:
        """Construct a Distance object.

        Parameters
        ----------
        system : str or FeatureSystem, optional
            Feature system to be used by the Distance object: 'panphon' (the
            default) or 'phoible'. Feature vectors, and hence the weights used
            by weighted distances, depend on the system.
        feature_model : str, optional
            Feature parsing model to be used by the Distance object.
            Options are 'strict', 'permissive', or 'segment'. Default is 'segment'.
        feature_set : str, optional
            Deprecated alias for `system`.
        """
        fm: dict[str, type[featuretable.FeatureTable] | type[_panphon.FeatureTable]] = {
            'strict': _panphon.FeatureTable,
            'permissive': permissive.PermissiveFeatureTable,
            'segment': featuretable.FeatureTable,
        }
        self.fm = fm[feature_model](system=resolve_system(system, feature_set))
        self.xs = xsampa.XSampa()

    @cached_property
    def dolgo_prime(self) -> list[tuple[dict[str, int], str]]:
        """Dolgopolsky prime classes as (feature_mask, label) tuples.

        Raises
        ------
        ValueError
            If the classes use features absent from the feature system.
        """
        return self._dolgopolsky_prime()

    @cached_property
    def _segmenter(self) -> featuretable.FeatureTable:
        """FeatureTable (of the same feature system) used to split words into segments."""
        if isinstance(self.fm, featuretable.FeatureTable):
            return self.fm
        return featuretable.FeatureTable(system=self.fm.system)

    def _dolgopolsky_prime(
        self, filename: str = os.path.join('data', 'dolgopolsky_prime.yml')
    ) -> list[tuple[dict[str, int], str]]:
        """Read Dolgopolsky classes and construct function cascade.

        Parameters
        ----------
        filename : str, optional
            Path to YAML file (from panphon root) containing Dolgopolsky classes.
            Default is 'data/dolgopolsky_prime.yml'.

        Returns
        -------
        List[Tuple[Dict[str, int], str]]
            List of (feature_mask, label) tuples for Dolgopolsky classification.
        """
        with files('panphon').joinpath(filename).open('r', encoding='utf-8') as f:
            rules = []
            dolgo_prime = yaml.load(f.read(), Loader=yaml.FullLoader)
            for rule in dolgo_prime:
                rules.append((ftstr2dict(rule['def']), rule['label']))
        validate_feature_names(
            (ft for (mask, _) in rules for ft in mask),
            self.fm.names,
            f"Dolgopolsky prime classes ({filename}), with the "
            f"'{self.fm.system.name}' feature system,",
        )
        return rules

    def map_to_dolgo_prime(self, s: str) -> str:
        """Map string to Dolgopolsky prime classes.

        Parameters
        ----------
        s : str
            IPA word.

        Returns
        -------
        str
            Word with all segments collapsed to Dolgopolsky prime classes.
        """
        segs = []
        for seg in self._segmenter.seg_regex.finditer(s):
            fts = self._segmenter.fts(seg.group(0))
            for mask, label in self.dolgo_prime:
                if fts >= mask:
                    segs.append(label)
                    break
        return ''.join(segs)

    def levenshtein_distance(self, source: str, target: str) -> int:
        """Compute Levenshtein distance using NumPy arrays.

        Slow implementation of Levenshtein distance using NumPy arrays.

        Parameters
        ----------
        source : str
            Source word.
        target : str
            Target word.

        Returns
        -------
        int
            Minimum number of Levenshtein edits required to get from
            `source` to `target`.
        """
        if len(source) < len(target):
            return self.levenshtein_distance(target, source)
        # So now we have len(source) >= len(target).
        if len(target) == 0:
            return len(source)
        # We call tuple() to force strings to be used as sequences
        # ('c', 'a', 't', 's') - numpy uses them as values by default.
        src = np.array(tuple(source))
        tgt = np.array(tuple(target))
        # We use a dynamic programming algorithm, but with the
        # added optimization that we only need the last two rows
        # of the matrix.
        previous_row = np.arange(tgt.size + 1)
        for s in src:
            # Insertion (target grows longer than source):
            current_row = previous_row + 1
            # Substitution or matching:
            # Target and source items are aligned, and either
            # are different (cost of 1), or are the same (cost of 0).
            current_row[1:] = np.minimum(current_row[1:], np.add(previous_row[:-1], tgt != s))
            # Deletion (target grows shorter than source):
            current_row[1:] = np.minimum(current_row[1:], current_row[0:-1] + 1)
            previous_row = current_row
        return int(previous_row[-1])

    def fast_levenshtein_distance(self, source: str, target: str) -> int:
        """Compute Levenshtein distance using fast implementation.

        Wrapper for the distance function in the editdistance module.

        Parameters
        ----------
        source : str
            Source word.
        target : str
            Target word.

        Returns
        -------
        int
            Minimum number of Levenshtein edits required to get from
            `source` to `target`.
        """
        return int(editdistance.eval(source, target))

    @zerodiviszero
    def fast_levenshtein_distance_div_maxlen(self, source: str, target: str) -> float:
        """Compute normalized Levenshtein distance.

        Levenshtein distance divided by maximum length of the two words.

        Parameters
        ----------
        source : str
            Source word.
        target : str
            Target word.

        Returns
        -------
        float
            Minimum number of Levenshtein edits required to get from
            `source` to `target` divided by the length of the longest
            of these arguments.
        """
        maxlen = max(len(source), len(target))
        return int(editdistance.eval(source, target)) / maxlen

    def dolgo_prime_distance(self, source: str, target: str) -> int:
        """Compute Levenshtein distance using Dolgopolsky prime classes.

        `source` and `target` are converted to Dolgopolsky prime equivalence 
        classes (each segment is mapped to the appropriate class) and then the
        Levenshtein distance between the resulting representations is computed.

        Parameters
        ----------
        source : str
            Source word.
        target : str
            Target word.

        Returns
        -------
        int
            Minimum number of Levenshtein edits required to get from
            Dolgopolsky prime versions of `source` to `target`.
        """
        source = self.map_to_dolgo_prime(source)
        target = self.map_to_dolgo_prime(target)
        return self.fast_levenshtein_distance(source, target)

    @zerodiviszero
    @xsampaopt
    def dolgo_prime_distance_div_maxlen(self, source: str, target: str, xsampa: bool = False) -> float:
        """Levenshtein distance using D' classes, normalized by max length

        `source` and `target` are converted to dolgopolsky' equivalence classes
        (each segment is mapped to the appropriate class) and then the
        Levenshtein distance between the resulting representations is
        computed. The result is divided by the length of the longest argument
        (`source` or `target`) after mapping to D' classes.

        Args:
            source (str): source word
            target (str): target word
            xsampa (bool): source and target are X-SAMPA

        Returns:
            int: minimum number of Levenshtein edits required to get from
                 dolgopolsky' versions of `source` to `target`
        """
        source = self.map_to_dolgo_prime(source)
        target = self.map_to_dolgo_prime(target)
        maxlen = max(len(source), len(target))
        return self.fast_levenshtein_distance(source, target) / maxlen

    def min_edit_distance(
        self,
        del_cost: Callable[[T], float],
        ins_cost: Callable[[T], float],
        sub_cost: Callable[[T, T], float],
        start: Sequence[T],
        source: Sequence[T],
        target: Sequence[T],
    ) -> float:
        """Return the minimum edit distance with parameterized edit costs.

        Deletion and insertion costs are computed once per element, and only
        two rows of the dynamic-programming table are kept in memory.

        Args:
            del_cost (Callable[[T], float]): cost function for deletion
            ins_cost (Callable[[T], float]): cost function for insertion
            sub_cost (Callable[[T, T], float]): cost function for substitution
            start (Sequence[T]): unused; retained for backward compatibility
            source (Sequence[T]): source string/sequence of feature vectors
            target (Sequence[T]): target string/sequence of feature vectors

        Returns:
            float: minimum edit distance from source to target, with edit costs
                   as defined (an int if all costs are ints)
        """
        del_costs = [del_cost(s) for s in source]
        ins_costs = [ins_cost(t) for t in target]
        previous: list[float] = [0]
        for cost in ins_costs:
            previous.append(previous[-1] + cost)
        for s, del_s in zip(source, del_costs):
            current = [previous[0] + del_s]
            for j, t in enumerate(target):
                current.append(min(
                    previous[j + 1] + del_s,
                    previous[j] + sub_cost(s, t),
                    current[j] + ins_costs[j],
                ))
            previous = current
        return previous[-1]

    def _vector_edit_distance(
        self,
        source: str,
        target: str,
        del_cost: Callable[[list[int]], float],
        ins_cost: Callable[[list[int]], float],
        sub_cost: Callable[[list[int], list[int]], float],
        div_maxlen: bool = False,
    ) -> float:
        """Edit distance between the numeric feature vectors of two IPA strings.

        Args:
            source (str): source string
            target (str): target string
            del_cost (Callable[[list[int]], float]): deletion cost of a vector
            ins_cost (Callable[[list[int]], float]): insertion cost of a vector
            sub_cost (Callable[[list[int], list[int]], float]): substitution
                cost of a pair of vectors
            div_maxlen (bool): divide the distance by the number of segments
                in the longer of `source` and `target`

        Returns:
            float: the (optionally normalized) edit distance

        Raises:
            ZeroDivisionError: if `div_maxlen` is true and both strings
                contain no segments
        """
        src = cast(list[list[int]], self.fm.word_to_vector_list(source, numeric=True))
        tgt = cast(list[list[int]], self.fm.word_to_vector_list(target, numeric=True))
        dist = self.min_edit_distance(del_cost, ins_cost, sub_cost, [], src, tgt)
        if div_maxlen:
            return dist / max(len(src), len(tgt))
        return dist

    def feature_difference(self, ft1: int, ft2: int) -> float:
        """Given two feature values, return the difference divided by 2 *deprecated*

        Args:
            ft1 (int): feature value in {1, 0, -1}
            ft2 (int): feature value in {1, 0, -1}

        Returns:
            float: half the absolute value of the difference between ft1 and ft2
        """
        return abs(ft1 - ft2) / 2

    def unweighted_deletion_cost(self, v1: list[int], gl_wt: float = 1.0) -> float:
        """Return cost of deleting segment corresponding to feature vector

        Features are not weighted; features specified as '0' add 0.5 to the raw
        deletion cost; other features add 1 to the raw deletion cost; the cost
        is normalized by the number of features

        Args:
            v1 (list): vector of feature values
            gl_wt (float): global weighting factor

        Returns:
            float: sum of feature costs divided by the number of features and
                   multiplied by a global weighting factor
        """
        assert isinstance(v1, list)
        return self.unweighted_insertion_cost(v1, gl_wt)

    def unweighted_substitution_cost(self, v1: Sequence[int], v2: Sequence[int]) -> float:
        """Given two feature vectors, return the difference

        Args:
            v1 (list): vector of feature values
            v2 (list): vector of feature values

        Returns:
            float: sum of the differences between the features in `v1` and `v2`,
                   divided by the number of features
        """
        return sum([abs(ft1 - ft2) / 2 for (ft1, ft2) in zip(v1, v2)]) / len(v1)

    def unweighted_insertion_cost(self, v1: Sequence[int], gl_wt: float = 1.0) -> float:
        """Return cost of inserting segment corresponding to feature vector

        Features are not weighted; features with the value '0' add 0.5 to the
        raw cost; other features add 1.0 to the raw cost; the raw cost is then
        normalized by the number of features

        Args:
            v1 (list): vector of feature values
            gl_wt (float): global weighting factor

        Returns:
            float: sum of the costs of inserting each of the features in `v1`
                   divided by the number of features in the vector and
                   multiplied by a global weighting factor
        """
        return sum(map(lambda x: 0.5 if x == 0 else 1, v1)) / len(v1) * gl_wt

    @xsampaopt
    def feature_edit_distance(self, source: str, target: str, xsampa: bool = False) -> float:
        """String edit distance with equally-weighed features.

        All articulatory features are given equal weight. The distance between
        an unspecified value and a specified value is smaller than the distance
        between two features with oppoiste values.

        Args:
            source (str): source string
            target (str): target string
            xsampa (bool): source and target are X-SAMPA

        Returns:
            float: feature edit distance with equally-weighed features an insdel
                   costs set so insdel operations cost as much, roughly, as
                   substituting a whole segment
        """
        return self._vector_edit_distance(
            source, target, self.unweighted_deletion_cost, self.unweighted_insertion_cost, self.unweighted_substitution_cost
        )

    @xsampaopt
    def jt_feature_edit_distance(self, source: str, target: str, xsampa: bool = False) -> float:
        """String edit distance with equally-weighed features.

        All articulatory features are given equal weight. The distance between
        an unspecified value and a specified value is smaller than the distance
        between two features with oppoiste values. Insdel costs are cheap.

        Args:
            source (str): source string
            target (str): target string
            xsampa (bool): source and target are X-SAMPA

        Returns:
            float: feature edit distance with equally-weighed features and insdel
                   costs set so insdel operations cost 1/4 as much, roughly, as
                   substituting a whole segment
        """
        return self._vector_edit_distance(
            source, target, partial(self.unweighted_deletion_cost, gl_wt=0.25), partial(self.unweighted_insertion_cost, gl_wt=0.25), self.unweighted_substitution_cost
        )

    @zerodiviszero
    @xsampaopt
    def feature_edit_distance_div_maxlen(self, source: str, target: str, xsampa: bool = False) -> float:
        """Like `Distance.feature_edit_distance` but normalized by maxlen

        Args:
            source (str): source string
            target (str): target string
            xsampa (bool): source and target are X-SAMPA

        Returns:
            float: feature edit distance with equally-weighed features and insdel
                   costs set so insdel operations cost as much, roughly, as
                   substituting a whole segment

                   Raw result is divided by the length of the longest argument
        """
        return self._vector_edit_distance(
            source, target, self.unweighted_deletion_cost, self.unweighted_insertion_cost, self.unweighted_substitution_cost, div_maxlen=True
        )

    @zerodiviszero
    @xsampaopt
    def jt_feature_edit_distance_div_maxlen(self, source: str, target: str, xsampa: bool = False) -> float:
        """Like `Distance.feature_edit_distance` but normalized by maxlen

        Args:
            source (str): source string
            target (str): target string
            xsampa (bool): source and target are X-SAMPA

        Returns:
            float: feature edit distance with equally-weighed features and insdel
                   costs set so insdel operations cost 1/4 as much, roughly, as
                   substituting a whole segment

                   Raw result is divided by the length of the longest argument
        """
        return self._vector_edit_distance(
            source, target, partial(self.unweighted_deletion_cost, gl_wt=0.25), partial(self.unweighted_insertion_cost, gl_wt=0.25), self.unweighted_substitution_cost, div_maxlen=True
        )

    def phoneme_error_rate(self, hyp: Sequence[str], ref: Sequence[str]) -> float:
        """Phoneme error rate over lists of hypothesized and reference strings.
        Calculates edit distance in terms of phonemes, instead of Unicode characters
        Normalizes by the total number of phones in the reference

        Args:
            hyp (list[str]): hypothesized strings
            ref (list[str]): reference strings

        Returns:
            float: phoneme error rate (PER)
        """
        if hyp and ref:
            errors = [
                self.min_edit_distance(
                    _unit_cost,
                    _unit_cost,
                    lambda x, y: 0 if x == y else 1,
                    [[]],
                    self._segmenter.ipa_segs(h),
                    self._segmenter.ipa_segs(r),
                )
                for (h, r) in zip(hyp, ref)
            ]
            total_phones = sum(len(self._segmenter.ipa_segs(r)) for r in ref)
            return sum(errors) / total_phones
        else:
            return 0.0

    def feature_error_rate(
        self, hyp: Sequence[str], ref: Sequence[str], xsampa: bool = False
    ) -> float:
        """Feature error rate over lists of hypothesized and reference strings.
        
        Args:
            hyp (list[str]): hypothesized strings
            ref (list[str]): reference strings
            xsampa (bool): `hyp` and `ref` are X-SAMPA

        Returns:
            float: feature error rate (FER)

        """
        if hyp and ref:
            if xsampa:
                hyp = [self.xs.convert(h) for h in hyp]
                ref = [self.xs.convert(r) for r in ref]
            errors = sum(self.feature_edit_distance(h, r) for (h, r) in zip(hyp, ref))
            total_phones = sum(len(self._segmenter.ipa_segs(r)) for r in ref)
            return errors / total_phones
        else:
            return 0.0

    def hamming_substitution_cost(self, v1: Sequence[object], v2: Sequence[object]) -> float:
        """Substitution cost for feature vectors computed as Hamming distance.

        Substitution cost for feature vectors computed as Hamming distance and
        normalized by dividing this result by the length of the vectors.

        Args:
            v1 (list): feature vector
            v2 (list): feature vector

        Returns:
            float: Hamming distance between `v1` and `v2` divided by the length
                   of `v1` and `v2`
        """
        diffs = [ft1 != ft2 for (ft1, ft2) in zip(v1, v2)]
        return sum(diffs) / len(diffs)  # Booleans are cohersed to integers.

    @xsampaopt
    def hamming_feature_edit_distance(self, source: str, target: str, xsampa: bool = False) -> float:
        """String edit distance with equally-weighed features.

        All articulatory features are given equal weight. The distance between an
        unspecified value and a specified value is smaller than the distance between
        two features with oppoiste values.

        The insertion and deletion cost is always one, somewhat favoring
        substitution.

        This function has no normalization but should obey the triangle
        inequality and thus provide a true distance metric.

        Args:
            source (str): source string
            target (str): target string
            xsampa (bool): source and target are X-SAMPA

        Returns:
            float: Hamming feature edit distance between `source` and `target`
                   with high insdel costs
        """
        return self._vector_edit_distance(
            source, target, _unit_cost, _unit_cost, self.hamming_substitution_cost
        )

    @xsampaopt
    def jt_hamming_feature_edit_distance(self, source: str, target: str, xsampa: bool = False) -> float:
        """String edit distance with equally-weighed features.

        All articulatory features are given equal weight. The distance between an
        unspecified value and a specified value is smaller than the distance between
        two features with oppoiste values.

        The insertion and deletion cost is always one, somewhat favoring
        substitution.

        This function has no normalization but should obey the triangle
        inequality and thus provide a true distance metric.

        Args:
            source (str): source string
            target (str): target string
            xsampa (bool): source and target are X-SAMPA

        Returns:
            float: Hamming feature edit distance between `source` and `target`
                   with low insdel costs (1/4 cost of total substitution)
        """
        return self._vector_edit_distance(
            source, target, _quarter_cost, _quarter_cost, self.hamming_substitution_cost
        )

    @zerodiviszero
    @xsampaopt
    def hamming_feature_edit_distance_div_maxlen(self, source: str, target: str, xsampa: bool = False) -> float:
        """Hamming feature edit distance divded by maxlen

        The same as `Distance.hamming_feature_edit_distance` except that the
        resulting value is divided by the length of the longest argument. It
        therefore does not obey the triangle inequality and is not a proper
        metric.

        Args:
            source (str): source string
            target (str): target string
            xsampa (bool): source and target are X-SAMPA

        Returns:
            float: Hamming feature edit distance between `source` and `target`
                   with high insdel costs, normalized by length of longest
                   argument
        """
        return self._vector_edit_distance(
            source, target, _unit_cost, _unit_cost, self.hamming_substitution_cost, div_maxlen=True
        )

    @zerodiviszero
    @xsampaopt
    def jt_hamming_feature_edit_distance_div_maxlen(self, source: str, target: str, xsampa: bool = False) -> float:
        """Hamming feature edit distance divded by maxlen

        The same as `Distance.hamming_feature_edit_distance` except that the
        resulting value is divided by the length of the longest argument. It
        therefore does not obey the triangle inequality and is not a proper
        metric.

        Args:
            source (str): source string
            target (str): target string
            xsampa (bool): source and target are X-SAMPA

        Returns:
            float: Hamming feature edit distance between `source` and `target`
                   with low insdel costs, normalized by length of longest
                   argument
        """
        return self._vector_edit_distance(
            source, target, _quarter_cost, _quarter_cost, self.hamming_substitution_cost, div_maxlen=True
        )

    def weighted_feature_difference(self, w: float, ft1: int, ft2: int) -> float:
        """Return the weighted difference between two features *deprecated*

        Args:
            w (Number): weight
            ft1 (str): feature value
            ft2 (str): feature value

        Returns:
            float: difference between two features multiplied by weight; raw
                   differences are:
                        '+' - '-' = 1.0
                        '-' - '+' = 1.0
                        '+' - '0' = 0.5
                        '-' - '0' = 0.5
                        '0' - '+' = 0.5
                        '0' - '-' = 0.5
                   Raw differences are multipled by weight `w`
        """
        return self.feature_difference(ft1, ft2) * w

    def weighted_substitution_cost(
        self, v1: Sequence[int], v2: Sequence[int], gl_wt: float = 1.0
    ) -> float:
        """Given two feature vectors, return the difference

        Args:
            v1 (list): feature vector
            v2 (list): feature vector
            gl_wt (float): global weighting factor

        Returns:
            float: sum of weighted feature difference for each feature pair in
                   zip(v1, v2)
        """
        return sum([abs(ft1 - ft2) * w
                    for (w, ft1, ft2)
                    in zip(self.fm.weights, v1, v2)]) * gl_wt

    def weighted_insertion_cost(self, v1: list[int], gl_wt: float = 1.0) -> float:
        """Return cost of inserting segment corresponding to feature vector

        Args:
            v1 (list): feature vector
            gl_wt (float): global weights

        Returns:
           float: sum of weights multiplied by global weight (`gl_wt`)
        """
        assert isinstance(v1, list)
        return sum(self.fm.weights) * gl_wt

    def weighted_deletion_cost(self, v1: list[int], gl_wt: float = 1.0) -> float:
        """Return cost of deleting segment corresponding to feature vector

        Args:
            v1 (list): feature vector
            gl_wt (float): global weights

        Returns:
           float: sum of weights multiplied by global weight (`gl_wt`)"""
        return self.weighted_insertion_cost(v1, gl_wt)

    @xsampaopt
    def weighted_feature_edit_distance(self, source: str, target: str, xsampa: bool = False) -> float:
        """String edit distance with weighted features

        The cost of changine an articulatory feature is weighted according to
        the class of the feature and the subjective probability of the
        feature changing in phonological alternation and loanword contexts.
        These weights are stored in `Distance.weights`.

        Args:
            source (str): source string
            target (uniocde): target string
            xsampa (bool): source and target are X-SAMPA

        Returns:
            float: feature weighted string edit distance between `source` and
                   `target`
        """
        return self._vector_edit_distance(
            source, target, self.weighted_deletion_cost, self.weighted_insertion_cost, self.weighted_substitution_cost
        )

    @xsampaopt
    def jt_weighted_feature_edit_distance(self, source: str, target: str, xsampa: bool = False) -> float:
        """String edit distance with weighted features

        The cost of changine an articulatory feature is weighted according to
        the class of the feature and the subjective probability of the
        feature changing in phonological alternation and loanword contexts.
        These weights are stored in `Distance.weights`.

        Args:
            source (str): source string
            target (uniocde): target string
            xsampa (bool): source and target are X-SAMPA

        Returns:
            float: feature weighted string edit distance between `source` and
                   `target`
        """
        return self._vector_edit_distance(
            source, target, partial(self.weighted_deletion_cost, gl_wt=0.25), partial(self.weighted_insertion_cost, gl_wt=0.25), self.weighted_substitution_cost
        )

    @zerodiviszero
    @xsampaopt
    def weighted_feature_edit_distance_div_maxlen(self, source: str, target: str, xsampa: bool = False) -> float:
        """String edit distance with weighted features, divided by maxlen

        The cost of changine an articulatory feature is weighted according to
        the class of the feature and the subjective probability of the
        feature changing in phonological alternation and loanword contexts.
        These weights are stored in `Distance.weights`.

        Args:
            source (str): source string
            target (uniocde): target string
            xsampa (bool): source and target are X-SAMPA

        Returns:
            float: feature weighted string edit distance between `source` and
                   `target` divided by the length of the longest of these
                   arguments
        """
        return self._vector_edit_distance(
            source, target, self.weighted_deletion_cost, self.weighted_insertion_cost, self.weighted_substitution_cost, div_maxlen=True
        )

    @zerodiviszero
    @xsampaopt
    def jt_weighted_feature_edit_distance_div_maxlen(self, source: str, target: str, xsampa: bool = False) -> float:
        """String edit distance with weighted features, cheap insdel, divided by maxlen

        The cost of changine an articulatory feature is weighted according to
        the class of the feature and the subjective probability of the
        feature changing in phonological alternation and loanword contexts.
        These weights are stored in `Distance.weights`.

        This is like `Distance.weighted_feature_edit_distance_div_maxlen` except
        with low insdel costs (1/4 the cost of a complete substitution).

        Args:
            source (str): source string
            target (uniocde): target string
            xsampa (bool): source and target are X-SAMPA

        Returns:
            float: feature weighted string edit distance between `source` and
                   `target` divided by the length of the longest of these
                   arguments
        """
        return self._vector_edit_distance(
            source, target, partial(self.weighted_deletion_cost, gl_wt=0.25), partial(self.weighted_insertion_cost, gl_wt=0.25), self.weighted_substitution_cost, div_maxlen=True
        )

    def partial_hamming_substitution_cost(self, v1: Sequence[int], v2: Sequence[int]) -> float:
        """Substitution cost for feature vectors computed in a manner sensitive to specification.

        Substitution cost for feature vectors computed so that
        specified-to-specified costs 1/|V| and specified-to-unspecified costs
        1/2*|V|.

        Args: v1 (list): feature vector v2 (list): feature vector

        Returns: float: Special edit distance where substitutions are less
        expensive of one of the features is not specified
        """
        def subcost(ft1: int, ft2: int) -> float:
            if ft1 == ft2:
                return 0
            elif ft1 == 0 or ft2 == 0:
                return 0.5
            else:
                return 1
        diffs = [subcost(ft1, ft2) for (ft1, ft2) in zip(v1, v2)]
        return sum(diffs) / len(diffs)

    @xsampaopt
    def partial_hamming_feature_edit_distance(self, source: str, target: str, xsampa: bool = False) -> float:
        """String edit distance with insdel cost = 1 and sub costs of 1/|V| or 1/(2|V|) depending on specification.

        This method implements a distance metric which is neither identical to
        hamming distance nor to feature edit distance.

        The insertion/deletion cost for segment is always 1. The cost of
        substituting a specified feature for a specified feature is 1/|V| where
        |V| is the number of dimensions in a feature vector. The cost of
        substituting a feature specification for an unspecified feature is
        1/2*|V|.

        This function has no normalization and should obey the triangle
        inequality and thus provide a true distance metric.

        Args: source (str): source string target (str): target string
            xsampa (bool): source and target are X-SAMPA

        Returns: float: Partial hamming feature edit distance between `source`
            and `target`
        """
        return self._vector_edit_distance(
            source, target, _unit_cost, _unit_cost, self.partial_hamming_substitution_cost
        )

    @zerodiviszero
    @xsampaopt
    def partial_hamming_feature_edit_distance_div_maxlen(self, source: str, target: str, xsampa: bool = False) -> float:
        """String edit distance with insdel cost = 1 and sub costs of 1/|V| or 1/(2|V|) depending on specification.

        This method implements a distance metric which is neither identical to
        hamming distance nor to feature edit distance and normalizes it by the
        longest input.

        The insertion/deletion cost for segment is always 1. The cost of
        substituting a specified feature for a specified feature is 1/|V| where
        |V| is the number of dimensions in a feature vector. The cost of
        substituting a feature specification for an unspecified feature is
        1/2*|V|.

        This method is normalized and does not satisfy the triangle inequality.
        It is thus not a true distance metric.

        Args: source (str): source string target (str): target string
            xsampa (bool): source and target are X-SAMPA

        Returns: float: Normalized partial hamming feature edit distance between
            `source` and `target`
        """
        return self._vector_edit_distance(
            source, target, _unit_cost, _unit_cost, self.partial_hamming_substitution_cost, div_maxlen=True
        )
