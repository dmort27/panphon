# -*- coding: utf-8 -*-


from collections.abc import Collection, Iterator, Mapping
from typing import TypeVar, List, Dict
import regex as re

from .feature_systems import validate_feature_names

T = TypeVar('T')

FEATURE_SPEC_REGEX = re.compile(r'([-+0])([A-Za-z]\w*)')
SPEC_TO_INT: dict[str, int] = {'-': -1, '0': 0, '+': 1}
_SPEC_SEPARATORS = re.compile(r'[\s,;\[\]]*')


def parse_feature_string(ftstr: str, names: Collection[str] | None = None) -> dict[str, int]:
    """Parse a feature specification string such as ``'[+son -syl 0cor]'``.

    Specifications are a value (``+``, ``-``, or ``0``) immediately followed
    by a feature name. They may be separated by whitespace, commas, or
    semicolons and enclosed in square brackets.

    Parameters
    ----------
    ftstr : str
        The feature specification string.
    names : Collection[str] or None, optional
        If given, the feature names allowed in `ftstr`.

    Returns
    -------
    Dict[str, int]
        Mapping from feature names to -1, 0, or 1.

    Raises
    ------
    ValueError
        If `ftstr` contains text that is not a feature specification, or a
        feature that is not in `names`.
    """
    leftover = FEATURE_SPEC_REGEX.sub(' ', ftstr)
    if not _SPEC_SEPARATORS.fullmatch(leftover):
        raise ValueError(f"Malformed feature specification string: {ftstr!r}.")
    fts = {k: SPEC_TO_INT[v] for (v, k) in FEATURE_SPEC_REGEX.findall(ftstr)}
    if names is not None:
        validate_feature_names(fts, names, f"Feature string {ftstr!r}")
    return fts


class Segment(Mapping[str, int]):
    """Model a phonological segment as a vector of features.

    Constructs a `Segment` object that models a phonological segment as a 
    vector of features.

    Parameters
    ----------
    names : List[str]
        An ordered list of feature names.
    features : Dict[str, int], optional
        Name-feature pairs for specified features. Default is empty dict.
    ftstr : str, optional
        A feature specification string such as ``'[+son -syl 0cor]'`` (see
        `parse_feature_string`); its features must be in `names`. Default is
        empty string.
    weights : List[float], optional
        An ordered list of feature weights/saliences. Default is empty list,
        which results in uniform weights of 1.0.
    """
    def __init__(self, names: List[str], features: Dict[str, int] = {}, ftstr: str = '', weights: List[float] = []) -> None:
        self.n2s = {-1: '-', 0: '0', 1: '+'}
        self.s2n = {k: v for (v, k) in self.n2s.items()}
        self.names = names
        """Set a feature specification"""
        self.data = {}
        for name in names:
            if name in features:
                self.data[name] = features[name]
            else:
                self.data[name] = 0
        self.data.update(parse_feature_string(ftstr, names))
        if weights:
            self.weights = weights
        else:
            self.weights = [1 for _ in names]

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, key: str) -> int:
        """Get a feature specification.

        Parameters
        ----------
        key : str
            Feature name.

        Returns
        -------
        int
            Feature value (-1, 0, or 1).
        """
        return self.data[key]

    def __setitem__(self, key: str, value: int) -> None:
        """Set a feature specification.

        Parameters
        ----------
        key : str
            Feature name.
        value : int
            Feature value (-1, 0, or 1).

        Raises
        ------
        KeyError
            If the feature name is not in the list of known features.
        """
        if key in self.names:
            self.data[key] = value
        else:
            raise KeyError('Unknown feature name.')

    def __repr__(self) -> str:
        """Return a string representation of a feature vector.

        Returns
        -------
        str
            String representation showing all features and their values.
        """
        pairs = [(self.n2s[self.data[k]], k) for k in self.names]
        fts = ', '.join(['{}{}'.format(*pair) for pair in pairs])
        return '<Segment [{}]>'.format(fts)

    def __iter__(self) -> Iterator[str]:
        """Return an iterator over the feature names.

        Returns
        -------
        Iterator[str]
            Iterator over feature names.
        """
        return iter(self.names)

    def items(self) -> List[tuple[str, int]]:  # type: ignore[override]
        """Return a list of the features as (name, value) pairs.

        Returns
        -------
        List[Tuple[str, int]]
            List of features as (name, value) pairs.
        """
        return [(k, self.data[k]) for k in self.names]

    def iteritems(self) -> Iterator[tuple[str, int]]:
        """Return an iterator over the features as (name, value) pairs.

        Returns
        -------
        Iterator[Tuple[str, int]]
            Iterator over features as (name, value) pairs.
        """
        return ((k, self.data[k]) for k in self.names)

    def update(self, features: Dict[str, int]) -> None:
        """Update the object's features to match `features`.

        Parameters
        ----------
        features : Dict[str, int]
            Dictionary containing the new feature values.
        """
        self.data.update(features)

    def match(self, ft_mask: Mapping[str, int]) -> bool:
        """Determine whether self's features are a superset of ft_mask's.

        Parameters
        ----------
        ft_mask : Mapping[str, int]
            Segment (or other mapping from feature names to values) with
            feature specifications to match against.

        Returns
        -------
        bool
            True if superset relationship holds, False otherwise.
        """
        return all([self.data[k] == v for (k, v) in ft_mask.items()])

    def __ge__(self, other: Mapping[str, int]) -> bool:
        """Determine whether self's features are a superset of other's.

        Parameters
        ----------
        other : Mapping[str, int]
            Segment (or other mapping from feature names to values) to compare
            against.

        Returns
        -------
        bool
            True if self's features are a superset of other's.
        """
        return self.match(other)

    def intersection(self, other: "Segment") -> "Segment":
        """Return Segment of features shared by self and other.

        Parameters
        ----------
        other : Segment
            Object with feature specifications.

        Returns
        -------
        Segment
            New Segment containing (name, value) pairs for each shared feature.
        """
        data = dict(set(self.items()) & set(other.items()))
        names = list(filter(lambda a: a in data, self.names))
        return Segment(names, data)

    def __and__(self, other: "Segment") -> "Segment":
        """Return Segment of features shared by `self` and `other`.

        Parameters
        ----------
        other : Segment
            Object with feature specifications.

        Returns
        -------
        Segment
            New Segment containing (name, value) pairs for each shared feature.
        """
        return self.intersection(other)

    def numeric(self, names: List[str] = []) -> List[int]:
        """Return feature values as a list of integers.

        Parameters
        ----------
        names : List[str], optional
            Feature names whose values are returned, in order. Default is
            empty list, which means all features in `self.names`.

        Returns
        -------
        List[int]
            Feature values (-1, 0, or 1) in the order of `names`.
        """
        if not names:
            names = self.names
        return [self.data[k] for k in names]

    def strings(self, names: List[str] = []) -> List[str]:
        """Return feature values as a list of strings.

        Parameters
        ----------
        names : List[str], optional
            Feature names whose values are requested. Default is empty list,
            which means all features in `self.names`. Currently ignored: the
            values of all features in `self.names` are always returned.

        Returns
        -------
        List[str]
            Feature values ('-', '0', or '+') for all features in
            `self.names`.
        """
        if not names:
            names = self.names
        return list(map(lambda x: self.n2s[x], self.numeric()))

    def distance(self, other: "Segment") -> int:
        """Compute a distance between `self` and `other`

        Args:
            other (Segment): object to compare with `self`

        Returns:
            int: the sum of the absolute value of the difference between each
                 of the feature values in `self` and `other`.
        """
        return sum(abs(a - b) for (a, b) in zip(self.numeric(), other.numeric()))

    def norm_distance(self, other: "Segment") -> float:
        """Compute a distance, normalized by vector length

        Args:
            other (Segment): object to compare with `self`

        Returns:
            float: the sum of the absolute value of the difference between
                   each of the feature values in `self` and `other`, divided
                   by the number of features per vector.
        """
        return self.distance(other) / len(self.names)

    def __sub__(self, other: "Segment") -> float:
        """Distance between segments, normalized by vector length.

        Parameters
        ----------
        other : Segment
            Object to compare with `self`.

        Returns
        -------
        float
            Result of `self.norm_distance(other)`.
        """
        return self.norm_distance(other)

    def hamming_distance(self, other: "Segment") -> int:
        """Compute Hamming distance between feature vectors

        Args:
            other (Segment): object to compare with `self`

        Returns:
            int: the unnormalized Hamming distance between the two vectors.
        """
        return sum(int(a != b) for (a, b) in zip(self.numeric(), other.numeric()))

    def norm_hamming_distance(self, other: "Segment") -> float:
        """Compute Hamming distance, normalized by vector length

        Args:
            other (Segment): object to compare with `self`

        Returns:
            float: the normalized Hamming distance between the two vectors.
        """
        return self.hamming_distance(other) / len(self.names)

    def weighted_distance(self, other: "Segment") -> float:
        """Compute weighted distance

        Args:
            other (Segment): object to compare with `self`

        Returns:
            float: the weighted distance between the two vectors
        """
        return sum([abs(a - b) * c for (a, b, c)
                   in zip(self.numeric(), other.numeric(), self.weights)])

    def norm_weighted_distance(self, other: "Segment") -> float:
        """Compute weighted distance, normalized by vector length

        Args:
            other (Segment): object to compare with `self`

        Returns:
            float: the weighted distance between the two vectors, normalized by
                   vector length.
        """
        return self.weighted_distance(other) / sum(self.weights)

    def specified(self) -> Dict[str, int]:
        """Return dictionary of features that are specified '+' or '-' (1 or -1)

        Returns:
            dict[str, int]: each feature in `self` for which the value is not 0
        """
        return {k: v for (k, v) in self.data.items() if v != 0}

    def differing_specs(self, other: "Segment") -> List[str]:
        """Return a list of feature names that differ in their specified values

        Args:
            other (Segment): object to compare with `self`

        Returns:
            list[str]: the names of the features that differ in the two vectors
        """
        return [k for (k, v) in self.items() if other[k] != v]
