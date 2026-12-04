"""Access to the list of canonical phonemes, ordered by decreasing preference."""

import csv
from functools import lru_cache
from importlib.resources import files
from typing import Dict


@lru_cache(maxsize=None)
def read_canonical_ranks(fn: str = "canonical_phonemes.csv") -> Dict[str, int]:
    """Read the canonical phonemes and their rank.

    The file lists canonical phonemes from most to least preferred. Several
    phonemes can share a feature vector (e.g. ``e`` and ``ɘ``); the rank is used
    to choose among them.

    Args:
        fn (str): name of the CSV file in the package data directory

    Returns:
        Dict[str, int]: mapping from phoneme to its rank (0 is most preferred).
            The result is cached and shared, so it must not be modified.
    """
    ranks: Dict[str, int] = {}
    with files("panphon").joinpath("data").joinpath(fn).open(encoding="utf-8") as f:
        for row in csv.reader(f):
            ranks.setdefault(row[0], len(ranks))
    return ranks
