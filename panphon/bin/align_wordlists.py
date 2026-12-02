#!/usr/bin/env python

import csv
import argparse
import panphon
import Levenshtein  # type: ignore
import munkres  # type: ignore
import panphon.distance
from collections.abc import Callable, Iterable, Sequence
from functools import partial


def levenshtein_dist(_: panphon.distance.Distance, a: str, b: str) -> int:
    """Return the plain Levenshtein distance between two strings.

    Args:
        _ (panphon.distance.Distance): unused; present so that all distance
            functions share the same signature
        a (str): first word
        b (str): second word

    Returns:
        int: Levenshtein distance between `a` and `b`
    """
    return Levenshtein.distance(a, b)


def dogol_leven_dist(dist: panphon.distance.Distance, a: str, b: str) -> int:
    """Return the Levenshtein distance between Dolgopolsky-prime encodings.

    Args:
        dist (panphon.distance.Distance): distance object used to map words
            to Dolgopolsky-prime classes
        a (str): first word
        b (str): second word

    Returns:
        int: Levenshtein distance between the encodings of `a` and `b`
    """
    return Levenshtein.distance(dist.map_to_dolgo_prime(a),
                                dist.map_to_dolgo_prime(b))


def feature_hamming_dist(dist: panphon.distance.Distance, a: str, b: str) -> float:
    """Return the unweighted feature edit distance between two words.

    Args:
        dist (panphon.distance.Distance): distance object
        a (str): first word
        b (str): second word

    Returns:
        float: feature edit distance between `a` and `b`
    """
    return dist.feature_edit_distance(a, b)


def feature_weighted_dist(dist: panphon.distance.Distance, a: str, b: str) -> float:
    """Return the weighted feature edit distance between two words.

    Args:
        dist (panphon.distance.Distance): distance object
        a (str): first word
        b (str): second word

    Returns:
        float: weighted feature edit distance between `a` and `b`
    """
    return dist.weighted_feature_edit_distance(a, b)


def construct_cost_matrix(
    words_a: Iterable[tuple[str, str]],
    words_b: Sequence[tuple[str, str]],
    dist: Callable[[str, str], float],
) -> list[list[float]]:
    """Build a matrix of distances between every pair of words.

    Args:
        words_a (Iterable[tuple[str, str]]): (word, gloss) pairs for the rows
        words_b (Sequence[tuple[str, str]]): (word, gloss) pairs for the
            columns
        dist (Callable[[str, str], float]): distance function on two words

    Returns:
        list[list[float]]: `dist(a, b)` for each row word `a` and column
            word `b`
    """
    def matrix_row(word_a: str, words_b: Sequence[tuple[str, str]]) -> list[float]:
        """Return distances from one word to every column word.

        Args:
            word_a (str): row word
            words_b (Sequence[tuple[str, str]]): (word, gloss) column pairs

        Returns:
            list[float]: `dist(word_a, b)` for each column word `b`
        """
        return [dist(word_a, word_b) for (word_b, _) in words_b]
    return [matrix_row(word_a, words_b) for (word_a, _) in words_a]


def score(indices: Iterable[tuple[int, int]]) -> tuple[int, int]:
    """Count assigned pairs and how many are misaligned.

    Args:
        indices (Iterable[tuple[int, int]]): (row, column) assignments

    Returns:
        tuple[int, int]: number of pairs and number of pairs whose row and
            column differ
    """
    pairs, errors = 0, 0
    for row, column in indices:
        pairs += 1
        if row != column:
            errors += 1
    return pairs, errors


def main(wordlist1: str, wordlist2: str, dist_funcs: Callable[[str, str], float]) -> None:
    """Align two word lists and print the alignment score.

    Args:
        wordlist1 (str): path to a CSV file of (gloss, word) rows
        wordlist2 (str): path to a CSV file of (gloss, word) rows in the same
            order as `wordlist1`
        dist_funcs (Callable[[str, str], float]): distance function on two
            words
    """
    with open(wordlist1, 'r', encoding='utf-8') as file_a, open(wordlist2, 'r', encoding='utf-8') as file_b:
        reader_a = csv.reader(file_a)
        reader_b = csv.reader(file_b)
        print('Reading word lists...')
        words = zip([(w, g) for (g, w) in reader_a],
                    [(w, g) for (g, w) in reader_b])
        words_a, words_b = zip(*[(a, b) for (a, b) in words if a and b])
        print('Constructing cost matrix...')
        matrix = construct_cost_matrix(words_a, words_b, dist_funcs)
        m = munkres.Munkres()
        print('Computing matrix using Hungarian Algorithm...')
        indices = m.compute(matrix)
        print(score(indices))
        print('Done.')


def cli_main() -> None:
    """Entry point for the align_wordlists script."""
    parser = argparse.ArgumentParser(usage='Align two lists of "cognates" using a specified distance metric.')
    parser.add_argument('wordlists', nargs=2, help='Filenames of two wordlists in corresponding order.')
    parser.add_argument('-d', '--dist', default='hamming', help='Distance metric (e.g. Hamming).')
    args = parser.parse_args()
    dists = {'levenshtein': levenshtein_dist,
             'dogol-leven': dogol_leven_dist,
             'hamming': feature_hamming_dist,
             'weighted': feature_weighted_dist}
    dist = panphon.distance.Distance()
    dist_funcs = partial(dists[args.dist], dist)
    main(args.wordlists[0], args.wordlists[1], dist_funcs)


if __name__ == '__main__':
    cli_main()
