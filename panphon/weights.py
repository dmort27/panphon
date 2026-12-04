# -*- coding: utf-8 -*-

import csv
import os
import os.path
from importlib.resources import files
from pathlib import Path

DEFAULT_WEIGHTS_FILE = os.path.join("data", "feature_weights.csv")


def read_feature_weights(
    names: list[str], filename: str | os.PathLike[str] = DEFAULT_WEIGHTS_FILE
) -> list[float]:
    """Read feature weights and return them in the order of `names`.

    Weights are matched to features by the column names of the weights file,
    never by position, so the order of the columns in the file does not need to
    match the order of the features in the feature table.

    Args:
        names (list[str]): feature names, in the order of the feature vectors
        filename (str | os.PathLike[str]): path to a CSV file with a header of
            feature names and a single row of weights; relative paths are
            relative to the package root

    Returns:
        list[float]: one weight for each feature in `names`, in that order

    Raises:
        ValueError: if the weights file has no weight for one or more of the
            features in `names`
    """
    path = Path(filename)
    source = path if path.is_absolute() else files("panphon").joinpath(filename)
    with source.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        row = next(reader)
    by_name = dict(zip(header, map(float, row)))
    missing = [name for name in names if name not in by_name]
    if missing:
        raise ValueError(f"No weight defined in {filename} for features: {missing}")
    return [by_name[name] for name in names]
