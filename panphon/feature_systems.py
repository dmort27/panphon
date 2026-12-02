"""Registry of phonological feature systems and loaders for their data.

A feature system pairs a segment table with a table of feature weights. The
segment table has the structure of ``data/ipa_all.csv``: an ``ipa`` column
followed by one column per feature, each cell holding ``+``, ``-``, or ``0``.
The number, names, and order of the features are taken from the columns of
the segment table.

Systems whose data cannot be redistributed with PanPhon (such as PHOIBLE) are
downloaded and converted to this structure the first time they are used. The
converted table is stored alongside PanPhon's other data files and reused
afterwards.
"""

from __future__ import annotations

import csv
import io
import logging
import os
import tempfile
import unicodedata
import urllib.request
import warnings
import zipfile
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

DATA_DIR: Path = Path(__file__).resolve().parent / "data"
DEFAULT_SYSTEM: str = "panphon"
FEATURE_VALUES: frozenset[str] = frozenset({"+", "-", "0"})
DOWNLOAD_TIMEOUT_SECONDS: int = 120


class CitationReminder(UserWarning):
    """Reminder that a third-party feature system must be cited in publications."""


@dataclass(frozen=True)
class FeatureSystem:
    """A phonological feature system.

    Attributes:
        name (str): name used to select the system, e.g.
            ``FeatureTable(system=name)``.
        table_path (Path): location of the segment table (structured like
            ``ipa_all.csv``).
        weights_path (Path): location of a one-row CSV mapping feature names
            to weights used by weighted distance measures.
        citation (str | None): BibTeX entry that users of the system should
            cite; if set, a `CitationReminder` warning is issued when the
            system's data is loaded.
        source_url (str | None): URL of the raw data, downloaded when
            `table_path` does not exist.
        preprocess (Callable[[bytes], pd.DataFrame] | None): converts the
            downloaded bytes into a segment table.
    """

    name: str
    table_path: Path
    weights_path: Path
    citation: str | None = None
    source_url: str | None = None
    preprocess: Callable[[bytes], pd.DataFrame] | None = None

    def ensure_table(self) -> Path:
        """Return the path of the segment table, downloading it if necessary.

        Returns:
            Path: location of the segment table.

        Raises:
            FileNotFoundError: if the table is absent and the system has no
                download source.
        """
        if not self.table_path.exists():
            self.download()
        return self.table_path

    def download(self) -> Path:
        """Download the raw data, convert it, and store it at `table_path`.

        Returns:
            Path: location of the stored segment table.

        Raises:
            FileNotFoundError: if the system has no download source.
        """
        if self.source_url is None or self.preprocess is None:
            raise FileNotFoundError(
                f"Segment table for feature system '{self.name}' not found at "
                f"{self.table_path}, and the system has no download source."
            )
        logger.warning(
            "Downloading data for feature system '%s' from %s to %s.",
            self.name,
            self.source_url,
            self.table_path,
        )
        with urllib.request.urlopen(
            self.source_url, timeout=DOWNLOAD_TIMEOUT_SECONDS
        ) as response:
            raw: bytes = response.read()
        table = self.preprocess(raw)
        validate_table(table, self.name)
        _write_csv_atomically(table, self.table_path)
        return self.table_path

    def read_table(self) -> pd.DataFrame:
        """Load the segment table, downloading it first if necessary.

        Issues a `CitationReminder` if the system has a citation. Under
        Python's default warning filters it is shown once per process; it can
        be silenced with ``warnings.filterwarnings("ignore",
        category=CitationReminder)``.

        Returns:
            pd.DataFrame: an ``ipa`` column followed by one string-valued
            column (``+``/``-``/``0``) per feature.
        """
        path = self.ensure_table()
        if self.citation is not None:
            warnings.warn(self.citation_message, CitationReminder, stacklevel=1)
        table = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
        validate_table(table, self.name)
        return table

    def feature_names(self) -> list[str]:
        """Return the feature names, reading only the segment table's header.

        Returns:
            list[str]: the columns of the segment table after ``ipa``.
        """
        with open(self.ensure_table(), encoding="utf-8", newline="") as f:
            return next(csv.reader(f))[1:]

    def read_weights(self, names: Sequence[str]) -> list[float]:
        """Return the weight of each feature in `names`, in the same order.

        Args:
            names (Sequence[str]): feature names, normally the columns of the
                segment table.

        Returns:
            list[float]: weights aligned with `names`.

        Raises:
            ValueError: if a feature in `names` has no weight.
        """
        row = pd.read_csv(self.weights_path, encoding="utf-8").iloc[0]
        missing = [name for name in names if name not in row.index]
        if missing:
            raise ValueError(
                f"{self.weights_path} lacks weights for features of system "
                f"'{self.name}': {', '.join(missing)}."
            )
        return [float(row[name]) for name in names]

    @property
    def citation_message(self) -> str:
        """Message shown in the `CitationReminder` for this system."""
        return (
            f"You are using the '{self.name}' feature system. If you use it in "
            f"published research, please cite it:\n{self.citation}"
        )


def validate_table(table: pd.DataFrame, system_name: str) -> None:
    """Check that `table` has the structure of ``ipa_all.csv``.

    Args:
        table (pd.DataFrame): segment table to check.
        system_name (str): name of the feature system (used in messages).

    Raises:
        ValueError: if the first column is not ``ipa``, there are no feature
            columns, or a feature value is not ``+``, ``-``, or ``0``.
    """
    if table.columns.empty or table.columns[0] != "ipa":
        raise ValueError(f"Segment table of '{system_name}' must begin with 'ipa'.")
    features = table.columns[1:]
    if features.empty:
        raise ValueError(f"Segment table of '{system_name}' has no features.")
    invalid = (~table[features].isin(FEATURE_VALUES)).to_numpy()
    if invalid.any():
        row, col = (int(i[0]) for i in invalid.nonzero())
        raise ValueError(
            f"Invalid value {table.iat[row, col + 1]!r} for feature "
            f"'{features[col]}' of segment {table.iat[row, 0]!r} in '{system_name}'."
        )


def validate_feature_names(
    used: Iterable[str], names: Collection[str], source: str
) -> None:
    """Check that every feature name in `used` is one of `names`.

    Args:
        used (Iterable[str]): feature names referenced by `source`.
        names (Collection[str]): feature names of the feature system.
        source (str): description of where `used` comes from (for messages).

    Raises:
        ValueError: if a name in `used` is not in `names`.
    """
    unknown = sorted(set(used) - set(names))
    if unknown:
        raise ValueError(f"{source} uses unknown feature(s): {', '.join(unknown)}.")


def _write_csv_atomically(table: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            table.to_csv(f, index=False)
        os.replace(tmp_name, path)
    except BaseException:
        os.unlink(tmp_name)
        raise


_REGISTRY: dict[str, FeatureSystem] = {}
_ALIASES: dict[str, str] = {"spe+": DEFAULT_SYSTEM}


def register_feature_system(system: FeatureSystem) -> None:
    """Make `system` selectable by name, replacing any system of that name.

    Args:
        system (FeatureSystem): the feature system to register.
    """
    _REGISTRY[system.name] = system


def available_feature_systems() -> list[str]:
    """Return the names of all registered feature systems.

    Returns:
        list[str]: names accepted by `get_feature_system`.
    """
    return sorted(_REGISTRY)


def get_feature_system(name: str) -> FeatureSystem:
    """Return the registered feature system called `name`.

    Args:
        name (str): name (or legacy alias, such as ``'spe+'``) of the system.

    Returns:
        FeatureSystem: the requested system.

    Raises:
        ValueError: if no system of that name is registered.
    """
    name = _ALIASES.get(name, name)
    try:
        return _REGISTRY[name]
    except KeyError:
        raise ValueError(
            f"Unknown feature system '{name}'. Available systems: "
            f"{', '.join(available_feature_systems())}."
        ) from None


def resolve_system(
    system: str | FeatureSystem, feature_set: str | None = None
) -> FeatureSystem:
    """Resolve the `system` argument of PanPhon's constructors.

    Args:
        system (str | FeatureSystem): a registered system name or a
            `FeatureSystem` instance.
        feature_set (str | None): deprecated name for `system`; overrides it
            when given.

    Returns:
        FeatureSystem: the selected feature system.
    """
    if feature_set is not None:
        warnings.warn(
            "The `feature_set` argument is deprecated; use `system` instead.",
            DeprecationWarning,
            stacklevel=3,
        )
        system = feature_set
    return system if isinstance(system, FeatureSystem) else get_feature_system(system)


# PHOIBLE -------------------------------------------------------------------

PHOIBLE_URL: str = (
    "https://zenodo.org/records/2677911/files/cldf-datasets/"
    "phoible-v2.0.1.zip?download=1"
)
PHOIBLE_CITATION: str = """@book{phoible,
  address   = {Jena},
  editor    = {Steven Moran and Daniel McCloy},
  publisher = {Max Planck Institute for the Science of Human History},
  title     = {PHOIBLE 2.0},
  url       = {https://phoible.org/},
  year      = {2019}
}
PHOIBLE data are licensed under CC BY-SA 3.0 and are therefore not
distributed with PanPhon."""
PHOIBLE_METADATA_COLUMNS: frozenset[str] = frozenset(
    {"ID", "Name", "Description", "SegmentClass"}
)


def collapse_contour(value: str) -> str:
    """Reduce a PHOIBLE feature value to a single ``+``, ``-``, or ``0``.

    PHOIBLE specifies complex segments (diphthongs, prenasalized stops, etc.)
    with comma-separated sequences such as ``'-,+'``. A sequence whose parts
    agree reduces to that value; any other sequence reduces to ``'0'``, which
    places a complex segment midway between its phases in feature distances.

    Args:
        value (str): a PHOIBLE feature value, e.g. ``'+'`` or ``'-,+'``.

    Returns:
        str: the reduced value (unrecognized values are returned unchanged).
    """
    parts = set(value.split(","))
    return parts.pop() if len(parts) == 1 else "0"


def phoible_parameters_to_table(parameters: pd.DataFrame) -> pd.DataFrame:
    """Convert PHOIBLE's CLDF ``parameters.csv`` into a PanPhon segment table.

    Feature columns are all columns other than PHOIBLE's metadata columns.
    Segments written as alternatives (e.g. ``'n̪|n'``) and segments with
    unspecified (``'N'``) values are dropped; contour values are reduced with
    `collapse_contour`; segment strings are NFD-normalized.

    Args:
        parameters (pd.DataFrame): contents of ``parameters.csv``, read with
            all values as strings.

    Returns:
        pd.DataFrame: an ``ipa`` column followed by the PHOIBLE features.
    """
    features = [c for c in parameters.columns if c not in PHOIBLE_METADATA_COLUMNS]
    table = parameters.loc[
        ~parameters["Name"].str.contains("|", regex=False), ["Name", *features]
    ].rename(columns={"Name": "ipa"})
    table[features] = table[features].map(collapse_contour)
    table = table[table[features].isin(FEATURE_VALUES).all(axis=1)].copy()
    table["ipa"] = table["ipa"].map(lambda s: unicodedata.normalize("NFD", s))
    return table.drop_duplicates("ipa").reset_index(drop=True)


def preprocess_phoible(archive: bytes) -> pd.DataFrame:
    """Extract and convert the PHOIBLE segment table from the CLDF archive.

    Args:
        archive (bytes): the PHOIBLE CLDF release as a zip archive.

    Returns:
        pd.DataFrame: the PHOIBLE segment table (see
        `phoible_parameters_to_table`).
    """
    with zipfile.ZipFile(io.BytesIO(archive)) as zf:
        members = [n for n in zf.namelist() if n.endswith("cldf/parameters.csv")]
        if len(members) != 1:
            raise ValueError("PHOIBLE archive must contain one cldf/parameters.csv.")
        with zf.open(members[0]) as f:
            parameters = pd.read_csv(f, dtype=str, keep_default_na=False)
    return phoible_parameters_to_table(parameters)


register_feature_system(
    FeatureSystem(
        name="panphon",
        table_path=DATA_DIR / "ipa_all.csv",
        weights_path=DATA_DIR / "feature_weights.csv",
    )
)
register_feature_system(
    FeatureSystem(
        name="phoible",
        table_path=DATA_DIR / "phoible_ipa_all.csv",
        weights_path=DATA_DIR / "phoible_feature_weights.csv",
        citation=PHOIBLE_CITATION,
        source_url=PHOIBLE_URL,
        preprocess=preprocess_phoible,
    )
)
